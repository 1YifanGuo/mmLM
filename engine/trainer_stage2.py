import os
import glob
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3VLForConditionalGeneration
from tqdm.auto import tqdm
from accelerate import Accelerator
from typing import Optional, Tuple, List, Dict
import logging

from models.projectors import mmWaveProjector
from models.stage2_model import Stage2_InstructionModel
from data.dataset_stage2 import Stage2Dataset, collate_fn_stage2, build_instruction_data
from utils.logger import log_info
from utils.checkpoint import save_checkpoint_stage2
from utils.metrics import extract_action_from_response

from dataloader import PointCloudDataset
from pointcloud.pointnet import PointNetLSTM

logger = logging.getLogger(__name__)

def train_stage2(
        args,
        accelerator: Accelerator,
        mmwave_encoder: Optional[nn.Module] = None,
        mmwave_projector: Optional[nn.Module] = None
):
    """Stage 2 Training - Optional Freeze/Train Encoder + Train Projector"""

    log_info(accelerator, "=" * 80)
    freeze_status = "Freeze Encoder" if args.freeze_mmwave_stage2 else "Joint Train Encoder"
    log_info(accelerator, f"Stage 2: {freeze_status} + Train Projector(2048→4096) + LoRA Finetune")
    log_info(accelerator, "=" * 80)

    # ========== Load Stage1 Weights ==========
    checkpoint = None  # 🔄 Initialize checkpoint variable

    with accelerator.main_process_first():
        if mmwave_encoder is None:
            # 🔥 Fix: Prioritize best, fallback to latest
            best_path = os.path.join(args.output_dir, 'stage1_best.pth')
            latest_path = os.path.join(args.output_dir, 'stage1_latest.pth')

            if os.path.exists(best_path):
                checkpoint_path = best_path
                log_info(accelerator, f"✓ Found Stage1 Best Model")
            elif os.path.exists(latest_path):
                checkpoint_path = latest_path
                log_info(accelerator, "⚠ stage1_best.pth not found, using stage1_latest.pth")
            else:
                raise FileNotFoundError(
                    f"Stage1 checkpoint not found in {args.output_dir}\n"
                    f"Expected: stage1_best.pth or stage1_latest.pth"
                )

            log_info(accelerator, f"Loading Stage1 Encoder: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location='cpu')

            mmwave_encoder = PointNetLSTM(
                num_classes=None,
                use_cls_token=True,
                lstm_hidden_size=1024,
                lstm_num_layers=1,
                lstm_dropout=0.1,
                lstm_bidirectional=True,
                cls_num_heads=8,
                cls_dropout=0.1,
                fc_hidden_dims=[],
                fc_dropout=0.4,
                pointnet_channel=5
            )
            mmwave_encoder.load_state_dict(checkpoint['mmwave_encoder'])
            log_info(accelerator, "✓ Stage1 Encoder successfully loaded")
        else:
            # 🔥 Fix: Need to load checkpoint even when directly passed, to determine Projector mode
            best_path = os.path.join(args.output_dir, 'stage1_best.pth')
            latest_path = os.path.join(args.output_dir, 'stage1_latest.pth')

            if os.path.exists(best_path):
                checkpoint = torch.load(best_path, map_location='cpu')
                log_info(accelerator, f"✓ Loaded Stage1 config from stage1_best.pth")
            elif os.path.exists(latest_path):
                checkpoint = torch.load(latest_path, map_location='cpu')
                log_info(accelerator, f"✓ Loaded Stage1 config from stage1_latest.pth")
            else:
                log_info(accelerator, "⚠ Stage1 checkpoint not found, assuming Decoupled mode")
                checkpoint = None

        # Projector processing
        if mmwave_projector is None:
            # Check if Stage1 was in Coupled Mode
            if checkpoint is not None and 'mmwave_projector' in checkpoint and checkpoint.get('decouple', True) == False:
                # Coupled mode: Load Stage1 Projector weights
                mmwave_projector = mmWaveProjector(
                    mmwave_dim=2048,
                    hidden_size=4096,
                    dropout=0.1,
                    projector_type=args.projector_type  # 🔥 Use parameter
                )
                mmwave_projector.load_state_dict(checkpoint['mmwave_projector'])
                log_info(accelerator, "✓ Projector loaded from Stage1 (Coupled mode, continuing finetuning)")
            else:
                # Decoupled mode: Create a new Projector
                mmwave_projector = mmWaveProjector(
                    mmwave_dim=2048,
                    hidden_size=4096,
                    dropout=0.1,
                    projector_type=args.projector_type  # 🔥 Use parameter
                )
                log_info(accelerator, "✓ Projector initialized from scratch (Decoupled mode, learned in Stage2)")

        # Dataset
        train_dataset_base = PointCloudDataset(
            split_file=args.split_file,
            split='train',
            max_pc_frames=100,
            normalize=True,
            verbose=accelerator.is_main_process
        )

        val_dataset_base = PointCloudDataset(
            split_file=args.split_file,
            split='test',
            max_pc_frames=100,
            normalize=True,
            verbose=False
        )

        if args.modality_mode == 'vision':
            log_info(accelerator, f"Loading VLM: {args.qwen3_model_path}")
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                args.qwen3_model_path,
                dtype=torch.bfloat16,
                device_map=None
            )
            tokenizer = AutoTokenizer.from_pretrained(args.qwen3_model_path)
        else:  # text mode
            log_info(accelerator, f"Loading LLM: {args.llm_model_path}")
            model = AutoModelForCausalLM.from_pretrained(
                args.llm_model_path,
                dtype=torch.bfloat16,
                device_map=None
            )
            tokenizer = AutoTokenizer.from_pretrained(args.llm_model_path)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        train_dataset = Stage2Dataset(
            train_dataset_base,
            tokenizer,
            description_ratio=args.description_ratio,
            prompt_style=args.prompt_style
        )
        val_dataset = Stage2Dataset(
            val_dataset_base,
            tokenizer,
            description_ratio=args.description_ratio,
            prompt_style=args.prompt_style
        )

        log_info(accelerator, f"✓ Train set: {len(train_dataset)} samples")
        log_info(accelerator, f"✓ Validation set: {len(val_dataset)} samples")

    accelerator.wait_for_everyone()

    # ========== DataLoaders ==========
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size_stage2,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn_stage2,
        pin_memory=True,
        drop_last=True,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=True if args.num_workers > 0 else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size_stage2 * 8,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn_stage2,
        pin_memory=True,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=True if args.num_workers > 0 else False
    )

    # ========== Create Model ==========
    stage2_model = Stage2_InstructionModel(
        mmwave_encoder=mmwave_encoder,
        mmwave_projector=mmwave_projector,
        model=model,
        tokenizer=tokenizer,
        modality_mode=args.modality_mode,
        freeze_mmwave=args.freeze_mmwave_stage2,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha
    )

    # Param stats
    if accelerator.is_main_process:
        total_params = sum(p.numel() for p in stage2_model.parameters())
        trainable_params = sum(p.numel() for p in stage2_model.parameters() if p.requires_grad)

        encoder_params = sum(p.numel() for p in stage2_model.mmwave_encoder.parameters())
        encoder_trainable = sum(p.numel() for p in stage2_model.mmwave_encoder.parameters() if p.requires_grad)
        projector_params = sum(p.numel() for p in stage2_model.mmwave_projector.parameters())

        log_info(accelerator, f"\n{'=' * 70}")
        log_info(accelerator, "Model Parameters Statistics")
        log_info(accelerator, f"{'=' * 70}")
        log_info(accelerator, f"  Total Params:        {total_params / 1e9:.2f}B")
        log_info(accelerator,
                 f"  Trainable Params:    {trainable_params / 1e6:.2f}M ({100 * trainable_params / total_params:.2f}%)")
        log_info(accelerator, f"{'-' * 70}")
        log_info(accelerator,
                 f"  mmWave Encoder:      {encoder_params / 1e6:.2f}M (Trainable: {encoder_trainable / 1e6:.2f}M)")
        log_info(accelerator, f"  mmWave Projector:    {projector_params / 1e6:.2f}M (Trainable)")
        log_info(accelerator, f"{'=' * 70}\n")

    # ========== Optimizer ==========
    param_groups = []

    # 1. Projector params - 🔥 Independent LR
    projector_params = list(stage2_model.mmwave_projector.parameters())
    if projector_params:
        param_groups.append({
            'params': projector_params,
            'lr': args.lr_projector_stage2,  # 🔥 Modified
            'name': 'projector'
        })

    # 2. Encoder params - 🔥 Independent LR
    if not args.freeze_mmwave_stage2:
        encoder_params = [p for p in stage2_model.mmwave_encoder.parameters() if p.requires_grad]
        if encoder_params:
            param_groups.append({
                'params': encoder_params,
                'lr': args.lr_encoder_stage2,  # 🔥 Modified
                'name': 'encoder'
            })

    # 3. LLM/VLM params (LoRA) - 🔥 Independent LR
    llm_params = [p for p in stage2_model.model.parameters() if p.requires_grad]
    if llm_params:
        param_groups.append({
            'params': llm_params,
            'lr': args.lr_llm_stage2,  # 🔥 Modified
            'name': 'llm'
        })

    # Create optimizer
    optimizer = AdamW(param_groups, weight_decay=args.weight_decay)

    # 🔥 Log LR configuration
    if accelerator.is_main_process:
        log_info(accelerator, f"  Learning Rate Configuration:")
        log_info(accelerator, f"    - Projector: {args.lr_projector_stage2:.2e}")
        if not args.freeze_mmwave_stage2:
            log_info(accelerator, f"    - Encoder:   {args.lr_encoder_stage2:.2e}")
        log_info(accelerator, f"    - LLM/VLM:   {args.lr_llm_stage2:.2e}")
        log_info(accelerator, f"  Number of param groups: {len(param_groups)}")
        log_info(accelerator, "")

    # 🔥 Scheduler using Projector's LR as base
    total_steps = args.epochs_stage2 * len(train_loader)
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=args.lr_projector_stage2 * 0.01  # 🔥 Modified
    )

    # ========== Resume Checkpoint ==========
    start_epoch = 0
    best_val_acc = 0.0

    if not args.no_auto_resume:
        resume_path = args.resume_stage2 or os.path.join(args.output_dir, 'stage2_latest.pth')

        if resume_path and os.path.exists(resume_path):
            log_info(accelerator, f"Resuming from checkpoint: {resume_path}")
            checkpoint_resume = torch.load(resume_path, map_location='cpu')

            # ✅ Fix: Use stage2_model instead of model
            stage2_model.mmwave_projector.load_state_dict(checkpoint_resume['mmwave_projector'])

            if 'lora_weights' in checkpoint_resume and hasattr(stage2_model.model, 'peft_config'):
                stage2_model.model.load_state_dict(checkpoint_resume['lora_weights'], strict=False)

            if 'mmwave_encoder' in checkpoint_resume and not args.freeze_mmwave_stage2:
                stage2_model.mmwave_encoder.load_state_dict(checkpoint_resume['mmwave_encoder'])

            optimizer.load_state_dict(checkpoint_resume['optimizer'])
            if 'scheduler' in checkpoint_resume:
                scheduler.load_state_dict(checkpoint_resume['scheduler'])

            start_epoch = checkpoint_resume.get('epoch', 0) + 1
            best_val_acc = checkpoint_resume.get('val_acc', 0.0)

            log_info(accelerator, f"✓ Successfully resumed to Epoch {start_epoch}, Best Acc: {best_val_acc:.2%}")

    # ========== Accelerate Prepare ==========
    stage2_model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        stage2_model, optimizer, train_loader, val_loader, scheduler
    )

    # ========== Print Example Sample ==========
    if accelerator.is_main_process:
        log_info(accelerator, "\n" + "=" * 80)
        log_info(accelerator, "📝 Data Sample Example")
        log_info(accelerator, "=" * 80)

        sample_idx = 0
        sample = train_dataset.base_dataset[sample_idx]
        action_text = sample['action_text']
        action_desc = sample['action_desc']

        log_info(accelerator, f"\nRaw Data:")
        log_info(accelerator, f"  Action Category: {action_text}")
        log_info(accelerator, f"  Action Description: {action_desc}")

        # 🔥 Decide which formats to display based on description_ratio
        if args.description_ratio > 0:
            log_info(accelerator, f"\n{'─' * 80}")
            log_info(accelerator, "Format 1: Analysis + Answer")
            log_info(accelerator, f"{'─' * 80}")
            conversation_with_desc = build_instruction_data(action_text, action_desc, use_description=True, prompt_style=args.prompt_style)
            log_info(accelerator, conversation_with_desc)

        if args.description_ratio < 1.0:
            log_info(accelerator, f"\n{'─' * 80}")
            log_info(accelerator, "Format 2: Answer only")
            log_info(accelerator, f"{'─' * 80}")
            conversation_simple = build_instruction_data(action_text, action_desc, use_description=False, prompt_style=args.prompt_style)
            log_info(accelerator, conversation_simple)

        log_info(accelerator, f"\n{'─' * 80}")
        log_info(accelerator, f"Training Config:")
        log_info(accelerator, f"{'─' * 80}")
        log_info(accelerator, f"  Uniform Question: What action is the person performing?")
        if args.description_ratio == 1.0:
            log_info(accelerator, f"  Response Format: 100% Analysis + Answer")
        elif args.description_ratio == 0.0:
            log_info(accelerator, f"  Response Format: 100% Answer only")
        else:
            log_info(accelerator,
                     f"  Response Format: {args.description_ratio:.0%} Analysis+Answer, {1 - args.description_ratio:.0%} Answer only")
        log_info(accelerator, "\n" + "=" * 80 + "\n")

    accelerator.wait_for_everyone()

    for epoch in range(start_epoch, args.epochs_stage2):
        stage2_model.train()

        if accelerator.is_main_process:
            log_info(accelerator, f"\n{'=' * 60}")
            log_info(accelerator, f"Epoch {epoch + 1}/{args.epochs_stage2}")
            log_info(accelerator, f"{'=' * 60}")
            pbar = tqdm(train_loader, desc="Training", total=len(train_loader))
        else:
            pbar = train_loader

        epoch_loss = 0
        num_batches = 0

        for batch in pbar:
            with accelerator.accumulate(stage2_model):
                loss = stage2_model(
                    batch['mmwave_pointcloud'],
                    batch['input_ids'],
                    batch['attention_mask'],
                    batch['labels'],
                    batch['assistant_start_positions']
                )

                optimizer.zero_grad()
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(stage2_model.parameters(), max_norm=1.0)

                optimizer.step()
                scheduler.step()

            gathered_loss = accelerator.gather(loss).mean()
            epoch_loss += gathered_loss.item()
            num_batches += 1

            # 🔥 Show average epoch loss instead of current batch loss
            if accelerator.is_main_process:
                avg_loss = epoch_loss / num_batches  # Avg loss so far
                pbar.set_postfix({'loss': f'{avg_loss:.4f}'})  # Show avg

        avg_loss = epoch_loss / num_batches

        if accelerator.is_main_process:
            log_info(accelerator, f"\n📊 Epoch {epoch + 1} Training Statistics:")
            log_info(accelerator, f"  Train Loss:    {avg_loss:.4f}")

        torch.cuda.empty_cache()

        # After validate_stage2 returns
        val_acc, val_results = validate_stage2(stage2_model, val_loader, accelerator, args, epoch)

        # ✅ Sync val_acc
        val_acc_tensor = torch.tensor([val_acc], device=accelerator.device)
        val_acc_tensor = accelerator.gather(val_acc_tensor)[0]
        val_acc = val_acc_tensor.item()

        torch.cuda.empty_cache()

        # Check if new best
        is_new_best = val_acc > best_val_acc

        if is_new_best:
            if accelerator.is_main_process:
                df = pd.DataFrame(val_results)

                # 🔥 Simplify CSV filename
                csv_filename = f'best_validation_acc_{val_acc:.4f}.csv'

                # Remove old files
                old_csv_pattern = os.path.join(args.output_dir, 'best_validation_*.csv')
                for old_csv in glob.glob(old_csv_pattern):
                    try:
                        os.remove(old_csv)
                    except:
                        pass

                best_val_acc = val_acc

                # Save CSV
                csv_path = os.path.join(args.output_dir, csv_filename)
                df.to_csv(csv_path, index=False, encoding='utf-8')

                log_info(accelerator, f"  ✨ New best! Val Acc: {val_acc:.2%}")
                log_info(accelerator, f"  ✓ Validation results saved: {csv_filename}")

                # Save best model
                save_checkpoint_stage2(
                    accelerator,
                    stage2_model,
                    optimizer,
                    epoch,
                    scheduler,
                    os.path.join(args.output_dir, 'stage2_best.pth'),
                    {'val_acc': val_acc}
                )

            # Ensure all processes sync update best_val_acc
            accelerator.wait_for_everyone()
            if not accelerator.is_main_process:
                best_val_acc = val_acc  # Non-main processes also need to update

        # Save latest model (only on main process)
        if accelerator.is_main_process:
            save_checkpoint_stage2(
                accelerator,
                stage2_model,
                optimizer,
                epoch,
                scheduler,
                os.path.join(args.output_dir, 'stage2_latest.pth'),
                {'val_acc': val_acc}
            )

    if accelerator.is_main_process:
        log_info(accelerator, "=" * 80)
        log_info(accelerator, f"🎉 Stage 2 Completed! Best Val Acc: {best_val_acc:.2%}")
        log_info(accelerator, "=" * 80)


@torch.no_grad()
def validate_stage2(
        model: nn.Module,
        val_loader: DataLoader,
        accelerator: Accelerator,
        args,
        epoch: int = 0
) -> Tuple[float, List[Dict]]:
    """
    Stage 2 Validation - Inference format based on training config
    """
    model.eval()
    unwrapped_model = accelerator.unwrap_model(model)

    total_correct = 0
    total_samples = 0
    validation_results = []

    if accelerator.is_main_process:
        pbar = tqdm(val_loader, desc="Validating", leave=False)
    else:
        pbar = val_loader

    for batch in pbar:
        try:
            use_analysis = args.description_ratio > 0
            max_tokens = 128 if use_analysis else 32

            generated = unwrapped_model.generate(
                batch['mmwave_pointcloud'],
                max_new_tokens=max_tokens,
                temperature=0.0,
                use_analysis=use_analysis,
                prompt_style=args.prompt_style
            )

            if generated is None:
                logger.warning("Generation failed, skipping batch")
                continue

            batch_correct = 0

            for i, (pred, true_action, true_desc) in enumerate(zip(
                    generated,
                    batch['action_texts'],
                    batch['action_descs']
            )):
                # Extract action category
                action_pred = extract_action_from_response(
                    pred,
                    true_action,
                    prompt_style=args.prompt_style
                )

                # Evaluate accuracy
                action_pred_clean = action_pred.lower().strip()
                true_action_clean = true_action.lower().strip()

                is_correct = (
                        action_pred_clean == true_action_clean or
                        true_action_clean in action_pred_clean or
                        action_pred_clean in true_action_clean
                )

                if is_correct:
                    batch_correct += 1

                # Save results
                result_dict = {
                    'scene': batch['scenes'][i],
                    'user': batch['users'][i],
                    'repeat_id': batch['repeat_ids'][i],
                    'path': batch['paths'][i],
                    'action_id': batch['action_ids'][i],
                    'true_action': true_action,
                    'true_description': true_desc,
                    'predicted': pred,
                    'extracted_action': action_pred,
                    'is_correct': is_correct,
                }

                validation_results.append(result_dict)

            # Collect accuracy
            correct_tensor = torch.tensor(batch_correct, device=accelerator.device)
            samples_tensor = torch.tensor(len(batch['action_texts']), device=accelerator.device)

            gathered_correct = accelerator.gather(correct_tensor).sum().item()
            gathered_samples = accelerator.gather(samples_tensor).sum().item()

            total_correct += gathered_correct
            total_samples += gathered_samples

            if accelerator.is_main_process:
                current_acc = total_correct / total_samples if total_samples > 0 else 0
                pbar.set_postfix({'acc': f'{current_acc:.2%}'})

        except Exception as e:
            logger.error(f"Validation batch failed: {e}")
            import traceback
            traceback.print_exc()
            continue

    model.train()

    # Calculate accuracy
    final_acc = total_correct / total_samples if total_samples > 0 else 0

    # Collect all processes' validation results to main process
    all_results = []
    if accelerator.num_processes > 1:
        gathered_results = [None] * accelerator.num_processes
        torch.distributed.all_gather_object(gathered_results, validation_results)

        if accelerator.is_main_process:
            for results in gathered_results:
                all_results.extend(results)

            # Deduplicate
            seen = set()
            unique_results = []
            for result in all_results:
                key = (
                    result['scene'],
                    result['user'],
                    result['action_id'],
                    result['repeat_id'],
                    result['path']
                )
                if key not in seen:
                    seen.add(key)
                    unique_results.append(result)

            all_results = unique_results

            # Add continuous sample_index
            for idx, result in enumerate(all_results):
                result['sample_index'] = idx

            # Add meta info
            if all_results:
                all_results[0]['meta'] = {
                    'final_acc': final_acc,
                    'description_ratio': args.description_ratio
                }
    else:
        all_results = validation_results
        for idx, result in enumerate(all_results):
            result['sample_index'] = idx
        if all_results:
            all_results[0]['meta'] = {
                'final_acc': final_acc,
                'description_ratio': args.description_ratio
            }

    # Print validation results
    if accelerator.is_main_process:
        log_info(accelerator, f"\n📊 Validation Results:")
        log_info(accelerator, f"  Accuracy: {final_acc:.2%}")

    return final_acc, all_results