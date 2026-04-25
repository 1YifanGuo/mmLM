import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm.auto import tqdm
from accelerate import Accelerator
from typing import Tuple, Optional

from models.projectors import mmWaveProjector
from models.stage1_model import Stage1_ClassificationModel
from data.dataset_stage1 import Stage1Dataset, collate_fn_stage1
from utils.logger import log_info
from utils.checkpoint import save_checkpoint_stage1

# Ensure you have pointcloud package available in your path
from pointcloud.pointnet import PointNetLSTM

def train_stage1(args, accelerator: Accelerator) -> Tuple[nn.Module, Optional[nn.Module]]:
    """
    Stage 1 Training

    Returns:
        Tuple[nn.Module, Optional[nn.Module]]: (mmwave_encoder, mmwave_projector)
        - Decoupled mode: Returns (encoder, None)
        - Coupled mode: Returns (encoder, projector)
    """

    log_info(accelerator, "=" * 80)
    mode_desc = "Decoupled mode (classification head after Encoder)" if args.decouple_stage1 else "Coupled mode (classification head after Projector)"
    log_info(accelerator, f"Stage 1: {mode_desc}")
    log_info(accelerator, "=" * 80)

    # ========== Dataset ==========
    train_dataset = Stage1Dataset(
        split_file=args.split_file,
        split='train',
        max_pc_frames=100,
        normalize=True,
        verbose=accelerator.is_main_process
    )

    val_dataset = Stage1Dataset(
        split_file=args.split_file,
        split='test',
        max_pc_frames=100,
        normalize=True,
        verbose=False
    )

    num_classes = train_dataset.base_dataset.num_classes

    log_info(accelerator, f"✓ Train set: {len(train_dataset)} samples")
    log_info(accelerator, f"✓ Validation set: {len(val_dataset)} samples")
    log_info(accelerator, f"✓ Number of classes: {num_classes}")

    # ========== DataLoaders ==========
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size_stage1,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn_stage1,
        pin_memory=True if args.num_workers > 0 else False,
        drop_last=True,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=True if args.num_workers > 0 else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size_stage1 * 4,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn_stage1,
        pin_memory=True if args.num_workers > 0 else False,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=True if args.num_workers > 0 else False
    )

    # ========== Create Model ==========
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

    # Coupled mode requires Projector
    mmwave_projector = None
    if not args.decouple_stage1:
        mmwave_projector = mmWaveProjector(
            mmwave_dim=2048,
            hidden_size=4096,
            dropout=0.1,
            projector_type=args.projector_type  # 🔥 Use parameter
        )

    model = Stage1_ClassificationModel(
        mmwave_encoder=mmwave_encoder,
        mmwave_projector=mmwave_projector,
        num_classes=num_classes,
        dropout=0.3,
        decouple=args.decouple_stage1
    )

    # ========== Parameter Statistics ==========
    if accelerator.is_main_process:
        encoder_params = sum(p.numel() for p in model.mmwave_encoder.parameters())
        cls_params = sum(p.numel() for p in model.classification_head.parameters())
        total_params = encoder_params + cls_params

        log_info(accelerator, f"\n{'=' * 70}")
        log_info(accelerator, "Model Parameters Statistics")
        log_info(accelerator, f"{'=' * 70}")
        log_info(accelerator, f"  mmWave Encoder:    {encoder_params / 1e6:8.2f}M")

        if mmwave_projector is not None:
            projector_params = sum(p.numel() for p in model.mmwave_projector.parameters())
            log_info(accelerator, f"  mmWave Projector:  {projector_params / 1e6:8.2f}M")
            total_params += projector_params

        log_info(accelerator, f"  Classification:    {cls_params / 1e6:8.2f}M")
        log_info(accelerator, f"{'-' * 70}")
        log_info(accelerator, f"  Total:             {total_params / 1e6:8.2f}M")
        log_info(accelerator, f"{'=' * 70}\n")

    # ========== Optimizer ==========
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr_stage1,
        weight_decay=args.weight_decay
    )

    total_steps = args.epochs_stage1 * len(train_loader)
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=args.lr_stage1 * 0.01
    )

    # ========== Resume Checkpoint ==========
    start_epoch = 0
    best_val_acc = 0.0

    if not args.no_auto_resume:
        resume_path = args.resume_stage1
        if resume_path is None:
            best_ckpt = os.path.join(args.output_dir, 'stage1_best.pth')
            latest_ckpt = os.path.join(args.output_dir, 'stage1_latest.pth')

            # 🔥 Modification: Check if training is completed
            if os.path.exists(latest_ckpt):
                latest_checkpoint = torch.load(latest_ckpt, map_location='cpu')
                latest_epoch = latest_checkpoint.get('epoch', -1)

                # Check if training finished
                if latest_epoch >= args.epochs_stage1 - 1:
                    # Training completed, load best model directly
                    if os.path.exists(best_ckpt):
                        resume_path = best_ckpt
                        log_info(accelerator, f"✓ Stage 1 training completed, loading best model")
                    else:
                        resume_path = latest_ckpt
                        log_info(accelerator, f"⚠ Stage 1 completed but best model not found, using latest model")
                else:
                    # Training not completed, continue training
                    resume_path = latest_ckpt
                    log_info(accelerator, f"Stage 1 not completed (Epoch {latest_epoch + 1}/{args.epochs_stage1}), continuing training")
            elif os.path.exists(best_ckpt):
                # Only best exists
                resume_path = best_ckpt

        if resume_path and os.path.exists(resume_path):
            log_info(accelerator, f"Resuming from checkpoint: {resume_path}")
            try:
                checkpoint = torch.load(resume_path, map_location='cpu')
                model.mmwave_encoder.load_state_dict(checkpoint['mmwave_encoder'])

                if 'mmwave_projector' in checkpoint and mmwave_projector is not None:
                    model.mmwave_projector.load_state_dict(checkpoint['mmwave_projector'])

                model.classification_head.load_state_dict(checkpoint['classification_head'])
                optimizer.load_state_dict(checkpoint['optimizer'])
                start_epoch = checkpoint.get('epoch', 0) + 1
                best_val_acc = checkpoint.get('val_acc', 0.0)

                # 🔥 If training completed, skip training loop
                if start_epoch >= args.epochs_stage1:
                    log_info(accelerator, f"✓ Stage 1 already completed at Epoch {start_epoch}, skipping training")
                    log_info(accelerator, f"✓ Best validation accuracy: {best_val_acc:.2%}")
                    start_epoch = args.epochs_stage1  # Ensure it doesn't enter training loop
                else:
                    log_info(accelerator, f"✓ Successfully resumed to Epoch {start_epoch}, Best Acc: {best_val_acc:.2%}")
            except Exception as e:
                log_info(accelerator, f"⚠ Resume failed: {e}")
                start_epoch = 0
                best_val_acc = 0.0

    # ========== Accelerate Prepare ==========
    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler
    )

    # ========== Training Loop ==========
    for epoch in range(start_epoch, args.epochs_stage1):
        model.train()

        if accelerator.is_main_process:
            log_info(accelerator, f"\n{'=' * 60}")
            log_info(accelerator, f"Epoch {epoch + 1}/{args.epochs_stage1}")
            log_info(accelerator, f"{'=' * 60}")
            pbar = tqdm(train_loader, desc="Training", total=len(train_loader))
        else:
            pbar = train_loader

        epoch_loss = 0.0
        epoch_acc = 0.0
        num_batches = 0

        for batch in pbar:
            with accelerator.accumulate(model):
                outputs = model(
                    batch['mmwave_pointcloud'],
                    batch['labels']
                )

                loss = outputs['loss']

                optimizer.zero_grad()
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)

                optimizer.step()
                scheduler.step()

            # Collect metrics
            gathered_loss = accelerator.gather(outputs['loss']).mean()
            gathered_acc = accelerator.gather(outputs['accuracy']).mean()

            epoch_loss += gathered_loss.item()
            epoch_acc += gathered_acc.item()
            num_batches += 1

            if accelerator.is_main_process:
                pbar.set_postfix({
                    'loss': f'{gathered_loss.item():.4f}',
                    'acc': f'{gathered_acc.item():.2%}'
                })

        # Epoch Statistics
        epoch_loss /= num_batches
        epoch_acc /= num_batches

        if accelerator.is_main_process:
            log_info(accelerator, f"\n📊 Epoch {epoch + 1} Training Statistics:")
            log_info(accelerator, f"  Train Loss:    {epoch_loss:.4f}")
            log_info(accelerator, f"  Train Acc:     {epoch_acc:.2%}")

        torch.cuda.empty_cache()

        # Validation
        val_acc = validate_stage1(model, val_loader, accelerator)

        torch.cuda.empty_cache()

        if accelerator.is_main_process:
            log_info(accelerator, f"  Validation Acc:  {val_acc:.2%}")

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                save_checkpoint_stage1(
                    accelerator,
                    model,
                    optimizer,
                    epoch,
                    os.path.join(args.output_dir, 'stage1_best.pth'),
                    {'val_acc': val_acc},
                    decouple=args.decouple_stage1
                )
                log_info(accelerator, f"  ✨ New best! Val Acc: {val_acc:.2%}")

            # Save latest model
            save_checkpoint_stage1(
                accelerator,
                model,
                optimizer,
                epoch,
                os.path.join(args.output_dir, 'stage1_latest.pth'),
                {'val_acc': val_acc},
                decouple=args.decouple_stage1
            )

    if accelerator.is_main_process:
        log_info(accelerator, "\n" + "=" * 80)
        log_info(accelerator, f"🎉 Stage 1 Completed! Best Val Acc: {best_val_acc:.2%}")
        log_info(accelerator, "=" * 80)

    # Return trained models
    unwrapped_model = accelerator.unwrap_model(model)
    return unwrapped_model.mmwave_encoder, unwrapped_model.mmwave_projector


@torch.no_grad()
def validate_stage1(
        model: nn.Module,
        val_loader: DataLoader,
        accelerator: Accelerator
) -> float:
    """Stage 1 Validation"""
    model.eval()

    if accelerator.is_main_process:
        pbar = tqdm(val_loader, desc="Validating", leave=False)
    else:
        pbar = val_loader

    total_correct = 0
    total_samples = 0

    for batch in pbar:
        outputs = model(
            batch['mmwave_pointcloud'],
            batch['labels']
        )

        logits = outputs['logits']
        preds = logits.argmax(dim=1)

        gathered_preds = accelerator.gather(preds)
        gathered_labels = accelerator.gather(batch['labels'])

        correct = (gathered_preds == gathered_labels).sum().item()
        total_correct += correct
        total_samples += gathered_labels.size(0)

        if accelerator.is_main_process:
            current_acc = total_correct / total_samples if total_samples > 0 else 0
            pbar.set_postfix({'acc': f'{current_acc:.2%}'})

    acc = total_correct / total_samples if total_samples > 0 else 0

    model.train()
    return acc