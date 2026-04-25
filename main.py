"""
mmWave Pure Classification + VLM Direct Injection
"""

import os
import argparse
import json
import yaml
import torch
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed
import logging

from utils.logger import setup_file_logger, log_info
from engine.trainer_stage1 import train_stage1
from engine.trainer_stage2 import train_stage2

# ============================================================================
# Cache directory configuration - Avoid accessing home directory
# ============================================================================
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="mmWave Pure Classification + VLM Direct Injection")

    # The config file argument to load defaults
    parser.add_argument('--config_file', type=str, default='configs/default_config.yaml', help='Path to yaml config file')

    # Allow overriding base settings from CLI if needed
    parser.add_argument('--experiment', type=str, default=None)
    parser.add_argument('--split_file', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--num_workers', type=int, default=None)

    parser.add_argument('--run_stage1', action='store_true')
    parser.add_argument('--run_stage2', action='store_true')
    parser.add_argument('--run_all', action='store_true')

    args = parser.parse_args()

    # Load YAML Configuration
    if os.path.exists(args.config_file):
        with open(args.config_file, 'r') as f:
            config = yaml.safe_load(f)
    else:
        config = {}
        print(f"Warning: Config file {args.config_file} not found. Proceeding with CLI arguments only.")

    # Override YAML values with explicitly passed CLI arguments
    for key, value in vars(args).items():
        if value is not None or key not in config:
            # For booleans that default to False in argparse action='store_true'
            if isinstance(value, bool) and value == False and key in config:
                continue
            config[key] = value

    return argparse.Namespace(**config)


def main():
    args = parse_args()

    # Set default paths if they are empty
    if not args.split_file:
        # NOTE: Update the base path below if necessary
        args.split_file = f'path/to/dataset_index/{args.experiment}.json'

    if not args.output_dir:
        decouple_suffix = "decouple" if args.decouple_stage1 else "coupled"
        freeze_suffix = "freeze" if args.freeze_mmwave_stage2 else "unfreeze"
        modality_suffix = args.modality_mode
        projector_suffix = args.projector_type
        lora_suffix = "lora" if args.use_lora else "freeze"
        prompt_suffix = args.prompt_style

        args.output_dir = (
            f'./checkpoints_{args.experiment}_{decouple_suffix}_'
            f'{freeze_suffix}_{modality_suffix}_{args.description_ratio}_'
            f'{projector_suffix}_{lora_suffix}_{prompt_suffix}'
        )

    # Initialize Accelerator
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
    accelerator = Accelerator(
        mixed_precision='bf16',
        gradient_accumulation_steps=1,
        kwargs_handlers=[ddp_kwargs]
    )

    set_seed(args.seed)

    # Create output directory and setup logging
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

        # Set up file logger
        log_file = setup_file_logger(args.output_dir, 'training')
        log_info(accelerator, f"Log file: {log_file}")

        with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
            json.dump(vars(args), f, indent=2)

        log_info(accelerator, "=" * 80)
        log_info(accelerator, "mmWave Pure Classification + VLM Sequence Injection")
        log_info(accelerator, "=" * 80)
        log_info(accelerator, f"Experiment: {args.experiment}")
        log_info(accelerator, f"Output Directory: {args.output_dir}")
        log_info(accelerator, f"Number of Devices: {accelerator.num_processes}")
        log_info(accelerator, "=" * 80)

        log_info(accelerator, "\nTraining Strategy:")
        log_info(accelerator, f"  Stage 1:")
        if args.decouple_stage1:
            log_info(accelerator, f"    - 🔥 Decoupled Mode: Classification head after Encoder")
            log_info(accelerator, f"    - Classification loss only affects mmWave Encoder")
            log_info(accelerator, f"    - Does not train Projector")
            log_info(accelerator, f"    - Uses CLS token (position 0)")
        else:
            log_info(accelerator, f"    - 🔥 Coupled Mode: Classification head after Projector")
            log_info(accelerator, f"    - Classification loss affects both Encoder and Projector")
            log_info(accelerator, f"    - Encoder → Projector({args.projector_type}, 2048→4096) → Extract CLS to classify")

            if args.projector_type == 'single':
                log_info(accelerator, f"      Arch: Linear(2048→4096) + LN + GELU + Dropout")
            elif args.projector_type == 'single_residual':
                log_info(accelerator, f"      Arch: Linear(2048→4096) + Residual Block(4096→4096)")
            elif args.projector_type == 'double':
                log_info(accelerator, f"      Arch: Linear(2048→3072→4096) Double Layer")
            log_info(accelerator, f"    - Projector dropout: 0.1")
            log_info(accelerator, f"    - Token order adjustment: [cls, seq...] → [seq..., cls]")

        log_info(accelerator, f"  Stage 2:")
        if args.freeze_mmwave_stage2:
            log_info(accelerator, f"    - 🔥 Freeze Encoder (Using Stage1 weights)")
        else:
            log_info(accelerator, f"    - 🔥 Joint Train Encoder (Finetune Stage1 weights)")

        if args.decouple_stage1:
            log_info(accelerator, f"    - 🔥 Projector learned from scratch ({args.projector_type}, 2048→4096)")  # 🔥 Display type
        else:
            log_info(accelerator, f"    - 🔥 Projector continues finetuning ({args.projector_type}, using Stage1 weights)")  # 🔥 Display type

        log_info(accelerator, f"    - 🔥 Token sequence: [seq..., cls] masquerading as vision sequence")

        if args.use_lora:
            log_info(accelerator,
                     f"    - 🔥 LoRA Finetune {args.modality_mode.upper()}: r={args.lora_r}, alpha={args.lora_alpha}")
        else:
            log_info(accelerator, f"    - 🔥 {args.modality_mode.upper()} frozen (No training)")

        # 🔥 Validation strategy logging
        log_info(accelerator, f"\n  Validation Strategy:")
        log_info(accelerator, f"    - Evaluation Metric: Action Category Accuracy")

        if args.description_ratio == 1.0:
            log_info(accelerator, f"    - Training Format: 100% Analysis + Answer")
            log_info(accelerator, f"    - Validation Format: Generates Analysis + Answer")
        elif args.description_ratio == 0.0:
            log_info(accelerator, f"    - Training Format: 100% Answer only")
            log_info(accelerator, f"    - Validation Format: Generates Answer only")
        else:
            log_info(accelerator,
                     f"    - Training Format: {args.description_ratio:.0%} Analysis+Answer, {1 - args.description_ratio:.0%} Answer only")
            log_info(accelerator, f"    - Validation Format: Generates proportionally to training ratio")

        log_info(accelerator, f"    - Best Model: Selected based on action category accuracy")

        log_info(accelerator, "=" * 80)

    if args.run_all:
        args.run_stage1 = True
        args.run_stage2 = True

    mmwave_encoder = None
    mmwave_projector = None

    try:
        if args.run_stage1:
            mmwave_encoder, mmwave_projector = train_stage1(args, accelerator)
            torch.cuda.empty_cache()
            accelerator.wait_for_everyone()

        if args.run_stage2:
            train_stage2(args, accelerator, mmwave_encoder, mmwave_projector)

        if accelerator.is_main_process:
            log_info(accelerator, "\n" + "=" * 80)
            log_info(accelerator, "🎉 Training Completed!")
            log_info(accelerator, "=" * 80)

    except Exception as e:
        logger.error(f"Error during training: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()