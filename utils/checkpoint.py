import os
import torch
import logging
from typing import Optional, Dict
from peft import get_peft_model_state_dict

logger = logging.getLogger(__name__)

def save_checkpoint_stage1(
        accelerator,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        save_path: str,
        extra_info: Optional[Dict] = None,
        decouple: bool = True
):
    """Save Stage 1 checkpoint"""
    if not accelerator.is_main_process:
        return

    unwrapped_model = accelerator.unwrap_model(model)

    checkpoint = {
        'epoch': epoch,
        'mmwave_encoder': unwrapped_model.mmwave_encoder.state_dict(),
        'classification_head': unwrapped_model.classification_head.state_dict(),
        'optimizer': optimizer.state_dict(),
        'decouple': decouple
    }

    # Save Projector in coupled mode
    if not decouple and unwrapped_model.mmwave_projector is not None:
        checkpoint['mmwave_projector'] = unwrapped_model.mmwave_projector.state_dict()

    if extra_info:
        checkpoint.update(extra_info)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(checkpoint, save_path)
    logger.info(f"✓ Checkpoint saved: {save_path}")


def save_checkpoint_stage2(
        accelerator,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        scheduler,
        save_path: str,
        extra_info: Optional[Dict] = None
):
    """Save Stage 2 checkpoint"""
    if not accelerator.is_main_process:
        return

    unwrapped_model = accelerator.unwrap_model(model)

    checkpoint = {
        'epoch': epoch,
        'mmwave_projector': unwrapped_model.mmwave_projector.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
    }

    if hasattr(unwrapped_model.model, 'peft_config'):
        checkpoint['lora_weights'] = get_peft_model_state_dict(unwrapped_model.model)

    # Save Encoder weights regardless of freeze status
    checkpoint['mmwave_encoder'] = unwrapped_model.mmwave_encoder.state_dict()

    if extra_info:
        checkpoint.update(extra_info)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(checkpoint, save_path)
    logger.info(f"✓ Checkpoint saved: {save_path}")