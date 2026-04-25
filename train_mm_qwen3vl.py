"""
mmWave 纯分类 + VLM 直接注入
==========================================

Stage 1:
- mmWave CLS → Classification (可选解耦/非解耦)
- 解耦模式: 分类头在Encoder后，损失只影响Encoder
- 非解耦模式: 分类头在Projector后，损失同时影响Encoder和Projector

Stage 2:
- mmWave CLS + Sequence Token 伪装成视觉 token
- Qwen3-VL-8B LoRA微调
- 验证: 动作类别用准确率，动作描述用语义相似度

用法:
accelerate launch --config_file accelerate_config.yaml train_mm_qwen3vl.py --run_all
accelerate launch --config_file accelerate_config.yaml train_mm_qwen3vl.py --test_only
"""

import os

# ============================================================================
# 缓存目录配置 - 避免访问home目录
# ============================================================================

# 其他设置
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3VLForConditionalGeneration
from transformers import get_cosine_schedule_with_warmup
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed
from tqdm.auto import tqdm
import argparse
import json
import logging
from pathlib import Path
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from typing import Dict, Tuple, List, Optional
import pandas as pd
from datetime import datetime
from pointcloud.pointnet import PointNetLSTM
from dataloader import PointCloudDataset
from sentence_transformers import SentenceTransformer, util
import glob

# ============================================================================
# 日志配置
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def setup_file_logger(log_dir: str, log_name: str):
    """设置文件日志记录器"""
    os.makedirs(log_dir, exist_ok=True)

    # 创建带时间戳的日志文件名
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'{log_name}_{timestamp}.log')

    # 创建文件处理器
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)

    # 设置格式
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)

    # 添加到logger
    logger.addHandler(file_handler)

    return log_file

def log_info(accelerator: Accelerator, message: str):
    """只在主进程打印日志"""
    if accelerator.is_main_process:
        logger.info(message)


# ============================================================================
# 投影层
# ============================================================================

class mmWaveProjector(nn.Module):
    """mmWave 投影层: 2048 → 4096 (支持单层/单层+残差/双层)"""

    def __init__(
            self,
            mmwave_dim: int = 2048,
            hidden_size: int = 4096,
            dropout: float = 0.1,
            projector_type: str = 'single',  # 🔥 'single', 'single_residual', 'double'
    ):
        super().__init__()

        self.projector_type = projector_type

        if projector_type == 'single':
            # ✅ 单层映射（原版，无残差）
            self.projector = nn.Sequential(
                nn.Linear(mmwave_dim, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(dropout)
            )

        elif projector_type == 'single_residual':
            # ✅ 单层 + 残差连接
            # 先升维到4096
            self.input_proj = nn.Linear(mmwave_dim, hidden_size)

            # 1个残差块
            self.residual_block = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(dropout)
            )

        elif projector_type == 'double':
            # ✅ 双层渐进式映射
            intermediate_dim = (mmwave_dim + hidden_size) // 2  # 3072

            self.projector = nn.Sequential(
                # Layer 1: 2048 → 3072
                nn.Linear(mmwave_dim, intermediate_dim),
                nn.LayerNorm(intermediate_dim),
                nn.GELU(),
                nn.Dropout(dropout),

                # Layer 2: 3072 → 4096
                nn.Linear(intermediate_dim, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(dropout)
            )

        else:
            raise ValueError(f"Unknown projector_type: {projector_type}. "
                             f"Choose from ['single', 'single_residual', 'double']")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 2048] 或 [B*N, 2048]
        Returns:
            [B, 4096] 或 [B*N, 4096]
        """
        if self.projector_type == 'single_residual':
            # 单层+残差：先升维，再加残差
            x = self.input_proj(x)  # [B, 2048] → [B, 4096]
            x = x + self.residual_block(x)  # 残差连接
            return x
        else:
            # single 或 double：直接前馈
            return self.projector(x)


# ============================================================================
# Stage 1: 纯分类 (支持解耦/非解耦)
# ============================================================================

class Stage1_ClassificationModel(nn.Module):
    """
    Stage 1 分类模型 (支持解耦/非解耦)

    解耦模式 (decouple=True):
    - mmWave Encoder (2048) → Classification Head
    - 不使用 Projector
    - 分类损失只影响 Encoder

    非解耦模式 (decouple=False):
    - mmWave Encoder (2048) → Projector (4096) → Classification Head
    - 分类损失同时影响 Encoder 和 Projector
    """

    def __init__(
            self,
            mmwave_encoder: nn.Module,
            mmwave_projector: Optional[nn.Module] = None,
            num_classes: int = 55,
            dropout: float = 0.3,
            decouple: bool = True
    ):
        super().__init__()

        self.mmwave_encoder = mmwave_encoder
        self.mmwave_projector = mmwave_projector
        self.decouple = decouple

        # 根据模式选择输入维度
        input_dim = 2048 if decouple else 4096

        # 分类头
        self.classification_head = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(
            self,
            mmwave_pointcloud: torch.Tensor,
            labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        B = mmwave_pointcloud.size(0)
        device = mmwave_pointcloud.device

        # 1. mmWave Encoder 提取特征
        mmwave_full = self.mmwave_encoder.extract_features(
            mmwave_pointcloud, return_sequence=True
        )  # [B, 101, 2048] - [cls, seq0, seq1, ..., seq99]

        # 2. 根据模式选择分类输入
        if self.decouple:
            # 🔥 解耦模式：直接用位置0的cls token
            mmwave_cls = mmwave_full[:, 0, :]  # [B, 2048]
            cls_input = mmwave_cls
        else:
            # 🔥 耦合模式：
            # 2.1 调整顺序为 [seq..., cls]
            mmwave_reordered = torch.cat([
                mmwave_full[:, 1:, :],  # [B, 100, 2048] - seq
                mmwave_full[:, 0:1, :]  # [B, 1, 2048] - cls
            ], dim=1)  # [B, 101, 2048]

            # 2.2 映射层处理全部101个token
            if self.mmwave_projector is None:
                raise ValueError("非解耦模式需要提供 mmwave_projector")

            mmwave_projected = self.mmwave_projector(
                mmwave_reordered.reshape(-1, 2048)  # [B*101, 2048]
            ).reshape(B, 101, -1)  # [B, 101, 4096]

            # 2.3 只用最后一个token (cls) 做分类
            cls_input = mmwave_projected[:, -1, :]  # [B, 4096]

        # 3. 分类
        logits = self.classification_head(cls_input)  # [B, num_classes]

        # 4. 计算损失
        loss = torch.tensor(0.0, device=device)
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        # 5. 计算准确率
        acc = torch.tensor(0.0, device=device)
        if labels is not None:
            with torch.no_grad():
                acc = (logits.argmax(dim=1) == labels).float().mean()

        return {
            'loss': loss,
            'accuracy': acc,
            'logits': logits.detach()
        }


# ============================================================================
# Stage 1 数据集
# ============================================================================

class Stage1Dataset(Dataset):
    """Stage 1 数据集: mmWave 点云"""

    def __init__(
            self,
            split_file: str,
            split: str,
            max_pc_frames: int = 100,
            normalize: bool = True,
            verbose: bool = False
    ):
        self.base_dataset = PointCloudDataset(
            split_file=split_file,
            split=split,
            max_pc_frames=max_pc_frames,
            normalize=normalize,
            verbose=verbose
        )

        if verbose:
            logger.info(f"✓ Stage1Dataset 初始化")
            logger.info(f"  数据集大小: {len(self.base_dataset)}")

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.base_dataset[idx]

        return {
            'mmwave_pointcloud': sample['mmwave_pointcloud'],
            'label': sample['label'],
            'info': sample['info']
        }


def collate_fn_stage1(batch: List[Dict]) -> Dict:
    """Stage 1 Collate"""
    mmwave_list = []
    labels = []

    for sample in batch:
        mmwave_list.append(sample['mmwave_pointcloud'])
        labels.append(sample['label'])

    # Pad mmwave
    max_len = max(m.size(0) for m in mmwave_list)
    mmwave_padded = []
    for m in mmwave_list:
        if m.size(0) < max_len:
            pad = torch.zeros(max_len - m.size(0), m.size(1), m.size(2))
            m = torch.cat([m, pad], dim=0)
        mmwave_padded.append(m)

    return {
        'mmwave_pointcloud': torch.stack(mmwave_padded, dim=0),
        'labels': torch.tensor(labels, dtype=torch.long)
    }


# ============================================================================
# Stage 1 训练
# ============================================================================

def train_stage1(args: argparse.Namespace, accelerator: Accelerator) -> Tuple[nn.Module, Optional[nn.Module]]:
    """
    Stage 1 训练

    Returns:
        Tuple[nn.Module, Optional[nn.Module]]: (mmwave_encoder, mmwave_projector)
        - 解耦模式: 返回 (encoder, None)
        - 非解耦模式: 返回 (encoder, projector)
    """

    log_info(accelerator, "=" * 80)
    mode_desc = "解耦模式 (分类头在Encoder后)" if args.decouple_stage1 else "非解耦模式 (分类头在Projector后)"
    log_info(accelerator, f"Stage 1: {mode_desc}")
    log_info(accelerator, "=" * 80)

    # ========== 数据集 ==========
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

    log_info(accelerator, f"✓ 训练集: {len(train_dataset)} 样本")
    log_info(accelerator, f"✓ 验证集: {len(val_dataset)} 样本")
    log_info(accelerator, f"✓ 类别数: {num_classes}")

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

    # ========== 创建模型 ==========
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

    # 非解耦模式需要 Projector
    mmwave_projector = None
    if not args.decouple_stage1:
        mmwave_projector = mmWaveProjector(
            mmwave_dim=2048,
            hidden_size=4096,
            dropout=0.1,
            projector_type=args.projector_type  # 🔥 使用参数
        )

    model = Stage1_ClassificationModel(
        mmwave_encoder=mmwave_encoder,
        mmwave_projector=mmwave_projector,
        num_classes=num_classes,
        dropout=0.3,
        decouple=args.decouple_stage1
    )

    # ========== 参数统计 ==========
    if accelerator.is_main_process:
        encoder_params = sum(p.numel() for p in model.mmwave_encoder.parameters())
        cls_params = sum(p.numel() for p in model.classification_head.parameters())
        total_params = encoder_params + cls_params

        log_info(accelerator, f"\n{'=' * 70}")
        log_info(accelerator, "模型参数统计")
        log_info(accelerator, f"{'=' * 70}")
        log_info(accelerator, f"  mmWave Encoder:    {encoder_params / 1e6:8.2f}M")

        if mmwave_projector is not None:
            projector_params = sum(p.numel() for p in model.mmwave_projector.parameters())
            log_info(accelerator, f"  mmWave Projector:  {projector_params / 1e6:8.2f}M")
            total_params += projector_params

        log_info(accelerator, f"  Classification:    {cls_params / 1e6:8.2f}M")
        log_info(accelerator, f"{'-' * 70}")
        log_info(accelerator, f"  总计:              {total_params / 1e6:8.2f}M")
        log_info(accelerator, f"{'=' * 70}\n")

    # ========== 优化器 ==========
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

    # ========== 断点恢复 ==========
    start_epoch = 0
    best_val_acc = 0.0

    if not args.no_auto_resume:
        resume_path = args.resume_stage1
        if resume_path is None:
            best_ckpt = os.path.join(args.output_dir, 'stage1_best.pth')
            latest_ckpt = os.path.join(args.output_dir, 'stage1_latest.pth')

            # 🔥 修改：检查是否已完成训练
            if os.path.exists(latest_ckpt):
                latest_checkpoint = torch.load(latest_ckpt, map_location='cpu')
                latest_epoch = latest_checkpoint.get('epoch', -1)

                # 检查是否已训练完成
                if latest_epoch >= args.epochs_stage1 - 1:
                    # 已完成训练，直接加载最佳模型
                    if os.path.exists(best_ckpt):
                        resume_path = best_ckpt
                        log_info(accelerator, f"✓ Stage 1 已完成训练，加载最佳模型")
                    else:
                        resume_path = latest_ckpt
                        log_info(accelerator, f"⚠ Stage 1 已完成但未找到最佳模型，使用最新模型")
                else:
                    # 未完成训练，继续训练
                    resume_path = latest_ckpt
                    log_info(accelerator, f"Stage 1 未完成 (Epoch {latest_epoch + 1}/{args.epochs_stage1})，继续训练")
            elif os.path.exists(best_ckpt):
                # 只有 best 存在的情况
                resume_path = best_ckpt

        if resume_path and os.path.exists(resume_path):
            log_info(accelerator, f"从 checkpoint 恢复: {resume_path}")
            try:
                checkpoint = torch.load(resume_path, map_location='cpu')
                model.mmwave_encoder.load_state_dict(checkpoint['mmwave_encoder'])

                if 'mmwave_projector' in checkpoint and mmwave_projector is not None:
                    model.mmwave_projector.load_state_dict(checkpoint['mmwave_projector'])

                model.classification_head.load_state_dict(checkpoint['classification_head'])
                optimizer.load_state_dict(checkpoint['optimizer'])
                start_epoch = checkpoint.get('epoch', 0) + 1
                best_val_acc = checkpoint.get('val_acc', 0.0)

                # 🔥 如果已完成训练，跳过训练循环
                if start_epoch >= args.epochs_stage1:
                    log_info(accelerator, f"✓ Stage 1 已在 Epoch {start_epoch} 完成，跳过训练")
                    log_info(accelerator, f"✓ 最佳验证准确率: {best_val_acc:.2%}")
                    start_epoch = args.epochs_stage1  # 确保不进入训练循环
                else:
                    log_info(accelerator, f"✓ 成功恢复到 Epoch {start_epoch}, Best Acc: {best_val_acc:.2%}")
            except Exception as e:
                log_info(accelerator, f"⚠ 恢复失败: {e}")
                start_epoch = 0
                best_val_acc = 0.0

    # ========== Accelerate Prepare ==========
    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler
    )

    # ========== 训练循环 ==========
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

            # 收集指标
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

        # Epoch 统计
        epoch_loss /= num_batches
        epoch_acc /= num_batches

        if accelerator.is_main_process:
            log_info(accelerator, f"\n📊 Epoch {epoch + 1} 训练统计:")
            log_info(accelerator, f"  训练损失:    {epoch_loss:.4f}")
            log_info(accelerator, f"  训练准确率:  {epoch_acc:.2%}")

        torch.cuda.empty_cache()

        # 验证
        val_acc = validate_stage1(model, val_loader, accelerator)

        torch.cuda.empty_cache()

        if accelerator.is_main_process:
            log_info(accelerator, f"  验证准确率:  {val_acc:.2%}")

            # 保存最佳模型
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

            # 保存最新模型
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
        log_info(accelerator, f"🎉 Stage 1 完成! 最佳验证准确率: {best_val_acc:.2%}")
        log_info(accelerator, "=" * 80)

    # 返回训练好的模型
    unwrapped_model = accelerator.unwrap_model(model)
    return unwrapped_model.mmwave_encoder, unwrapped_model.mmwave_projector


@torch.no_grad()
def validate_stage1(
        model: nn.Module,
        val_loader: DataLoader,
        accelerator: Accelerator
) -> float:
    """Stage 1 验证"""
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


def save_checkpoint_stage1(
        accelerator: Accelerator,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        save_path: str,
        extra_info: Optional[Dict] = None,
        decouple: bool = True
):
    """保存 Stage 1 checkpoint"""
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

    # 非解耦模式保存 Projector
    if not decouple and unwrapped_model.mmwave_projector is not None:
        checkpoint['mmwave_projector'] = unwrapped_model.mmwave_projector.state_dict()

    if extra_info:
        checkpoint.update(extra_info)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(checkpoint, save_path)
    logger.info(f"✓ Checkpoint saved: {save_path}")


# ============================================================================
# Stage 2: 直接注入 + 指令微调
# ============================================================================

class Stage2_InstructionModel(nn.Module):
    """Stage 2: 序列伪装视觉 + 指令微调"""

    def __init__(
            self,
            mmwave_encoder: nn.Module,
            mmwave_projector: nn.Module,
            model,
            tokenizer,
            modality_mode: str = 'vision',
            freeze_mmwave: bool = True,
            use_lora: bool = True,  # ✅ 只保留这个参数
            lora_r: int = 8,
            lora_alpha: int = 16
    ):
        super().__init__()

        self.mmwave_encoder = mmwave_encoder
        self.mmwave_projector = mmwave_projector
        self.model = model
        self.tokenizer = tokenizer
        self.modality_mode = modality_mode

        # Encoder 处理（保持不变）
        if freeze_mmwave:
            for param in self.mmwave_encoder.parameters():
                param.requires_grad = False
            self.mmwave_encoder.eval()
            logger.info("✓ mmWave Encoder frozen (使用Stage 1权重)")
        else:
            for param in self.mmwave_encoder.parameters():
                param.requires_grad = True
            logger.info("✓ mmWave Encoder trainable (联合训练)")

        # Projector 处理（保持不变）
        for param in self.mmwave_projector.parameters():
            param.requires_grad = True
        logger.info("✓ mmWave Projector trainable (从零学习或微调2048→4096映射)")

        # 🔥 简化 VLM/LLM 处理逻辑
        if use_lora:
            # 方案A: LoRA 微调
            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=[
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"
                ],
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM"
            )
            self.model = get_peft_model(self.model, lora_config)
            logger.info(f"✓ {'VLM' if modality_mode == 'vision' else 'LLM'} with LoRA "
                       f"(r={lora_r}, alpha={lora_alpha})")

            # VLM模式下冻结Vision Encoder
            if modality_mode == 'vision':
                for name, param in self.model.named_parameters():
                    if 'visual' in name:
                        param.requires_grad = False
                logger.info("  ⚠ Vision Encoder frozen (VLM模式)")
        else:
            # 方案B: 冻结 VLM/LLM（不训练）
            for param in self.model.parameters():
                param.requires_grad = False
            logger.info(f"✓ {'VLM' if modality_mode == 'vision' else 'LLM'} frozen (不训练)")

    def forward(
            self,
            mmwave_pointcloud: torch.Tensor,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
            assistant_start_positions: Optional[List[int]] = None
    ) -> torch.Tensor:
        # 1. Extract mmWave features
        if self.mmwave_encoder.training:
            mmwave_full = self.mmwave_encoder.extract_features(
                mmwave_pointcloud, return_sequence=True
            )
        else:
            with torch.no_grad():
                mmwave_full = self.mmwave_encoder.extract_features(
                    mmwave_pointcloud, return_sequence=True
                )

        # 🔥 修改：调整顺序为 [seq..., cls]
        mmwave_seq = torch.cat([
            mmwave_full[:, 1:, :],  # [B, 100, 2048] - seq
            mmwave_full[:, 0:1, :]  # [B, 1, 2048] - cls
        ], dim=1)  # [B, 101, 2048]

        # 2. 投影到4096维
        B = mmwave_seq.size(0)
        mmwave_projected = self.mmwave_projector(
            mmwave_seq.reshape(-1, 2048)
        ).reshape(B, 101, -1).to(torch.bfloat16)

        # 3. 根据模态模式构建输入
        if self.modality_mode == 'vision':
            inputs_embeds, full_attention_mask, full_labels = \
                self._prepare_vision_inputs(
                    mmwave_projected, input_ids, attention_mask, labels, assistant_start_positions
                )
        else:
            inputs_embeds, full_attention_mask, full_labels = \
                self._prepare_text_inputs(
                    mmwave_projected, input_ids, attention_mask, labels, assistant_start_positions
                )

        # 4. Forward
        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention_mask,
            labels=full_labels,
            return_dict=True
        )

        return outputs.loss if labels is not None else outputs.logits

    def _prepare_text_inputs(
            self,
            mmwave_seq: torch.Tensor,  # [B, 101, 4096]
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
            assistant_start_positions: Optional[List[int]] = None  # 🔥 新增
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        文本模态注入：[mmwave_seq: 101] + [text]
        """
        B = mmwave_seq.size(0)
        device = mmwave_seq.device

        embed_layer = self.model.get_input_embeddings()
        text_embeds = embed_layer(input_ids)  # [B, L, 4096]

        # 拼接：[mmwave: 101] + [text: L]
        inputs_embeds = torch.cat([mmwave_seq, text_embeds], dim=1)

        # Attention mask: 101 + L
        mmwave_mask = torch.ones(B, 101, device=device, dtype=attention_mask.dtype)
        full_attention_mask = torch.cat([mmwave_mask, attention_mask], dim=1)

        # 🔥 Labels masking: 清晰的逻辑
        full_labels = None
        if labels is not None:
            # 1. 创建完整的labels: [mmwave部分] + [text部分]
            full_labels = torch.cat([
                torch.full((B, 101), -100, device=device, dtype=labels.dtype),  # mmwave: 全mask
                labels.clone()  # text部分
            ], dim=1)

            # 2. Mask掉prompt部分（只保留assistant的回答）
            if assistant_start_positions is not None:
                for i in range(B):
                    if assistant_start_positions[i] > 0:
                        # mask范围: [101, 101+assistant_start_pos)
                        # 即text部分的前assistant_start_pos个token
                        mask_end = 101 + assistant_start_positions[i]
                        full_labels[i, 101:mask_end] = -100

            # 3. 结果：
            # - full_labels[i, 0:101] = -100 (mmwave部分)
            # - full_labels[i, 101:101+assistant_start_pos] = -100 (prompt部分)
            # - full_labels[i, 101+assistant_start_pos:] = 有效labels (assistant回答部分)

        return inputs_embeds, full_attention_mask, full_labels

    def _prepare_vision_inputs(
            self,
            mmwave_seq: torch.Tensor,  # [B, 101, 4096]
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
            assistant_start_positions: Optional[List[int]] = None  # 🔥 新增
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        视觉模态注入：[<vision_start>] + [mmwave_seq: 101] + [<vision_end>] + [text]
        """
        B = mmwave_seq.size(0)
        device = mmwave_seq.device

        # Vision special tokens
        vision_start_id = 151652
        vision_end_id = 151653

        vision_start = torch.full((B, 1), vision_start_id, device=device, dtype=torch.long)
        vision_end = torch.full((B, 1), vision_end_id, device=device, dtype=torch.long)

        embed_layer = self.model.get_input_embeddings()

        vision_start_embeds = embed_layer(vision_start)
        vision_end_embeds = embed_layer(vision_end)
        text_embeds = embed_layer(input_ids)

        # 拼接: [<vision_start>: 1] + [mmwave: 101] + [<vision_end>: 1] + [text: L]
        inputs_embeds = torch.cat([
            vision_start_embeds,  # [B, 1, 4096]
            mmwave_seq,  # [B, 101, 4096]
            vision_end_embeds,  # [B, 1, 4096]
            text_embeds  # [B, L, 4096]
        ], dim=1)

        # Attention mask: 103 + L
        mmwave_mask = torch.ones(B, 103, device=device, dtype=attention_mask.dtype)
        full_attention_mask = torch.cat([mmwave_mask, attention_mask], dim=1)

        # 🔥 Labels masking: 清晰的逻辑
        full_labels = None
        if labels is not None:
            # 1. 创建完整的labels: [vision tokens + mmwave] + [text部分]
            full_labels = torch.cat([
                torch.full((B, 103), -100, device=device, dtype=labels.dtype),  # vision+mmwave: 全mask
                labels.clone()  # text部分
            ], dim=1)

            # 2. Mask掉prompt部分（只保留assistant的回答）
            if assistant_start_positions is not None:
                for i in range(B):
                    if assistant_start_positions[i] > 0:
                        # mask范围: [103, 103+assistant_start_pos)
                        mask_end = 103 + assistant_start_positions[i]
                        full_labels[i, 103:mask_end] = -100

            # 3. 结果：
            # - full_labels[i, 0:103] = -100 (vision tokens + mmwave部分)
            # - full_labels[i, 103:103+assistant_start_pos] = -100 (prompt部分)
            # - full_labels[i, 103+assistant_start_pos:] = 有效labels (assistant回答部分)

        return inputs_embeds, full_attention_mask, full_labels

    @torch.no_grad()
    def generate(
            self,
            mmwave_pointcloud: torch.Tensor,
            max_new_tokens: int = 128,
            temperature: float = 0.0,
            use_analysis: bool = True,
            prompt_style: str = 'structured'  # 🔥 新增参数
    ) -> List[str]:
        """生成"""
        B = mmwave_pointcloud.size(0)
        device = mmwave_pointcloud.device

        # 1. Extract features
        mmwave_full = self.mmwave_encoder.extract_features(
            mmwave_pointcloud, return_sequence=True
        )

        # 🔥 修改：调整顺序为 [seq..., cls]
        mmwave_seq = torch.cat([
            mmwave_full[:, 1:, :],  # [B, 100, 2048] - seq
            mmwave_full[:, 0:1, :]  # [B, 1, 2048] - cls
        ], dim=1)  # [B, 101, 2048]

        # 2. 投影
        mmwave_projected = self.mmwave_projector(
            mmwave_seq.reshape(-1, 2048)
        )
        mmwave_projected = mmwave_projected.reshape(B, 101, -1)
        mmwave_projected = mmwave_projected.to(torch.bfloat16)

        # 3. 🔥 根据use_analysis构建不同的prompt
        system_prompt = (
            "You are an AI assistant for human action recognition. "
            "Focus solely on body movement patterns. "
            "Ignore environmental factors, user identity, and other contextual variations."
        )

        if prompt_style == 'structured':
            # 代码2风格：结构化
            if use_analysis:
                instruction = (
                    "What action is the person performing? "
                    "Provide your response in the following format:\n"
                    "Analysis: [Your reasoning about the movement patterns]\n"
                    "Answer: [The action category]"
                )
            else:
                instruction = (
                    "What action is the person performing? "
                    "Provide your response in the following format:\n"
                    "Answer: [The action category]"
                )
        else:  # natural
            # 代码1风格：自然语言
            instruction = "What action is the person performing?"

        prompt = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{instruction}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        # 4. Tokenize
        inputs = self.tokenizer(
            [prompt] * B,
            return_tensors='pt',
            padding=True,
            truncation=True
        ).to(device)

        # 5. 构建输入
        if self.modality_mode == 'vision':
            inputs_embeds, attention_mask, _ = self._prepare_vision_inputs(
                mmwave_projected, inputs['input_ids'], inputs['attention_mask'], None
            )
        else:
            inputs_embeds, attention_mask, _ = self._prepare_text_inputs(
                mmwave_projected, inputs['input_ids'], inputs['attention_mask'], None
            )

        # 6. Generate
        try:
            gen_kwargs = {
                'inputs_embeds': inputs_embeds,
                'attention_mask': attention_mask,
                'max_new_tokens': max_new_tokens,
                'pad_token_id': self.tokenizer.pad_token_id,
                'eos_token_id': self.tokenizer.eos_token_id,
            }

            if temperature > 0:
                gen_kwargs.update({
                    'do_sample': True,
                    'temperature': temperature,
                    'top_p': 0.9,
                })
            else:
                gen_kwargs['do_sample'] = False

            outputs = self.model.generate(**gen_kwargs)
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            import traceback
            traceback.print_exc()
            return [""] * B

        # 7. Decode
        try:
            generated_texts = self.tokenizer.batch_decode(
                outputs,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )
        except Exception as e:
            logger.error(f"Decode failed: {e}")
            import traceback
            traceback.print_exc()
            return [""] * B

        # 8. Extract response
        responses = []
        for text in generated_texts:
            try:
                if "<|im_start|>assistant" in text:
                    response = text.split("<|im_start|>assistant")[-1]
                    response = response.replace("<|im_end|>", "").strip()
                    responses.append(response)
                else:
                    responses.append(text.strip())
            except Exception as e:
                logger.error(f"Extract response failed: {e}")
                responses.append("")

        return responses

# ============================================================================
# Stage 2 数据集
# ============================================================================

def build_instruction_data(
        action_text: str,
        action_desc: str,
        use_description: bool = False,
        prompt_style: str = 'structured'  # 🔥 新增参数
) -> str:
    """
    构建指令对话 - 支持两种提示词风格

    Args:
        action_text: 动作类别
        action_desc: 动作描述
        use_description: 是否包含描述
        prompt_style: 'structured' (代码2, 效果好) 或 'natural' (代码1)
    """
    system_prompt = (
        "You are an AI assistant for human action recognition. "
        "Focus solely on body movement patterns. "
        "Ignore environmental factors, user identity, and other contextual variations."
    )

    if prompt_style == 'structured':
        # 🔥 代码2风格：结构化提示（效果好）
        if use_description:
            instruction = (
                "What action is the person performing? "
                "Provide your response in the following format:\n"
                "Analysis: [Your reasoning about the movement patterns]\n"
                "Answer: [The action category]"
            )
            response = (
                f"Analysis: {action_desc}\n"
                f"Answer: {action_text}"
            )
        else:
            instruction = (
                "What action is the person performing? "
                "Provide your response in the following format:\n"
                "Answer: [The action category]"
            )
            response = f"Answer: {action_text}"

    else:  # prompt_style == 'natural'
        # 🔥 代码1风格：自然语言提示
        instruction = "What action is the person performing?"

        if use_description:
            response = (
                f"{action_desc}\n"
                f"This person is {action_text}"
            )
        else:
            response = f"This person is {action_text}"

    conversation = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{instruction}<|im_end|>\n"
        f"<|im_start|>assistant\n{response}<|im_end|>"
    )

    return conversation


class Stage2Dataset(Dataset):
    """Stage 2 指令数据集 - 支持比例控制"""

    def __init__(
            self,
            base_dataset: Dataset,
            tokenizer,
            max_length: int = 128,
            description_ratio: float = 1.0,
            prompt_style: str = 'structured'  # 🔥 新增参数
    ):
        self.base_dataset = base_dataset
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.description_ratio = description_ratio
        self.prompt_style = prompt_style

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.base_dataset[idx]
        action_text = sample['action_text']
        action_desc = sample['action_desc']

        use_description = (torch.rand(1).item() < self.description_ratio)
        conversation = build_instruction_data(
            action_text,
            action_desc,
            use_description,
            prompt_style=self.prompt_style
        )

        # 1. Tokenize完整对话
        tokenized = self.tokenizer(
            conversation,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
            add_special_tokens=True
        )

        # 🔥 修改：不做任何masking，直接使用input_ids作为labels
        # 我们在forward中统一处理masking
        labels = tokenized['input_ids'].copy()

        # 🔥 新增：记录assistant开始的位置
        assistant_marker = "<|im_start|>assistant\n"
        assistant_start_pos = -1

        if assistant_marker in conversation:
            # 计算assistant token开始的位置
            prompt_part = conversation.split(assistant_marker)[0] + assistant_marker
            prompt_tokens = self.tokenizer(
                prompt_part,
                max_length=self.max_length,
                truncation=True,
                padding=False,
                return_tensors=None,
                add_special_tokens=True
            )
            assistant_start_pos = len(prompt_tokens['input_ids'])

        result = {
            'mmwave_pointcloud': sample['mmwave_pointcloud'],
            'input_ids': tokenized['input_ids'],
            'attention_mask': tokenized['attention_mask'],
            'labels': labels,  # 🔥 未mask的labels
            'assistant_start_pos': assistant_start_pos,  # 🔥 新增：assistant开始位置
            'action_text': action_text,
            'action_desc': action_desc,
            'use_description': use_description,
            'instruction_format': 'analysis+answer' if use_description else 'answer_only',
            'scene': sample['info'].get('scene', 'unknown'),
            'user': sample['info'].get('user', 'unknown'),
            'path': sample['info'].get('pc_path', 'unknown'),
            'action_id': sample['info'].get('action_id', -1),
            'repeat_id': sample['info'].get('repeat_id', 'unknown')
        }
        return result

def collate_fn_stage2(batch: List[Dict]) -> Dict:
    """Stage 2 Collate"""
    mmwave_list = []
    input_ids_list = []
    attention_mask_list = []
    labels_list = []
    assistant_start_positions = []  # 🔥 新增
    action_texts = []
    action_descs = []
    use_descriptions = []

    # 收集原始样本信息
    scenes = []
    users = []
    paths = []
    action_ids = []
    repeat_ids = []

    for sample in batch:
        mmwave_list.append(sample['mmwave_pointcloud'])
        input_ids_list.append(torch.tensor(sample['input_ids']))
        attention_mask_list.append(torch.tensor(sample['attention_mask']))
        labels_list.append(torch.tensor(sample['labels']))
        assistant_start_positions.append(sample['assistant_start_pos'])  # 🔥 新增
        action_texts.append(sample['action_text'])
        action_descs.append(sample['action_desc'])
        use_descriptions.append(sample['use_description'])

        scenes.append(sample.get('scene', 'unknown'))
        users.append(sample.get('user', 'unknown'))
        paths.append(sample.get('path', 'unknown'))
        action_ids.append(sample.get('action_id', -1))
        repeat_ids.append(sample.get('repeat_id', 'unknown'))

    # Pad mmwave
    max_mmwave_len = max(m.size(0) for m in mmwave_list)
    mmwave_padded = []
    for m in mmwave_list:
        if m.size(0) < max_mmwave_len:
            pad = torch.zeros(max_mmwave_len - m.size(0), m.size(1), m.size(2))
            m = torch.cat([m, pad], dim=0)
        mmwave_padded.append(m)

    # Pad text
    max_text_len = max(ids.size(0) for ids in input_ids_list)
    input_ids_padded = []
    attention_mask_padded = []
    labels_padded = []

    for input_ids, attention_mask, labels in zip(input_ids_list, attention_mask_list, labels_list):
        pad_len = max_text_len - input_ids.size(0)

        if pad_len > 0:
            input_ids = torch.cat([input_ids, torch.zeros(pad_len, dtype=torch.long)])
            attention_mask = torch.cat([attention_mask, torch.zeros(pad_len, dtype=torch.long)])
            labels = torch.cat([labels, torch.full((pad_len,), -100, dtype=torch.long)])  # padding位置mask

        input_ids_padded.append(input_ids)
        attention_mask_padded.append(attention_mask)
        labels_padded.append(labels)

    return {
        'mmwave_pointcloud': torch.stack(mmwave_padded, dim=0),
        'input_ids': torch.stack(input_ids_padded, dim=0),
        'attention_mask': torch.stack(attention_mask_padded, dim=0),
        'labels': torch.stack(labels_padded, dim=0),
        'assistant_start_positions': assistant_start_positions,  # 🔥 新增
        'action_texts': action_texts,
        'action_descs': action_descs,
        'use_descriptions': use_descriptions,
        'scenes': scenes,
        'users': users,
        'paths': paths,
        'action_ids': action_ids,
        'repeat_ids': repeat_ids
    }

# ============================================================================
# Stage 2 训练
# ============================================================================

def train_stage2(
        args: argparse.Namespace,
        accelerator: Accelerator,
        mmwave_encoder: Optional[nn.Module] = None,
        mmwave_projector: Optional[nn.Module] = None
):
    """Stage 2 训练 - 可选冻结/训练Encoder + 训练Projector"""

    log_info(accelerator, "=" * 80)
    freeze_status = "冻结Encoder" if args.freeze_mmwave_stage2 else "联合训练Encoder"
    log_info(accelerator, f"Stage 2: {freeze_status} + 训练Projector(2048→4096) + LoRA微调")
    log_info(accelerator, "=" * 80)

    # ========== 加载 Stage1 权重 ==========
    checkpoint = None  # 🔄 初始化 checkpoint 变量

    with accelerator.main_process_first():
        if mmwave_encoder is None:
            # 🔥 修复：优先加载best，fallback到latest
            best_path = os.path.join(args.output_dir, 'stage1_best.pth')
            latest_path = os.path.join(args.output_dir, 'stage1_latest.pth')

            if os.path.exists(best_path):
                checkpoint_path = best_path
                log_info(accelerator, f"✓ 找到 Stage1 最佳模型")
            elif os.path.exists(latest_path):
                checkpoint_path = latest_path
                log_info(accelerator, "⚠ stage1_best.pth不存在，使用stage1_latest.pth")
            else:
                raise FileNotFoundError(
                    f"Stage1 checkpoint not found in {args.output_dir}\n"
                    f"Expected: stage1_best.pth or stage1_latest.pth"
                )

            log_info(accelerator, f"加载 Stage1 Encoder: {checkpoint_path}")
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
            log_info(accelerator, "✓ Stage1 Encoder 加载成功")
        else:
            # 🔥 修复：从Stage1直接传入时，也需要加载checkpoint判断Projector模式
            best_path = os.path.join(args.output_dir, 'stage1_best.pth')
            latest_path = os.path.join(args.output_dir, 'stage1_latest.pth')

            if os.path.exists(best_path):
                checkpoint = torch.load(best_path, map_location='cpu')
                log_info(accelerator, f"✓ 从 stage1_best.pth 读取 Stage1 配置")
            elif os.path.exists(latest_path):
                checkpoint = torch.load(latest_path, map_location='cpu')
                log_info(accelerator, f"✓ 从 stage1_latest.pth 读取 Stage1 配置")
            else:
                log_info(accelerator, "⚠ 未找到 Stage1 checkpoint，假设为解耦模式")
                checkpoint = None

        # Projector 处理
        if mmwave_projector is None:
            # 检查 Stage1 是否是非解耦模式
            if checkpoint is not None and 'mmwave_projector' in checkpoint and checkpoint.get('decouple',
                                                                                              True) == False:
                # 非解耦模式: 加载 Stage1 的 Projector 权重
                mmwave_projector = mmWaveProjector(
                    mmwave_dim=2048,
                    hidden_size=4096,
                    dropout=0.1,
                    projector_type=args.projector_type  # 🔥 使用参数
                )
                mmwave_projector.load_state_dict(checkpoint['mmwave_projector'])
                log_info(accelerator, "✓ Projector 从 Stage1 加载（非解耦模式，继续微调）")
            else:
                # 解耦模式: 创建新的 Projector
                mmwave_projector = mmWaveProjector(
                    mmwave_dim=2048,
                    hidden_size=4096,
                    dropout=0.1,
                    projector_type=args.projector_type  # 🔥 使用参数
                )
                log_info(accelerator, "✓ Projector 从零初始化（解耦模式，将在Stage2学习）")

        # 数据集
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
            log_info(accelerator, f"加载 VLM: {args.qwen3_model_path}")
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                args.qwen3_model_path,
                dtype=torch.bfloat16,
                device_map=None
            )
            tokenizer = AutoTokenizer.from_pretrained(args.qwen3_model_path)
        else:  # text mode
            log_info(accelerator, f"加载 LLM: {args.llm_model_path}")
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

        log_info(accelerator, f"✓ 训练集: {len(train_dataset)} 样本")
        log_info(accelerator, f"✓ 验证集: {len(val_dataset)} 样本")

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

    # ========== 创建模型 ==========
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

    # 统计参数
    if accelerator.is_main_process:
        total_params = sum(p.numel() for p in stage2_model.parameters())
        trainable_params = sum(p.numel() for p in stage2_model.parameters() if p.requires_grad)

        encoder_params = sum(p.numel() for p in stage2_model.mmwave_encoder.parameters())
        encoder_trainable = sum(p.numel() for p in stage2_model.mmwave_encoder.parameters() if p.requires_grad)
        projector_params = sum(p.numel() for p in stage2_model.mmwave_projector.parameters())

        log_info(accelerator, f"\n{'=' * 70}")
        log_info(accelerator, "模型参数统计")
        log_info(accelerator, f"{'=' * 70}")
        log_info(accelerator, f"  总参数:           {total_params / 1e9:.2f}B")
        log_info(accelerator,
                 f"  可训练参数:       {trainable_params / 1e6:.2f}M ({100 * trainable_params / total_params:.2f}%)")
        log_info(accelerator, f"{'-' * 70}")
        log_info(accelerator,
                 f"  mmWave Encoder:   {encoder_params / 1e6:.2f}M (可训练: {encoder_trainable / 1e6:.2f}M)")
        log_info(accelerator, f"  mmWave Projector: {projector_params / 1e6:.2f}M (可训练)")
        log_info(accelerator, f"{'=' * 70}\n")

    # ========== 优化器 ==========
    param_groups = []

    # 1. 映射层参数 - 🔥 使用独立学习率
    projector_params = list(stage2_model.mmwave_projector.parameters())
    if projector_params:
        param_groups.append({
            'params': projector_params,
            'lr': args.lr_projector_stage2,  # 🔥 修改
            'name': 'projector'
        })

    # 2. 编码器参数 - 🔥 使用独立学习率
    if not args.freeze_mmwave_stage2:
        encoder_params = [p for p in stage2_model.mmwave_encoder.parameters() if p.requires_grad]
        if encoder_params:
            param_groups.append({
                'params': encoder_params,
                'lr': args.lr_encoder_stage2,  # 🔥 修改
                'name': 'encoder'
            })

    # 3. LLM/VLM参数 (LoRA) - 🔥 使用独立学习率
    llm_params = [p for p in stage2_model.model.parameters() if p.requires_grad]
    if llm_params:
        param_groups.append({
            'params': llm_params,
            'lr': args.lr_llm_stage2,  # 🔥 修改
            'name': 'llm'
        })

    # 创建优化器
    optimizer = AdamW(param_groups, weight_decay=args.weight_decay)

    # 🔥 修改：日志输出使用新的参数
    if accelerator.is_main_process:
        log_info(accelerator, f"  学习率配置:")
        log_info(accelerator, f"    - Projector: {args.lr_projector_stage2:.2e}")
        if not args.freeze_mmwave_stage2:
            log_info(accelerator, f"    - Encoder:   {args.lr_encoder_stage2:.2e}")
        log_info(accelerator, f"    - LLM/VLM:   {args.lr_llm_stage2:.2e}")
        log_info(accelerator, f"  参数组数: {len(param_groups)}")
        log_info(accelerator, "")

    # 🔥 修改：Scheduler 使用 Projector 的学习率作为基准
    total_steps = args.epochs_stage2 * len(train_loader)
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=args.lr_projector_stage2 * 0.01  # 🔥 修改：使用projector lr
    )

    # ========== 断点恢复 ==========
    start_epoch = 0
    best_val_acc = 0.0

    if not args.no_auto_resume:
        resume_path = args.resume_stage2 or os.path.join(args.output_dir, 'stage2_latest.pth')

        if resume_path and os.path.exists(resume_path):
            log_info(accelerator, f"从 checkpoint 恢复: {resume_path}")
            checkpoint_resume = torch.load(resume_path, map_location='cpu')

            # ✅ 修复：使用 stage2_model 而不是 model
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

            log_info(accelerator, f"✓ 成功恢复到 Epoch {start_epoch}, Best Acc: {best_val_acc:.2%}")

    # ========== Accelerate Prepare ==========
    stage2_model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        stage2_model, optimizer, train_loader, val_loader, scheduler
    )

    # ========== 打印样本示例 ==========
    if accelerator.is_main_process:
        log_info(accelerator, "\n" + "=" * 80)
        log_info(accelerator, "📝 数据样本示例")
        log_info(accelerator, "=" * 80)

        sample_idx = 0
        sample = train_dataset.base_dataset[sample_idx]
        action_text = sample['action_text']
        action_desc = sample['action_desc']

        log_info(accelerator, f"\n原始数据:")
        log_info(accelerator, f"  动作类别: {action_text}")
        log_info(accelerator, f"  动作描述: {action_desc}")

        # 🔥 根据 description_ratio 决定显示哪些格式
        if args.description_ratio > 0:
            log_info(accelerator, f"\n{'─' * 80}")
            log_info(accelerator, "格式1: Analysis + Answer")
            log_info(accelerator, f"{'─' * 80}")
            conversation_with_desc = build_instruction_data(action_text, action_desc, use_description=True)
            log_info(accelerator, conversation_with_desc)

        if args.description_ratio < 1.0:
            log_info(accelerator, f"\n{'─' * 80}")
            log_info(accelerator, "格式2: Answer only")
            log_info(accelerator, f"{'─' * 80}")
            conversation_simple = build_instruction_data(action_text, action_desc, use_description=False)
            log_info(accelerator, conversation_simple)

        log_info(accelerator, f"\n{'─' * 80}")
        log_info(accelerator, f"训练配置:")
        log_info(accelerator, f"{'─' * 80}")
        log_info(accelerator, f"  统一问题: What action is the person performing?")
        if args.description_ratio == 1.0:
            log_info(accelerator, f"  回答格式: 100% Analysis + Answer")
        elif args.description_ratio == 0.0:
            log_info(accelerator, f"  回答格式: 100% Answer only")
        else:
            log_info(accelerator,
                     f"  回答格式: {args.description_ratio:.0%} Analysis+Answer, {1 - args.description_ratio:.0%} Answer only")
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

            # 🔥 修改：显示epoch平均损失，而不是当前batch损失
            if accelerator.is_main_process:
                avg_loss = epoch_loss / num_batches  # 计算到目前为止的平均损失
                pbar.set_postfix({'loss': f'{avg_loss:.4f}'})  # 显示平均损失

        avg_loss = epoch_loss / num_batches

        if accelerator.is_main_process:
            log_info(accelerator, f"\n📊 Epoch {epoch + 1} 训练统计:")
            log_info(accelerator, f"  训练损失:    {avg_loss:.4f}")

        torch.cuda.empty_cache()

        # 在 validate_stage2 返回后
        val_acc, val_results = validate_stage2(stage2_model, val_loader, accelerator, args, epoch)

        # ✅ 同步 val_acc
        val_acc_tensor = torch.tensor([val_acc], device=accelerator.device)
        val_acc_tensor = accelerator.gather(val_acc_tensor)[0]
        val_acc = val_acc_tensor.item()

        torch.cuda.empty_cache()

        # 判断是否新最佳
        is_new_best = val_acc > best_val_acc

        if is_new_best:
            if accelerator.is_main_process:
                df = pd.DataFrame(val_results)

                # 🔥 简化CSV文件名
                csv_filename = f'best_validation_acc_{val_acc:.4f}.csv'

                # 删除旧文件
                old_csv_pattern = os.path.join(args.output_dir, 'best_validation_*.csv')
                for old_csv in glob.glob(old_csv_pattern):
                    try:
                        os.remove(old_csv)
                    except:
                        pass

                best_val_acc = val_acc

                # 保存CSV
                csv_path = os.path.join(args.output_dir, csv_filename)
                df.to_csv(csv_path, index=False, encoding='utf-8')

                log_info(accelerator, f"  ✨ New best! Val Acc: {val_acc:.2%}")
                log_info(accelerator, f"  ✓ 验证结果已保存: {csv_filename}")

                # 保存最佳模型
                save_checkpoint_stage2(
                    accelerator,
                    stage2_model,
                    optimizer,
                    epoch,
                    scheduler,
                    os.path.join(args.output_dir, 'stage2_best.pth'),
                    {'val_acc': val_acc}
                )

            # 确保所有进程同步更新best_val_acc
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                pass  # 主进程已更新
            else:
                best_val_acc = val_acc  # 非主进程也要更新

        # 保存最新模型（只有主进程）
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
        log_info(accelerator, f"🎉 Stage 2 完成! 最佳验证准确率: {best_val_acc:.2%}")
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
    Stage 2 验证 - 根据训练配置决定推理格式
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
                # 提取动作类别
                action_pred = extract_action_from_response(
                    pred,
                    true_action,
                    prompt_style=args.prompt_style
                )

                # 判断准确性
                action_pred_clean = action_pred.lower().strip()
                true_action_clean = true_action.lower().strip()

                is_correct = (
                        action_pred_clean == true_action_clean or
                        true_action_clean in action_pred_clean or
                        action_pred_clean in true_action_clean
                )

                if is_correct:
                    batch_correct += 1

                # 保存结果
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

            # 收集准确率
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

    # 计算准确率
    final_acc = total_correct / total_samples if total_samples > 0 else 0

    # 收集所有进程的验证结果到主进程
    all_results = []
    if accelerator.num_processes > 1:
        gathered_results = [None] * accelerator.num_processes
        torch.distributed.all_gather_object(gathered_results, validation_results)

        if accelerator.is_main_process:
            for results in gathered_results:
                all_results.extend(results)

            # 去重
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

            # 添加连续的 sample_index
            for idx, result in enumerate(all_results):
                result['sample_index'] = idx

            # 添加统计信息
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

    # 打印验证结果
    if accelerator.is_main_process:
        log_info(accelerator, f"\n📊 验证结果:")
        log_info(accelerator, f"  准确率: {final_acc:.2%}")

    return final_acc, all_results


def extract_action_from_response(
        response: str,
        ground_truth: str,
        prompt_style: str = 'structured'  # 🔥 新增参数
) -> str:
    """
    从生成文本中提取动作类别

    Args:
        response: 模型生成的文本
        ground_truth: 真实标签（用于fallback）
        prompt_style: 提示词风格
    """
    response = response.strip()

    if prompt_style == 'structured':
        # 🔥 代码2风格：查找 "Answer:"
        if "Answer:" in response:
            answer_part = response.split("Answer:")[-1].strip()
            action = answer_part.split('.')[0].split('\n')[0].strip()
            return action

        # Fallback: 可能只生成了类别
        if '.' in response:
            action = response.split('.')[0].strip()
            return action

        return response.strip()

    else:  # natural
        # 🔥 代码1风格：查找 "This person is"
        if "This person is" in response:
            action_part = response.split("This person is")[-1].strip()
            action = action_part.split('.')[0].split('\n')[0].split(',')[0].strip()
            return action

        # 模式2: 可能生成了变体 "The person is"
        if "person is" in response.lower():
            lower_response = response.lower()
            idx = lower_response.rfind("person is")
            if idx != -1:
                action_part = response[idx + len("person is"):].strip()
                action = action_part.split('.')[0].split('\n')[0].split(',')[0].strip()
                return action

        # 模式3: 直接返回最后一句
        if '\n' in response:
            last_line = response.split('\n')[-1].strip()
            if last_line:
                return last_line.split('.')[0].strip()

        # 模式4: 返回第一句
        return response.split('.')[0].split('\n')[0].strip()

def save_checkpoint_stage2(
        accelerator: Accelerator,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        scheduler,
        save_path: str,
        extra_info: Optional[Dict] = None
):
    """保存 Stage 2 checkpoint"""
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

    # 无论是否冻结，都保存Encoder权重
    checkpoint['mmwave_encoder'] = unwrapped_model.mmwave_encoder.state_dict()

    if extra_info:
        checkpoint.update(extra_info)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(checkpoint, save_path)
    logger.info(f"✓ Checkpoint saved: {save_path}")

# ============================================================================
# 参数解析 & 主函数
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="mmWave 纯分类 + VLM 直接注入")

    # 基础参数
    parser.add_argument('--experiment', type=str, default='cross_scene')
    parser.add_argument('--split_file', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=None)

    # 数据参数
    parser.add_argument('--num_workers', type=int, default=0)

    # 模型参数
    parser.add_argument('--modality_mode', type=str,
                        choices=['vision', 'text'],
                        default='vision',
                        help='将mmWave token伪装成vision token(VLM)还是text token(LLM)')
    parser.add_argument('--llm_model_path', type=str, default='/data/gyf/mmVLM/model/Qwen3-8B')
    parser.add_argument('--qwen3_model_path', type=str, default='/data/gyf/mmVLM/model/Qwen3-VL-8B-Instruct')

    # Stage 1 参数
    parser.add_argument('--epochs_stage1', type=int, default=30)
    parser.add_argument('--batch_size_stage1', type=int, default=32)
    parser.add_argument('--lr_stage1', type=float, default=5e-5)
    parser.add_argument('--decouple_stage1', action='store_true', default=False,
                        help='Stage 1 解耦模式: 分类头在Encoder后，损失只影响Encoder')

    # Stage 2 参数
    parser.add_argument('--epochs_stage2', type=int, default=10)
    parser.add_argument('--batch_size_stage2', type=int, default=6)
    parser.add_argument('--lr_encoder_stage2', type=float, default=1e-5,
                        help='Stage 2 mmWave Encoder学习率')
    parser.add_argument('--lr_projector_stage2', type=float, default=5e-5,
                        help='Stage 2 mmWave Projector学习率')
    parser.add_argument('--lr_llm_stage2', type=float, default=5e-5,
                        help='Stage 2 VLM/LLM (LoRA)学习率')
    parser.add_argument('--freeze_mmwave_stage2', action='store_true', default=False,
                        help='Stage 2 是否冻结 mmWave Encoder')
    parser.add_argument('--description_ratio', type=float, default=1.0,
                        help='描述+类别格式的比例 (0.0=全类别, 1.0=全描述+类别)')
    parser.add_argument('--use_lora', action='store_true', default=False)
    parser.add_argument('--lora_r', type=int, default=8)
    parser.add_argument('--lora_alpha', type=int, default=16)
    parser.add_argument('--projector_type', type=str,
                        default='single',
                        choices=['single', 'single_residual', 'double'],
                        help='Projector架构: single(单层), single_residual(单层+残差), double(双层)')
    parser.add_argument('--prompt_style', type=str,
                        default='structured',  # 默认使用效果好的
                        choices=['structured', 'natural'],
                        help='提示词风格: structured(结构化), natural(自然语言)')

    # 其他
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)

    # 运行模式
    parser.add_argument('--run_stage1', action='store_true')
    parser.add_argument('--run_stage2', action='store_true')
    parser.add_argument('--run_all', action='store_true')

    # 断点恢复
    parser.add_argument('--resume_stage1', type=str, default=None)
    parser.add_argument('--resume_stage2', type=str, default=None)
    parser.add_argument('--no_auto_resume', action='store_true')

    return parser.parse_args()


def main():
    args = parse_args()

    # 设置默认路径
    if args.split_file is None:
        args.split_file = f'/data/gyf/mmVLM/dataset_index/{args.experiment}.json'

    if args.output_dir is None:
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

    # 初始化 Accelerator
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
    accelerator = Accelerator(
        mixed_precision='bf16',
        gradient_accumulation_steps=1,
        kwargs_handlers=[ddp_kwargs]
    )

    set_seed(args.seed)

    # 创建输出目录和设置日志
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

        # 🔥 添加：设置文件日志
        log_file = setup_file_logger(args.output_dir, 'training')
        log_info(accelerator, f"日志文件: {log_file}")

        with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
            json.dump(vars(args), f, indent=2)

        log_info(accelerator, "=" * 80)
        log_info(accelerator, "mmWave 纯分类 + VLM 序列注入")
        log_info(accelerator, "=" * 80)
        log_info(accelerator, f"实验: {args.experiment}")
        log_info(accelerator, f"输出目录: {args.output_dir}")
        log_info(accelerator, f"设备数: {accelerator.num_processes}")
        log_info(accelerator, "=" * 80)

        log_info(accelerator, "\n训练策略:")
        log_info(accelerator, f"  Stage 1:")
        if args.decouple_stage1:
            log_info(accelerator, f"    - 🔥 解耦模式: 分类头在Encoder后")
            log_info(accelerator, f"    - 分类损失只影响 mmWave Encoder")
            log_info(accelerator, f"    - 不训练 Projector")
            log_info(accelerator, f"    - 使用CLS token (位置0)")
        else:
            log_info(accelerator, f"    - 🔥 非解耦模式: 分类头在Projector后")
            log_info(accelerator, f"    - 分类损失同时影响 Encoder 和 Projector")
            log_info(accelerator, f"    - Encoder → Projector({args.projector_type}, 2048→4096) → 取CLS分类")

            if args.projector_type == 'single':
                log_info(accelerator, f"      架构: Linear(2048→4096) + LN + GELU + Dropout")
            elif args.projector_type == 'single_residual':
                log_info(accelerator, f"      架构: Linear(2048→4096) + Residual Block(4096→4096)")
            elif args.projector_type == 'double':
                log_info(accelerator, f"      架构: Linear(2048→3072→4096) 双层")
            log_info(accelerator, f"    - Projector dropout: 0.1")
            log_info(accelerator, f"    - Token顺序调整: [cls, seq...] → [seq..., cls]")

        log_info(accelerator, f"  Stage 2:")
        if args.freeze_mmwave_stage2:
            log_info(accelerator, f"    - 🔥 冻结Encoder（使用Stage1权重）")
        else:
            log_info(accelerator, f"    - 🔥 联合训练Encoder（微调Stage1权重）")

        if args.decouple_stage1:
            log_info(accelerator, f"    - 🔥 Projector从零学习（{args.projector_type}, 2048→4096）")  # 🔥 显示类型
        else:
            log_info(accelerator, f"    - 🔥 Projector继续微调（{args.projector_type}, 使用Stage1权重）")  # 🔥 显示类型

        log_info(accelerator, f"    - 🔥 Token顺序: [seq..., cls] 伪装成视觉序列")

        if args.use_lora:
            log_info(accelerator,
                     f"    - 🔥 LoRA微调{args.modality_mode.upper()}: r={args.lora_r}, alpha={args.lora_alpha}")
        else:
            log_info(accelerator, f"    - 🔥 {args.modality_mode.upper()}冻结（不训练）")

        # 🔥 修改验证策略部分
        log_info(accelerator, f"\n  验证策略:")
        log_info(accelerator, f"    - 评估指标: 动作类别准确率")

        if args.description_ratio == 1.0:
            log_info(accelerator, f"    - 训练格式: 100% Analysis + Answer")
            log_info(accelerator, f"    - 验证格式: 生成Analysis + Answer")
        elif args.description_ratio == 0.0:
            log_info(accelerator, f"    - 训练格式: 100% Answer only")
            log_info(accelerator, f"    - 验证格式: 仅生成Answer")
        else:
            log_info(accelerator,
                     f"    - 训练格式: {args.description_ratio:.0%} Analysis+Answer, {1 - args.description_ratio:.0%} Answer only")
            log_info(accelerator, f"    - 验证格式: 根据训练比例生成")

        log_info(accelerator, f"    - 最佳模型: 基于动作类别准确率选择")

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
            log_info(accelerator, "🎉 训练完成!")
            log_info(accelerator, "=" * 80)

    except Exception as e:
        logger.error(f"训练出错: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()