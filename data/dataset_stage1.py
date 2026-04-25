import torch
import logging
from torch.utils.data import Dataset
from typing import List, Dict
from dataloader import PointCloudDataset

logger = logging.getLogger(__name__)

class Stage1Dataset(Dataset):
    """Stage 1 Dataset: mmWave Point Cloud"""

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
            logger.info(f"✓ Stage1Dataset Initialized")
            logger.info(f"  Dataset size: {len(self.base_dataset)}")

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