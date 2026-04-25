"""
Multimodal Data Loader - mmWave Point Cloud Only
"""
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import random


class PointCloudDataset(Dataset):
    """mmWave Point Cloud Dataset"""

    # Defined at the class level to prevent recreating the dictionary on every __getitem__ call
    ACTION_DESCRIPTIONS = {
        "carrying weight": "A person is holding and transporting an object with effort, arms engaged, and body balanced to support the load.",
        "mopping the floor": "A person is sweeping a broom across the floor with rhythmic arm movements to clean dust or debris.",
        "cutting something": "A person is using a tool like a knife or scissors with controlled hand motions to slice through an object.",
        "wearing a hat": "A person is placing a hat on the head, adjusting it with hands for a snug fit.",
        "using a phone": "A person is holding a phone, fingers tapping or swiping the screen, often with focused attention.",
        "throwing something": "A person is swinging an arm to release an object with force, aiming it toward a target or away.",
        "putting something on the table": "A person is placing an item onto a surface with a gentle, deliberate hand motion.",
        "putting on clothing": "A person is sliding arms or legs into garments, adjusting fabric to fit the body comfortably.",
        "picking something": "A person is grasping an object with fingers or hands and lifting it from a surface or location.",
        "drinking": "A person is raising a container to the mouth, tilting it to sip liquid, then lowering it.",
        "smoking": "A person is holding a cigarette or similar item, bringing it to the lips, inhaling, and exhaling smoke.",
        "eating": "A person is using hands or utensils to bring food to the mouth, chewing and swallowing.",
        "brushing teeth": "A person is moving a toothbrush in circular or back-and-forth motions across teeth and gums.",
        "blowing dry hair": "A person is holding a dryer, directing warm air at wet hair while combing or tousling it.",
        "combing hair": "A person is running a brush through hair with smooth, repeated strokes to detangle or style.",
        "shaking hands": "A person is extending a hand to another person, grasping theirs, and moving up and down briefly.",
        "hugging": "A person is wrapping arms around another person, pressing bodies together in a warm embrace.",
        "handing something to someone": "A person is extending an arm to pass an object to another person's hand.",
        "kicking someone": "A person is swinging a leg forward with force to strike another person.",
        "hitting someone with something": "A person is using an object in hand to strike another person with controlled force.",
        "choking someone's neck": "A person is gripping a person's neck with hands, applying pressure to restrict breathing.",
        "pushing someone": "A person is using hands or body to apply force, moving another person away or backward.",
        "body weight squats": "A person is bending knees and lowering hips, then standing back up, using only body weight.",
        "Tai Chi": "A person is performing slow, flowing movements with arms and legs in a meditative, balanced stance.",
        "boxing": "A person is punching with fists in quick, forceful motions, often with a rhythmic bounce.",
        "weightlifting": "A person is lifting heavy objects like dumbbells or barbells with controlled muscle effort.",
        "hula hooping": "A person is rotating hips to keep a hoop spinning around the waist in a continuous motion.",
        "jumping rope": "A person is swinging a rope over the head and under the feet, jumping each time it passes.",
        "jumping jack": "A person is spreading arms and legs outward while jumping, then returning to a closed stance.",
        "high leg lifting": "A person is raising one leg high in front, holding briefly, often for stretching or exercise.",
        "waving": "A person is moving an arm or hand side to side, typically to signal or greet.",
        "clapping hands": "A person is striking palms together to produce a sharp sound, often in rhythm or applause.",
        "falling on the floor": "A person is losing balance and dropping to the ground, either intentionally or accidentally.",
        "jumping": "A person is pushing off with both legs to lift the body into the air, landing after a brief flight.",
        "running": "A person is moving quickly with alternating leg strides, arms pumping for momentum.",
        "sitting down": "A person is lowering the body onto a surface, bending knees and resting hips.",
        "standing up": "A person is rising from a seated or crouched position, straightening legs to full height.",
        "turning": "A person is rotating the body or head to face a different direction, often with a pivot of the feet.",
        "walking": "A person is stepping forward steadily with alternating legs, arms swinging naturally.",
        "stretching": "A person is extending arms, legs, or torso to lengthen muscles, often with a deep breath.",
        "patting on the shoulder": "A person is tapping someone's shoulder lightly with an open hand, often as a gesture.",
        "playing Er-Hu": "A person is drawing a bow across the strings of an Erhu with one hand while fingering notes with the other.",
        "playing Ukulele": "A person is strumming or plucking the strings of a ukulele with fingers or a pick.",
        "playing drum": "A person is striking a drum surface with hands or sticks in rhythmic patterns.",
        "foot stamping": "A person is lifting and slamming a foot down forcefully to make a loud sound or emphasize motion.",
        "shaking head": "A person is moving the head side to side or back and forth, often to signal disagreement or dizziness.",
        "nodding": "A person is tilting the head up and down, typically to indicate agreement or acknowledgment.",
        "drawing a circle": "A person is moving a hand or tool in a circular pattern to create a round shape.",
        "drawing a cross": "A person is making two intersecting lines, one vertical and one horizontal, with a hand or tool.",
        "pushing": "A person is applying force with hands or body to move an object or person forward or away.",
        "pulling": "A person is grasping and drawing an object or person toward oneself with effort.",
        "swiping left": "A person is sliding a finger or hand horizontally to the left across a surface or screen.",
        "swiping right": "A person is sliding a finger or hand horizontally to the right across a surface or screen.",
        "swiping up": "A person is sliding a finger or hand vertically upward across a surface or screen.",
        "swiping down": "A person is sliding a finger or hand vertically downward across a surface or screen."
    }

    def __init__(
            self,
            split_file: str,
            split: str = 'train',
            # Point cloud parameters
            max_pc_frames: Optional[int] = None,
            pc_sample_rate: int = 1,
            normalize: bool = True,
            verbose: bool = True,
            # Instruction data paths
            instruction_file: Optional[str] = None,
            use_vlm_description: bool = False  # True = use vlm_description, False = use instruction
    ):
        self.split = split
        self.max_pc_frames = max_pc_frames
        self.pc_sample_rate = pc_sample_rate
        self.normalize = normalize
        self.verbose = verbose
        self.use_vlm_description = use_vlm_description

        # Load data split
        with open(split_file, 'r', encoding='utf-8') as f:
            self.split_data = json.load(f)

        self.files = self.split_data[split]

        # Load instruction data
        self.instruction_data = {}
        if instruction_file and Path(instruction_file).exists():
            with open(instruction_file, 'r', encoding='utf-8') as f:
                instruction_list = json.load(f)

            # Build index: mmwave_pointcloud_path -> instruction
            for item in instruction_list:
                pc_path = item.get('mmwave_pointcloud_path', '')
                if pc_path:
                    # Select which field to use
                    if use_vlm_description:
                        thinking = item.get('vlm_description', '')
                    else:
                        thinking = item.get('instruction', '')

                    self.instruction_data[pc_path] = {
                        'thinking': thinking,
                        'sample_name': item.get('sample_name', ''),
                    }

            if self.verbose:
                print(f"  ✓ Loaded {len(self.instruction_data)} instruction samples")
                if use_vlm_description:
                    print(f"  ✓ Using vlm_description as chain-of-thought")
                else:
                    print(f"  ✓ Using instruction as chain-of-thought")

        # Compile action categories
        self.action_ids = sorted(set(f['action_id'] for f in self.files))
        self.num_classes = len(self.action_ids)
        self.action_to_idx = {action_id: idx for idx, action_id in enumerate(self.action_ids)}

        if self.verbose:
            print(f"\n{'=' * 60}")
            print(f"mmWave Point Cloud Dataset Initialization Complete")
            print(f"  Split: {split}")
            print(f"  Total samples: {len(self.files)}")
            print(f"  Action categories: {self.num_classes}")

            # Count samples with instructions
            if self.instruction_data:
                matched = sum(1 for f in self.files
                              if f.get('mmwave_pointcloud_path') in self.instruction_data)
                print(f"  Samples with instructions: {matched}/{len(self.files)} ({100 * matched / len(self.files):.1f}%)")

            print(f"{'=' * 60}\n")

    def _load_pointcloud(self, pc_path: str) -> torch.Tensor:
        """
        Load and process point cloud data.
        Input: [frames, num_points, features] or [num_points, features]
        Output: [frames, num_points, features]
        """
        data = np.load(pc_path)

        # Handle missing time dimension
        if len(data.shape) == 2:
            data = np.expand_dims(data, axis=0)

        if len(data.shape) != 3:
            raise ValueError(f"Point cloud must be 3-dimensional, got {data.shape}")

        # Normalization
        if self.normalize and data.shape[2] >= 3:
            for t in range(data.shape[0]):
                xyz = data[t, :, :3]
                centroid = xyz.mean(axis=0)
                xyz = xyz - centroid
                max_dist = np.sqrt((xyz ** 2).sum(axis=1).max())
                if max_dist > 0:
                    data[t, :, :3] = xyz / max_dist

        # Temporal sampling
        if self.pc_sample_rate > 1:
            data = data[::self.pc_sample_rate]

        if self.max_pc_frames and data.shape[0] > self.max_pc_frames:
            indices = np.linspace(0, data.shape[0] - 1, self.max_pc_frames, dtype=int)
            data = data[indices]

        return torch.from_numpy(data.astype(np.float32))

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict:
        """
        Fetch a single sample.

        Returns:
            dict: {
                'mmwave_pointcloud': tensor [T, N, F]
                'label': int
                'action_text': str
                'action_desc': str
                'info': dict (other metadata)
            }
        """
        file_info = self.files[idx]

        # Load point cloud
        pc_path = file_info.get('mmwave_pointcloud_path', '')
        try:
            pointcloud = self._load_pointcloud(pc_path)
        except Exception as e:
            if self.verbose:
                print(f"Warning: Failed to load point cloud {pc_path}: {e}")
            # Fallback tensor structure
            pointcloud = torch.zeros(1, 1, 5, dtype=torch.float32)

        # Labels
        action_id = file_info['action_id']
        label = self.action_to_idx[action_id]
        action_text = file_info.get('action_text', action_id)

        return {
            'mmwave_pointcloud': pointcloud,
            'label': label,
            'action_text': action_text,
            'action_desc': self.ACTION_DESCRIPTIONS.get(action_text, action_text),
            'info': {
                'action_id': action_id,
                'pc_path': pc_path,
                'scene': file_info.get('scene', 'unknown'),
                'user': file_info.get('user_id', 'unknown'),
                'repeat_id': file_info.get('repeat_id', 'unknown')
            }
        }

    @staticmethod
    def collate_fn_pointcloud(batch: List[Dict]) -> Dict:
        """
        Collate function for point cloud data.
        Handles varying lengths of point cloud sequences across a batch.
        """
        mmwave_list = []
        labels = []
        action_texts = []
        action_descs = []

        for sample in batch:
            mmwave_list.append(sample['mmwave_pointcloud'])
            labels.append(sample['label'])
            action_texts.append(sample['action_text'])
            action_descs.append(sample['action_desc'])

        # Pad point clouds to the maximum length in the batch
        lengths = [pc.shape[0] for pc in mmwave_list]
        max_length = max(lengths)
        first_shape = mmwave_list[0].shape[1:]  # [N, F]
        batch_size = len(mmwave_list)

        padded_data = torch.zeros(batch_size, max_length, *first_shape)
        for i, pc in enumerate(mmwave_list):
            padded_data[i, :lengths[i]] = pc

        return {
            'mmwave_pointcloud': padded_data,  # [B, T, N, F]
            'pc_lengths': torch.tensor(lengths, dtype=torch.long),  # [B]
            'labels': torch.tensor(labels, dtype=torch.long),  # [B]
            'action_texts': action_texts,
            'action_descs': action_descs,
        }