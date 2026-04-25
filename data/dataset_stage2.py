import torch
from torch.utils.data import Dataset
from typing import Dict, List

def build_instruction_data(
        action_text: str,
        action_desc: str,
        use_description: bool = False,
        prompt_style: str = 'structured'  # 🔥 Added parameter
) -> str:
    """
    Build instruction conversation - Supports two prompt styles

    Args:
        action_text: Action category
        action_desc: Action description
        use_description: Whether to include description
        prompt_style: 'structured' (Code 2, better performance) or 'natural' (Code 1)
    """
    system_prompt = (
        "You are an AI assistant for human action recognition. "
        "Focus solely on body movement patterns. "
        "Ignore environmental factors, user identity, and other contextual variations."
    )

    if prompt_style == 'structured':
        # 🔥 Code 2 style: Structured prompt (Better performance)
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
        # 🔥 Code 1 style: Natural language prompt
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
    """Stage 2 Instruction Dataset - Supports ratio control"""

    def __init__(
            self,
            base_dataset: Dataset,
            tokenizer,
            max_length: int = 128,
            description_ratio: float = 1.0,
            prompt_style: str = 'structured'  # 🔥 Added parameter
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

        # 1. Tokenize full conversation
        tokenized = self.tokenizer(
            conversation,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
            add_special_tokens=True
        )

        # 🔥 Modification: No masking here, use input_ids directly as labels
        # Masking is handled uniformly in forward pass
        labels = tokenized['input_ids'].copy()

        # 🔥 New: Record start position of assistant
        assistant_marker = "<|im_start|>assistant\n"
        assistant_start_pos = -1

        if assistant_marker in conversation:
            # Calculate start position of assistant tokens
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
            'labels': labels,  # 🔥 Unmasked labels
            'assistant_start_pos': assistant_start_pos,  # 🔥 New: assistant start pos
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
    assistant_start_positions = []  # 🔥 New
    action_texts = []
    action_descs = []
    use_descriptions = []

    # Collect raw sample info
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
        assistant_start_positions.append(sample['assistant_start_pos'])  # 🔥 New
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
            labels = torch.cat([labels, torch.full((pad_len,), -100, dtype=torch.long)])  # mask padding position

        input_ids_padded.append(input_ids)
        attention_mask_padded.append(attention_mask)
        labels_padded.append(labels)

    return {
        'mmwave_pointcloud': torch.stack(mmwave_padded, dim=0),
        'input_ids': torch.stack(input_ids_padded, dim=0),
        'attention_mask': torch.stack(attention_mask_padded, dim=0),
        'labels': torch.stack(labels_padded, dim=0),
        'assistant_start_positions': assistant_start_positions,  # 🔥 New
        'action_texts': action_texts,
        'action_descs': action_descs,
        'use_descriptions': use_descriptions,
        'scenes': scenes,
        'users': users,
        'paths': paths,
        'action_ids': action_ids,
        'repeat_ids': repeat_ids
    }