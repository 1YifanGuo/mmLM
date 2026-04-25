import torch
import torch.nn as nn
import logging
from typing import Optional, List, Tuple
from peft import LoraConfig, get_peft_model

logger = logging.getLogger(__name__)

class Stage2_InstructionModel(nn.Module):
    """Stage 2: Sequence masquerading as vision + Instruction tuning"""

    def __init__(
            self,
            mmwave_encoder: nn.Module,
            mmwave_projector: nn.Module,
            model,
            tokenizer,
            modality_mode: str = 'vision',
            freeze_mmwave: bool = True,
            use_lora: bool = True,  # ✅ Only keep this parameter
            lora_r: int = 8,
            lora_alpha: int = 16
    ):
        super().__init__()

        self.mmwave_encoder = mmwave_encoder
        self.mmwave_projector = mmwave_projector
        self.model = model
        self.tokenizer = tokenizer
        self.modality_mode = modality_mode

        # Encoder processing
        if freeze_mmwave:
            for param in self.mmwave_encoder.parameters():
                param.requires_grad = False
            self.mmwave_encoder.eval()
            logger.info("✓ mmWave Encoder frozen (Using Stage 1 weights)")
        else:
            for param in self.mmwave_encoder.parameters():
                param.requires_grad = True
            logger.info("✓ mmWave Encoder trainable (Joint training)")

        # Projector processing
        for param in self.mmwave_projector.parameters():
            param.requires_grad = True
        logger.info("✓ mmWave Projector trainable (Learn from scratch or finetune 2048→4096 mapping)")

        # 🔥 Simplified VLM/LLM processing logic
        if use_lora:
            # Plan A: LoRA Fine-tuning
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

            # Freeze Vision Encoder in VLM mode
            if modality_mode == 'vision':
                for name, param in self.model.named_parameters():
                    if 'visual' in name:
                        param.requires_grad = False
                logger.info("  ⚠ Vision Encoder frozen (VLM mode)")
        else:
            # Plan B: Freeze VLM/LLM (No training)
            for param in self.model.parameters():
                param.requires_grad = False
            logger.info(f"✓ {'VLM' if modality_mode == 'vision' else 'LLM'} frozen (No training)")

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

        # 🔥 Modification: Adjust order to [seq..., cls]
        mmwave_seq = torch.cat([
            mmwave_full[:, 1:, :],  # [B, 100, 2048] - seq
            mmwave_full[:, 0:1, :]  # [B, 1, 2048] - cls
        ], dim=1)  # [B, 101, 2048]

        # 2. Project to 4096 dims
        B = mmwave_seq.size(0)
        mmwave_projected = self.mmwave_projector(
            mmwave_seq.reshape(-1, 2048)
        ).reshape(B, 101, -1).to(torch.bfloat16)

        # 3. Construct input based on modality mode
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
            assistant_start_positions: Optional[List[int]] = None  # 🔥 New
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Text modality injection: [mmwave_seq: 101] + [text]
        """
        B = mmwave_seq.size(0)
        device = mmwave_seq.device

        embed_layer = self.model.get_input_embeddings()
        text_embeds = embed_layer(input_ids)  # [B, L, 4096]

        # Concatenate: [mmwave: 101] + [text: L]
        inputs_embeds = torch.cat([mmwave_seq, text_embeds], dim=1)

        # Attention mask: 101 + L
        mmwave_mask = torch.ones(B, 101, device=device, dtype=attention_mask.dtype)
        full_attention_mask = torch.cat([mmwave_mask, attention_mask], dim=1)

        # 🔥 Labels masking: Clear logic
        full_labels = None
        if labels is not None:
            # 1. Create full labels: [mmwave part] + [text part]
            full_labels = torch.cat([
                torch.full((B, 101), -100, device=device, dtype=labels.dtype),  # mmwave: Fully masked
                labels.clone()  # text part
            ], dim=1)

            # 2. Mask the prompt part (only retain assistant's answer)
            if assistant_start_positions is not None:
                for i in range(B):
                    if assistant_start_positions[i] > 0:
                        # mask range: [101, 101+assistant_start_pos)
                        # i.e., the first assistant_start_pos tokens of the text part
                        mask_end = 101 + assistant_start_positions[i]
                        full_labels[i, 101:mask_end] = -100

        return inputs_embeds, full_attention_mask, full_labels

    def _prepare_vision_inputs(
            self,
            mmwave_seq: torch.Tensor,  # [B, 101, 4096]
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
            assistant_start_positions: Optional[List[int]] = None  # 🔥 New
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Vision modality injection: [<vision_start>] + [mmwave_seq: 101] + [<vision_end>] + [text]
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

        # Concatenate: [<vision_start>: 1] + [mmwave: 101] + [<vision_end>: 1] + [text: L]
        inputs_embeds = torch.cat([
            vision_start_embeds,  # [B, 1, 4096]
            mmwave_seq,  # [B, 101, 4096]
            vision_end_embeds,  # [B, 1, 4096]
            text_embeds  # [B, L, 4096]
        ], dim=1)

        # Attention mask: 103 + L
        mmwave_mask = torch.ones(B, 103, device=device, dtype=attention_mask.dtype)
        full_attention_mask = torch.cat([mmwave_mask, attention_mask], dim=1)

        # 🔥 Labels masking: Clear logic
        full_labels = None
        if labels is not None:
            # 1. Create full labels: [vision tokens + mmwave] + [text part]
            full_labels = torch.cat([
                torch.full((B, 103), -100, device=device, dtype=labels.dtype),  # vision+mmwave: fully masked
                labels.clone()  # text part
            ], dim=1)

            # 2. Mask the prompt part (only retain assistant's answer)
            if assistant_start_positions is not None:
                for i in range(B):
                    if assistant_start_positions[i] > 0:
                        # mask range: [103, 103+assistant_start_pos)
                        mask_end = 103 + assistant_start_positions[i]
                        full_labels[i, 103:mask_end] = -100

        return inputs_embeds, full_attention_mask, full_labels

    @torch.no_grad()
    def generate(
            self,
            mmwave_pointcloud: torch.Tensor,
            max_new_tokens: int = 128,
            temperature: float = 0.0,
            use_analysis: bool = True,
            prompt_style: str = 'structured'  # 🔥 Added parameter
    ) -> List[str]:
        """Generate"""
        B = mmwave_pointcloud.size(0)
        device = mmwave_pointcloud.device

        # 1. Extract features
        mmwave_full = self.mmwave_encoder.extract_features(
            mmwave_pointcloud, return_sequence=True
        )

        # 🔥 Modification: Adjust order to [seq..., cls]
        mmwave_seq = torch.cat([
            mmwave_full[:, 1:, :],  # [B, 100, 2048] - seq
            mmwave_full[:, 0:1, :]  # [B, 1, 2048] - cls
        ], dim=1)  # [B, 101, 2048]

        # 2. Project
        mmwave_projected = self.mmwave_projector(
            mmwave_seq.reshape(-1, 2048)
        )
        mmwave_projected = mmwave_projected.reshape(B, 101, -1)
        mmwave_projected = mmwave_projected.to(torch.bfloat16)

        # 3. 🔥 Construct prompts based on use_analysis
        system_prompt = (
            "You are an AI assistant for human action recognition. "
            "Focus solely on body movement patterns. "
            "Ignore environmental factors, user identity, and other contextual variations."
        )

        if prompt_style == 'structured':
            # Code 2 style: Structured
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
            # Code 1 style: Natural Language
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

        # 5. Construct inputs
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