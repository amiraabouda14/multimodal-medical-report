"""Models module for medical report generation"""

import torch
import torch.nn as nn
from transformers import (
    Blip2Processor,
    Blip2ForConditionalGeneration,
    LlavaForConditionalGeneration,
)
from peft import LoraConfig, get_peft_model

__all__ = ["BLIP2WithLoRA", "LLaVAMedWithLoRA"]


class BLIP2WithLoRA(nn.Module):
    """BLIP-2 model with LoRA adaptation for medical report generation"""
    
    def __init__(
        self,
        pretrained_model="blip2-opt-2.7b",
        lora_rank=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=None,
    ):
        super().__init__()
        
        if target_modules is None:
            target_modules = ["q_proj", "v_proj", "out_proj"]
        
        # Load pretrained BLIP-2 model
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            f"Salesforce/{pretrained_model}",
            torch_dtype=torch.float16,
        )
        
        self.processor = Blip2Processor.from_pretrained(
            f"Salesforce/{pretrained_model}"
        )
        
        # Apply LoRA
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        
        self.model = get_peft_model(self.model, lora_config)
        self.config = lora_config
    
    def forward(self, pixel_values, input_ids=None, attention_mask=None, **kwargs):
        """Forward pass"""
        return self.model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs
        )
    
    def generate(self, pixel_values, max_length=256, num_beams=4, **kwargs):
        """Generate medical report"""
        return self.model.generate(
            pixel_values=pixel_values,
            max_length=max_length,
            num_beams=num_beams,
            **kwargs
        )
    
    def get_trainable_params(self):
        """Get number of trainable parameters"""
        total = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return total


class LLaVAMedWithLoRA(nn.Module):
    """LLaVA-Med model with LoRA adaptation for medical report generation"""
    
    def __init__(
        self,
        pretrained_model="llava-med-7b",
        lora_rank=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=None,
    ):
        super().__init__()
        
        if target_modules is None:
            target_modules = ["q_proj", "v_proj"]
        
        # Load pretrained LLaVA-Med model
        try:
            self.model = LlavaForConditionalGeneration.from_pretrained(
                f"Microsoft/{pretrained_model}",
                torch_dtype=torch.float16,
            )
        except:
            # Fallback to HuggingFace hub
            self.model = LlavaForConditionalGeneration.from_pretrained(
                pretrained_model,
                torch_dtype=torch.float16,
            )
        
        # Apply LoRA
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        
        self.model = get_peft_model(self.model, lora_config)
        self.config = lora_config
    
    def forward(self, pixel_values, input_ids=None, attention_mask=None, **kwargs):
        """Forward pass"""
        return self.model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs
        )
    
    def generate(self, pixel_values, max_length=256, num_beams=4, **kwargs):
        """Generate medical report"""
        return self.model.generate(
            pixel_values=pixel_values,
            max_length=max_length,
            num_beams=num_beams,
            **kwargs
        )
    
    def get_trainable_params(self):
        """Get number of trainable parameters"""
        total = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return total
