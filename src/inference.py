"""Inference module for medical report generation"""

import torch
from PIL import Image
from transformers import Blip2Processor, LlavaProcessor

__all__ = ["MedicalReportGenerator"]


class MedicalReportGenerator:
    """Generate medical reports from X-ray images"""
    
    def __init__(
        self,
        model,
        processor,
        tokenizer,
        device="cuda:0",
        model_type="blip2",
    ):
        """
        Initialize report generator
        
        Args:
            model: Loaded model
            processor: Image processor
            tokenizer: Text tokenizer
            device: Device to run inference on
            model_type: Type of model ("blip2" or "llava_med")
        """
        self.model = model.to(device)
        self.processor = processor
        self.tokenizer = tokenizer
        self.device = device
        self.model_type = model_type
        self.model.eval()
    
    def generate(
        self,
        image,
        max_length=256,
        num_beams=4,
        temperature=0.7,
        top_p=0.9,
        **kwargs
    ):
        """
        Generate diagnostic report from X-ray image
        
        Args:
            image: PIL Image or image path
            max_length: Maximum report length
            num_beams: Beam search size
            temperature: Temperature for generation
            top_p: Nucleus sampling probability
            
        Returns:
            Generated report text
        """
        # Load image if path is provided
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        
        # Process image
        with torch.no_grad():
            inputs = self.processor(
                images=image,
                return_tensors="pt"
            )
            
            pixel_values = inputs['pixel_values'].to(self.device)
            
            # Generate report
            generated_ids = self.model.generate(
                pixel_values=pixel_values,
                max_length=max_length,
                num_beams=num_beams,
                temperature=temperature,
                top_p=top_p,
                early_stopping=True,
                **kwargs
            )
            
            # Decode to text
            report = self.tokenizer.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0]
        
        return report.strip()
    
    def generate_batch(
        self,
        images,
        batch_size=8,
        max_length=256,
        num_beams=4,
        **kwargs
    ):
        """
        Generate reports for multiple images
        
        Args:
            images: List of PIL Images or image paths
            batch_size: Batch size for inference
            max_length: Maximum report length
            num_beams: Beam search size
            
        Returns:
            List of generated reports
        """
        reports = []
        
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i+batch_size]
            batch_reports = []
            
            for image in batch_images:
                report = self.generate(
                    image,
                    max_length=max_length,
                    num_beams=num_beams,
                    **kwargs
                )
                batch_reports.append(report)
            
            reports.extend(batch_reports)
        
        return reports
