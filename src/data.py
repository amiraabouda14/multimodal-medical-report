"""Data loading and preprocessing utilities"""

import os
from torch.utils.data import Dataset
from PIL import Image
import torch

__all__ = ["MedicalDataset"]


class MedicalDataset(Dataset):
    """Medical imaging dataset for report generation"""
    
    def __init__(
        self,
        images_dir,
        reports_file,
        processor,
        tokenizer,
        max_report_length=256,
        image_size=384,
    ):
        """
        Initialize the dataset
        
        Args:
            images_dir: Directory containing medical images
            reports_file: Text file with report paths and text
            processor: Image processor from vision-language model
            tokenizer: Text tokenizer
            max_report_length: Maximum report length
            image_size: Image size for preprocessing
        """
        self.images_dir = images_dir
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_report_length = max_report_length
        self.image_size = image_size
        
        # Load reports
        self.samples = []
        with open(reports_file, 'r') as f:
            for line in f:
                if line.strip():
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        self.samples.append({
                            'image_path': parts[0],
                            'text': parts[1]
                        })
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load and process image
        image_path = os.path.join(self.images_dir, sample['image_path'])
        image = Image.open(image_path).convert('RGB')
        
        # Process image using model processor
        pixel_values = self.processor(
            images=image,
            return_tensors="pt"
        )['pixel_values'].squeeze(0)
        
        # Tokenize text
        text = sample['text']
        tokens = self.tokenizer(
            text,
            max_length=self.max_report_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'pixel_values': pixel_values,
            'input_ids': tokens['input_ids'].squeeze(0),
            'attention_mask': tokens['attention_mask'].squeeze(0),
            'text': text,
        }
