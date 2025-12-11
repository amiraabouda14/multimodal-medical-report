"""
Inference script for medical report generation
Usage: python scripts/generate_reports.py --image_dir path/to/images --model_path path/to/model
"""

import argparse
import torch
from PIL import Image
import os
from tqdm import tqdm
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models import BLIP2WithLoRA, LLaVAMedWithLoRA
from src.inference import MedicalReportGenerator


def main():
    parser = argparse.ArgumentParser(description="Generate medical reports from X-ray images")
    parser.add_argument("--image_dir", type=str, required=True, help="Directory containing X-ray images")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model")
    parser.add_argument("--model_type", type=str, default="blip2", choices=["blip2", "llava_med"])
    parser.add_argument("--output_file", type=str, default="./outputs/reports/generated_reports.txt")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--num_beams", type=int, default=4)
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    print("Loading model...")
    
    # Load model (placeholder)
    if args.model_type == "blip2":
        model = BLIP2WithLoRA()
    else:
        model = LLaVAMedWithLoRA()
    
    # Load checkpoint
    if os.path.exists(args.model_path):
        checkpoint = torch.load(args.model_path, map_location=args.device)
        model.load_state_dict(checkpoint)
        print(f"Loaded checkpoint from {args.model_path}")
    else:
        print(f"Warning: Checkpoint not found at {args.model_path}")
    
    print(f"\nProcessing images from: {args.image_dir}")
    
    # Get list of images
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
    image_files = [
        f for f in os.listdir(args.image_dir)
        if os.path.splitext(f)[1].lower() in valid_extensions
    ]
    
    print(f"Found {len(image_files)} images")
    
    # Generate reports
    reports = []
    for image_file in tqdm(image_files, desc="Generating reports"):
        image_path = os.path.join(args.image_dir, image_file)
        try:
            image = Image.open(image_path).convert('RGB')
            # Report generation would go here
            report = f"Sample report for {image_file}"
            reports.append({
                'image': image_file,
                'report': report
            })
        except Exception as e:
            print(f"Error processing {image_file}: {e}")
    
    # Save reports
    with open(args.output_file, 'w') as f:
        for item in reports:
            f.write(f"{item['image']}\t{item['report']}\n")
    
    print(f"\nGenerated {len(reports)} reports")
    print(f"Saved to: {args.output_file}")


if __name__ == "__main__":
    main()
