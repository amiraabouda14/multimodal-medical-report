# Getting Started with Multimodal Medical Report Generation

Welcome! This guide will help you get up and running with the medical report generation system.

## ⚡ 5-Minute Quick Start

### Step 1: Install Python Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Download Pre-trained Models (Optional)

```bash
python scripts/download_models.py
```

### Step 3: Run a Quick Test

```bash
python scripts/examples.py
```

This will display usage examples for:

- Single image report generation
- Batch processing
- Model training
- Evaluation

---

## 🎯 Choose Your Path

### Path A: I just want to generate reports (Inference)

1. Skip training data preparation
2. Download pre-trained model checkpoints
3. Use `MedicalReportGenerator` for inference
4. Check `scripts/examples.py` for code samples

### Path B: I want to train on my own data (Training)

1. Prepare your X-ray images and clinical reports
2. Configure `configs/training_config.yaml`
3. Run `python scripts/train.py`
4. Monitor training with TensorBoard

### Path C: I want to understand the architecture (Learning)

1. Read `README.md` architecture section
2. Check `notebooks/02_model_overview.ipynb`
3. Review `src/models.py` implementation
4. Study the BLIP-2 and LoRA papers

---

## 📦 System Requirements

### Minimum Requirements

- Python 3.8+
- 8GB GPU VRAM (for inference)
- 50GB disk space (models + data)

### Recommended Requirements

- Python 3.10+
- 16GB GPU VRAM (for training)
- NVIDIA CUDA 11.8+
- 200GB disk space (datasets + models)

### Supported GPUs

- ✅ NVIDIA RTX 30/40 series
- ✅ NVIDIA A100
- ✅ NVIDIA V100
- ✅ NVIDIA H100

---

## 📊 Data Preparation

### Option 1: Use Public Datasets

#### MIMIC-CXR (Recommended)

```bash
# Access: https://physionet.org/content/mimic-cxr2/2.0.0/

# After downloading, organize as:
data/processed/
├── train/
│   ├── images/
│   │   ├── image_001.jpg
│   │   ├── image_002.jpg
│   │   └── ...
│   └── reports.txt (format: image_001.jpg\t<report_text>)
├── val/
│   ├── images/
│   └── reports.txt
└── test/
    ├── images/
    └── reports.txt
```

#### IU X-Ray

```bash
# Access: https://github.com/ma-tech/SLAKE

# File format requirements:
# - Images: JPG/PNG format (variable resolution)
# - Reports: Plain text, one per image
# - Encoding: UTF-8
```

### Option 2: Use Your Own Data

#### Data Format Requirements

**Image Requirements:**

- Format: JPG, PNG, or BMP
- Resolution: 256×256 to 1024×1024 (will be resized to 384×384)
- Color: Grayscale or RGB (will be converted)
- Quality: Reasonable contrast and clarity

**Report Format:**

```
image_001.jpg\tFindings: Clear lungs. No consolidation. Impression: Normal chest x-ray.
image_002.jpg\tFindings: Bilateral infiltrates. Impression: Pneumonia.
...
```

**Report Guidelines:**

- Maximum length: 256 tokens (~200 words)
- Structure: FINDINGS + IMPRESSION recommended
- Language: English
- Clinical terminology: Appropriate and accurate

---

## 🔧 Configuration Guide

### Key Configuration Parameters

```yaml
# model: Choose architecture
model:
  architecture: "blip2" # Fast, memory-efficient
  # architecture: "llava_med"   # Better quality, needs more memory

# lora: Fine-tuning parameters
lora:
  rank: 8 # Fewer parameters, faster
  # rank: 16                    # More expressive, slower
  lora_alpha: 16 # Should be 2x rank usually
  lora_dropout: 0.05 # Prevents overfitting

# training: Hyperparameters
training:
  num_epochs: 10 # More epochs = better results but slower
  batch_size: 32 # Reduce if OOM, increase for stability
  learning_rate: 1e-4 # Default: 1e-4, try 5e-5 if unstable
  warmup_steps: 1000 # Linear warmup period
  mixed_precision: "fp16" # Faster training with ~same quality
```

### Common Configurations

**For Quick Testing (on consumer GPU):**

```yaml
model:
  architecture: "blip2"
lora:
  rank: 8
training:
  batch_size: 8
  num_epochs: 2
```

**For Production Training (on server):**

```yaml
model:
  architecture: "llava_med"
lora:
  rank: 16
training:
  batch_size: 32
  num_epochs: 15
  mixed_precision: "fp16"
```

---

## 🚀 Training Your Model

### Step 1: Prepare Data

```bash
# Organize your data following the format above
# Ensure data/processed/train, val, test are populated
```

### Step 2: Update Configuration

```bash
# Edit configs/training_config.yaml
# Review all parameters before training
```

### Step 3: Start Training

```bash
python scripts/train.py \
    --config configs/training_config.yaml \
    --output_dir ./models/checkpoints \
    --device cuda:0
```

### Step 4: Monitor Training (Optional)

```bash
# In another terminal, start TensorBoard
tensorboard --logdir ./logs/tensorboard
# Open browser: http://localhost:6006
```

### Step 5: Evaluate Results

```bash
python scripts/evaluate.py \
    --predictions ./outputs/reports/predictions.txt \
    --references ./data/processed/test/reports.txt \
    --output_file ./outputs/metrics/results.json
```

---

## 🎯 Inference: Generate Reports

### Quick Example

```python
import torch
from PIL import Image
from src.models import BLIP2WithLoRA
from src.inference import MedicalReportGenerator
from transformers import Blip2Processor, AutoTokenizer

# 1. Load model components
processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
tokenizer = AutoTokenizer.from_pretrained("facebook/opt-2.7b")

# 2. Initialize model with LoRA
model = BLIP2WithLoRA(pretrained_model="blip2-opt-2.7b")

# 3. Load checkpoint (if you have a trained model)
# checkpoint = torch.load("./models/final/best_model.pt", map_location="cpu")
# model.model.load_state_dict(checkpoint)

# 4. Initialize generator
generator = MedicalReportGenerator(
    model=model.model,
    processor=processor,
    tokenizer=tokenizer,
    device="cuda:0"
)

# 5. Generate report
xray_image = Image.open("chest_xray.jpg")
report = generator.generate(
    image=xray_image,
    max_length=256,
    num_beams=4,
    temperature=0.7
)

print("Generated Report:")
print(report)
```

### Batch Processing

```python
from pathlib import Path

# Get all images
image_dir = Path("./test_images")
image_files = list(image_dir.glob("*.jpg"))

# Generate reports
reports = generator.generate_batch(
    images=[Image.open(f) for f in image_files],
    batch_size=8,
    num_beams=4
)

# Save results
with open("reports.txt", "w") as f:
    for image_file, report in zip(image_files, reports):
        f.write(f"{image_file.name}\t{report}\n")
```

---

## 📈 Performance Tuning

### Improve Report Quality

1. **Use Beam Search** (default)

   ```python
   report = generator.generate(image, num_beams=4)  # Better quality
   report = generator.generate(image, num_beams=2)  # Faster
   ```

2. **Train Longer**

   - Increase `num_epochs` from 10 → 20
   - Monitor validation loss for overfitting

3. **Increase LoRA Rank**

   - Change `rank: 8` → `rank: 16` for more expressiveness
   - Trade-off: More parameters, slower training

4. **Fine-tune Vision Encoder**
   - After warmup, unfreeze vision encoder
   - Requires more GPU memory but better results

### Improve Training Speed

1. **Use Mixed Precision** (recommended)

   ```yaml
   mixed_precision: "fp16" # 2x speedup, minimal quality loss
   ```

2. **Increase Batch Size**

   ```yaml
   batch_size: 64 # More stable gradients (if GPU allows)
   ```

3. **Reduce Model Size**
   ```yaml
   architecture: "blip2" # Smaller than llava_med
   ```

---

## 🐛 Troubleshooting

### Problem: "CUDA out of memory"

**Solutions** (in order):

1. Reduce batch size: `batch_size: 8` (or lower)
2. Enable gradient checkpointing: `gradient_checkpointing: true`
3. Reduce LoRA rank: `rank: 4`
4. Switch to BLIP-2: `architecture: "blip2"`

### Problem: "Poor report quality"

**Solutions**:

1. Train longer: increase `num_epochs`
2. Check data format is correct
3. Verify report quality in training data
4. Try increasing `num_beams` in inference

### Problem: "Slow inference"

**Solutions**:

1. Reduce `num_beams`: `num_beams: 2` (faster, lower quality)
2. Reduce `max_length`: `max_length: 128`
3. Export to ONNX for CPU inference (slower but no GPU needed)

### Problem: "Model not improving"

**Solutions**:

1. Check learning rate isn't too high
2. Verify data loading is working correctly
3. Visualize some training samples
4. Try learning rate: `1e-5` or `5e-5`

---

## 📚 Resources

### Documentation

- [README.md](README.md) - Comprehensive project documentation
- [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) - Project overview and technical details

### Notebooks

- `notebooks/01_data_exploration.ipynb` - Explore datasets
- `notebooks/02_model_overview.ipynb` - Understand architecture
- `notebooks/03_training.ipynb` - Step-by-step training
- `notebooks/04_inference_demo.ipynb` - Inference examples
- `notebooks/05_evaluation.ipynb` - Evaluation tutorial

### External Resources

- [BLIP-2 Paper](https://arxiv.org/abs/2301.12597)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [Transformers Documentation](https://huggingface.co/docs/transformers/)
- [PEFT Documentation](https://huggingface.co/docs/peft/)

---

## ✅ Next Steps

1. ✅ Install dependencies: `pip install -r requirements.txt`
2. ✅ Run examples: `python scripts/examples.py`
3. ✅ Prepare your data (MIMIC-CXR or custom)
4. ✅ Configure training parameters
5. ✅ Start training: `python scripts/train.py`
6. ✅ Generate reports on test data
7. ✅ Evaluate results: `python scripts/evaluate.py`

---

## 💬 Getting Help

1. **Check existing issues** on GitHub
2. **Read the error message** carefully
3. **Consult troubleshooting** section above
4. **Create new issue** with:
   - Error message (full traceback)
   - Your configuration (training_config.yaml)
   - System info (GPU, CUDA version, Python version)
   - Steps to reproduce

---

**Happy Training! 🚀**

For more details, see [README.md](README.md) and [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)
