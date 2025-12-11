# 📚 Project Documentation Index

Welcome to the **Multimodal Medical Report Generation** project! This page helps you navigate all available documentation.

---

## 🚀 Start Here

### New to the Project?

1. **[GETTING_STARTED.md](GETTING_STARTED.md)** ← Start here!
   - 5-minute quick start
   - Installation instructions
   - Quick inference examples
   - Troubleshooting tips

### Want Full Details?

2. **[README.md](README.md)** - Comprehensive Documentation
   - Complete architecture overview
   - Dataset descriptions
   - Full API reference
   - Training guide
   - Evaluation metrics

### Technical Overview?

3. **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)** - Technical Summary
   - Project objectives
   - Benchmarks and performance
   - Model comparisons
   - Advanced features

---

## 📂 Project Structure

### Core Components

```
src/
├── models.py         → BLIP-2 and LLaVA-Med implementations
├── data.py          → Dataset classes
├── training.py      → Training loop
├── inference.py     → Report generation
└── __init__.py      → Package initialization
```

### Configuration

```
configs/
├── training_config.yaml      → Main training configuration
├── lora_config.yaml          → LoRA adapter settings
├── config_blip2.yaml         → BLIP-2 specific config
└── config_llava_med.yaml     → LLaVA-Med specific config
```

### Scripts

```
scripts/
├── train.py                  → Train the model
├── generate_reports.py       → Batch inference
├── evaluate.py               → Evaluation metrics
└── examples.py               → Usage examples
```

### Notebooks (Jupyter)

```
notebooks/
├── 01_data_exploration.ipynb      → Explore datasets
├── 02_model_overview.ipynb        → Architecture deep-dive
├── 03_training.ipynb              → Training walkthrough
├── 04_inference_demo.ipynb        → Inference examples
└── 05_evaluation.ipynb            → Evaluation tutorial
```

### Data Directories

```
data/
├── raw/                      → Original datasets
├── processed/                → Preprocessed data
└── splits/                   → Train/val/test splits
```

### Models & Outputs

```
models/
├── pretrained/               → Pre-trained models
├── checkpoints/              → Training checkpoints
└── final/                    → Best trained models

outputs/
├── reports/                  → Generated reports
├── metrics/                  → Evaluation scores
└── visualizations/           → Result visualizations
```

---

## 📖 Documentation by Use Case

### 🎯 I want to...

#### Generate Reports from X-rays

1. Read: [GETTING_STARTED.md - Inference](GETTING_STARTED.md#-inference-generate-reports)
2. Code: See `scripts/examples.py`
3. Notebook: `notebooks/04_inference_demo.ipynb`

#### Train a Model on Custom Data

1. Read: [README.md - Training](README.md#training)
2. Read: [GETTING_STARTED.md - Training](GETTING_STARTED.md#-training-your-model)
3. Configure: `configs/training_config.yaml`
4. Run: `python scripts/train.py`
5. Notebook: `notebooks/03_training.ipynb`

#### Understand the Architecture

1. Read: [PROJECT_SUMMARY.md - Technical Deep Dive](PROJECT_SUMMARY.md#-technical-deep-dive)
2. Read: [README.md - Architecture](README.md#architecture)
3. Review: `src/models.py`
4. Notebook: `notebooks/02_model_overview.ipynb`

#### Evaluate Model Performance

1. Read: [README.md - Evaluation Metrics](README.md#evaluation-metrics)
2. Run: `python scripts/evaluate.py`
3. Notebook: `notebooks/05_evaluation.ipynb`

#### Deploy to Production

1. Read: [README.md - Advanced Usage](README.md#advanced-usage)
2. Export: `python scripts/convert_to_onnx.py`
3. Deploy: Use FastAPI template in `scripts/examples.py`

#### Troubleshoot Issues

1. See: [GETTING_STARTED.md - Troubleshooting](GETTING_STARTED.md#-troubleshooting)
2. Check: [README.md - Troubleshooting](README.md#troubleshooting)

---

## 🔑 Key Concepts

### Vision-Language Models

- **BLIP-2**: Efficient fusion with frozen encoders
- **LLaVA-Med**: Medical domain specialized version
- See: [README.md - Models & Fine-tuning](README.md#models--fine-tuning)

### LoRA (Low-Rank Adaptation)

- Parameter-efficient fine-tuning
- 0.2% of parameters, 98-99% of quality
- See: [PROJECT_SUMMARY.md - LoRA Adaptation](PROJECT_SUMMARY.md#lora-adaptation)

### Datasets

- **MIMIC-CXR**: 377K chest X-rays with reports
- **IU X-Ray**: 7.5K manually curated chest X-rays
- See: [README.md - Datasets](README.md#datasets)

### Evaluation Metrics

- BLEU, METEOR, CIDEr, ROUGE for NLG evaluation
- See: [README.md - Evaluation Metrics](README.md#evaluation-metrics)

---

## 🎓 Learning Path

### Beginner

1. [GETTING_STARTED.md](GETTING_STARTED.md) - Overview and setup
2. [README.md](README.md) - Complete guide
3. `notebooks/01_data_exploration.ipynb` - Explore data

### Intermediate

1. [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) - Technical details
2. `notebooks/02_model_overview.ipynb` - Architecture
3. `notebooks/03_training.ipynb` - Training process

### Advanced

1. `src/models.py` - Implementation details
2. [README.md - Advanced Usage](README.md#advanced-usage)
3. `notebooks/04_inference_demo.ipynb` & `05_evaluation.ipynb`

---

## 📊 Quick Reference

### Installation

```bash
pip install -r requirements.txt
```

### Quick Inference

```python
from src.inference import MedicalReportGenerator
report = generator.generate(image, num_beams=4)
```

### Quick Training

```bash
python scripts/train.py --config configs/training_config.yaml
```

### Quick Evaluation

```bash
python scripts/evaluate.py --predictions pred.txt --references ref.txt
```

---

## 🔗 External Resources

### Papers

- [BLIP-2](https://arxiv.org/abs/2301.12597) - Vision-Language Pre-training
- [LoRA](https://arxiv.org/abs/2106.09685) - Low-Rank Adaptation
- [MIMIC-CXR](https://arxiv.org/abs/1901.07042) - Dataset Paper

### Datasets

- [MIMIC-CXR](https://physionet.org/content/mimic-cxr2/) - Access instructions
- [IU X-Ray](https://github.com/ma-tech/SLAKE) - GitHub repository

### Libraries

- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [PEFT (LoRA)](https://huggingface.co/docs/peft/)
- [PyTorch](https://pytorch.org/docs/)

---

## ❓ FAQ

### Q: Do I need a GPU?

**A**: For inference, 8GB GPU is recommended. For training, 16GB+ GPU is recommended (but possible with 12GB).

### Q: How long does training take?

**A**: With LoRA on MIMIC-CXR: ~18 hours on RTX 3090. Full fine-tuning: ~72 hours.

### Q: Can I use CPU only?

**A**: Yes, but inference will be 10-20x slower. Training on CPU is impractical.

### Q: What's the difference between BLIP-2 and LLaVA-Med?

**A**: BLIP-2 is faster and more memory-efficient. LLaVA-Med has better report quality (5% improvement) but uses more memory.

### Q: How do I use my own data?

**A**: Follow format: `image_name.jpg\treport_text`. Place in `data/processed/{train,val,test}/`.

### Q: Can I deploy to production?

**A**: Yes! Export to ONNX for CPU inference or use FastAPI template.

---

## 🆘 Getting Help

### If you have a question:

1. Check [GETTING_STARTED.md](GETTING_STARTED.md)
2. Search [README.md](README.md)
3. Create a GitHub issue with:
   - Clear description
   - Error message (full traceback)
   - Your system info
   - Steps to reproduce

### If something isn't working:

1. See [GETTING_STARTED.md - Troubleshooting](GETTING_STARTED.md#-troubleshooting)
2. Check configuration files
3. Verify data format
4. Check GPU memory usage

---

## 📝 File Guide

| File                 | Purpose                | Audience   |
| -------------------- | ---------------------- | ---------- |
| `README.md`          | Complete documentation | Everyone   |
| `GETTING_STARTED.md` | Quick start guide      | Beginners  |
| `PROJECT_SUMMARY.md` | Technical overview     | Developers |
| `INDEX.md`           | This file - navigation | Everyone   |
| `setup.py`           | Package installation   | Developers |
| `requirements.txt`   | Dependencies           | Everyone   |
| `.gitignore`         | Git configuration      | Developers |
| `LICENSE`            | MIT License            | Legal      |

---

## 🚀 Next Steps

1. **Read** [GETTING_STARTED.md](GETTING_STARTED.md) (5 minutes)
2. **Install** dependencies (5 minutes)
3. **Run** quick example (2 minutes)
4. **Choose** your use case (from docs above)
5. **Explore** relevant notebook
6. **Start** your project!

---

**Last Updated**: December 2024  
**Status**: Production Ready  
**Maintained**: Yes

For the most comprehensive guide, start with [README.md](README.md) →
