from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="multimodal-medical-report-generation",
    version="0.1.0",
    author="Your Name",
    author_email="your-email@example.com",
    description="Vision-language system for automatic diagnostic report generation",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/multimodal-medical-report-generation",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "Intended Audience :: Science/Research",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "torchvision>=0.15.0",
        "pillow>=9.0.0",
        "numpy>=1.21.0",
        "peft>=0.4.0",
        "pyyaml>=6.0",
        "tqdm>=4.60.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "black>=22.0",
            "flake8>=4.0",
            "isort>=5.0",
        ],
        "eval": [
            "pycocoevalcap>=1.2",
            "rouge-score>=0.1.2",
        ],
        "inference": [
            "onnx>=1.10.0",
            "onnxruntime>=1.10.0",
        ],
        "server": [
            "fastapi>=0.95.0",
            "uvicorn>=0.21.0",
        ],
    },
)
