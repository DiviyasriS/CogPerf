"""Setup script for CogPerf package."""
from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_path = Path(__file__).parent / "README.md"
long_description = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""

setup(
    name="cogperf",
    version="1.0.0",
    author="CogPerf Team",
    description="Multimodal AI framework for cognitive performance prediction",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(exclude=["tests", "tests.*"]),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24,<2.0",
        "scipy>=1.11",
        "pandas>=2.0",
        "scikit-learn>=1.3",
        "mne>=1.5",
        "torch>=2.1,<2.3",
        "torchdiffeq>=0.2.3",
        "fastapi>=0.109",
        "uvicorn>=0.27",
        "pydantic>=2.5",
        "loguru>=0.7",
        "hydra-core>=1.3",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4",
            "pytest-cov>=4.1",
            "black>=23.12",
            "ruff>=0.1",
            "mypy>=1.8",
        ],
        "xai": [
            "shap>=0.44",
            "lime>=0.2.0.1",
            "captum>=0.7.0",
            "dice-ml>=0.11",
        ],
        "serving": [
            "onnx>=1.15",
            "onnxruntime>=1.17",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
