#!/bin/bash
set -e

echo "============================================"
echo "GNR638 Final Project - Environment Setup"
echo "============================================"

# ── 1. Create conda environment ──
echo "[1/5] Creating conda environment: gnr_project_env (Python 3.11)"
conda create -n gnr_project_env python=3.11 -y

# ── 2. Activate environment ──
echo "[2/5] Activating environment"
eval "$(conda shell.bash hook)"
conda activate gnr_project_env

# ── 3. Install PyTorch with CUDA 12.6 ──
echo "[3/5] Installing PyTorch (CUDA 12.6)"
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

# ── 4. Install project dependencies ──
echo "[4/5] Installing project dependencies"
pip install -r requirements.txt

# ── 5. Pre-download all model weights (NO internet during inference) ──
echo "[5/5] Downloading model weights (this may take a while)..."

python -c "
import easyocr
print('Downloading EasyOCR English model...')
reader = easyocr.Reader(['en'], gpu=False)
print('EasyOCR model cached.')
del reader
"

python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

model_name = 'Qwen/Qwen2.5-32B-Instruct'
print(f'Downloading tokenizer for {model_name}...')
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
print('Tokenizer cached.')

print(f'Downloading model weights for {model_name}...')
print('(This is ~64GB, please be patient)')
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map='auto',
    torch_dtype=torch.float16,
    trust_remote_code=True,
)
print('Model downloaded and cached successfully!')
del model, tokenizer
"

echo ""
echo "============================================"
echo "Setup complete!"
echo "============================================"
echo ""
echo "To run inference:"
echo "  conda activate gnr_project_env"
echo "  python inference.py --test_dir <path> --submission_file submission.csv"
