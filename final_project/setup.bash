#!/bin/bash
set -e

echo "============================================"
echo "GNR638 Final Project - Environment Setup"
echo "============================================"

# ── 1. Clone repository into current directory ──
echo "[1/6] Cloning project repository..."
git clone https://github.com/Samarpit-bhatia/gnr638_project.git _repo_tmp
cp -r _repo_tmp/final_project/. .
rm -rf _repo_tmp

# ── 2. Create conda environment ──
echo "[2/6] Creating conda environment: gnr_project_env (Python 3.11)"
conda create -n gnr_project_env python=3.11 -y

# ── 3. Activate environment ──
echo "[3/6] Activating environment"
eval "$(conda shell.bash hook)"
conda activate gnr_project_env

# ── 4. Install PyTorch with CUDA 12.6 ──
echo "[4/6] Installing PyTorch (CUDA 12.6)"
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

# ── 5. Install project dependencies ──
echo "[5/6] Installing project dependencies"
pip install -r requirements.txt

# ── 6. Pre-download all model weights (NO internet during inference) ──
echo "[6/6] Downloading model weights (this may take a while)..."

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
