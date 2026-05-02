# GNR638 Final Project — Deep Learning MCQ Solver

## Overview
Automated system that reads PNG images containing deep learning MCQs and predicts the correct answer.

**Approach:** OCR (EasyOCR) → Text LLM (Qwen2.5-32B-Instruct, 4-bit quantized)

## Setup
```bash
bash setup.bash
conda activate gnr_project_env
```

## Inference
```bash
python inference.py --test_dir <absolute_path_to_test_dir> --submission_file submission.csv
```

## Pipeline
1. **OCR Phase**: EasyOCR extracts text from each MCQ image
2. **LLM Phase**: Qwen2.5-32B-Instruct reasons over the extracted text and predicts the answer
3. **Output**: `submission.csv` with columns `image_name,option`

## Requirements
- Python 3.11
- CUDA 12.6 compatible GPU (tested on L40s, 48GB VRAM)
- Internet only required during `setup.bash`

## Dependencies
See `requirements.txt`
