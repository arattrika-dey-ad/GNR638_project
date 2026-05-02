#!/usr/bin/env python3
"""
GNR638 Final Project - Deep Learning MCQ Solver
Pipeline: OCR (EasyOCR) → Text LLM (Qwen2.5-32B-Instruct) → Answer

Usage:
    python inference.py --test_dir /path/to/test/data --submission_file submission.csv
"""

import argparse
import gc
import os
import re
from collections import Counter

import easyocr
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
MODEL_NAME = "Qwen/Qwen2.5-32B-Instruct"
# Fallback if 32B is too large or not downloaded
FALLBACK_MODEL = "Qwen/Qwen2.5-14B-Instruct"

SYSTEM_PROMPT = """You are an expert in deep learning, machine learning, neural networks, PyTorch, and computer vision.

You will be given text extracted (via OCR) from an image of a multiple-choice question (MCQ) about deep learning.
The OCR may have minor errors, but the overall content should be understandable.

Your task:
1. Read the question and all options carefully.
2. Reason step-by-step about the correct answer.
3. Output your final answer as a SINGLE DIGIT on the last line.

CRITICAL RULES:
- Option A = 1, Option B = 2, Option C = 3, Option D = 4
- If you are NOT confident in your answer, output 5 to skip the question.
- The LAST line of your response must contain ONLY a single digit (1, 2, 3, 4, or 5).
- Do NOT output any other text on the last line."""

USER_PROMPT_TEMPLATE = """Here is the text extracted from a deep learning MCQ image:

---
{ocr_text}
---

Analyze each option carefully. Think step by step, then output your answer (1-5) on the final line."""


# ──────────────────────────────────────────────
# OCR Stage
# ──────────────────────────────────────────────
def init_ocr():
    """Initialize EasyOCR reader."""
    print("Initializing EasyOCR...")
    reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    print("EasyOCR ready.")
    return reader


def extract_text_from_image(reader, image_path: str) -> str:
    """
    Extract text from an image using EasyOCR.
    Reconstructs reading order by sorting bounding boxes top-to-bottom, left-to-right.
    """
    results = reader.readtext(image_path, detail=1, paragraph=False)

    if not results:
        return "[OCR returned no text]"

    # Sort by vertical position (top of bounding box), then horizontal
    # Each result: (bbox, text, confidence)
    # bbox is [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    entries = []
    for bbox, text, conf in results:
        # Use top-left corner for sorting
        y_center = (bbox[0][1] + bbox[2][1]) / 2
        x_left = bbox[0][0]
        entries.append((y_center, x_left, text, conf))

    # Group into lines: entries with similar y_center are on the same line
    entries.sort(key=lambda e: (e[0], e[1]))
    lines = []
    current_line = [entries[0]]
    line_threshold = 15  # pixels - entries within this vertical gap are same line

    for entry in entries[1:]:
        if abs(entry[0] - current_line[-1][0]) < line_threshold:
            current_line.append(entry)
        else:
            # Sort current line left-to-right and save
            current_line.sort(key=lambda e: e[1])
            line_text = " ".join(e[2] for e in current_line)
            lines.append(line_text)
            current_line = [entry]

    # Don't forget the last line
    current_line.sort(key=lambda e: e[1])
    line_text = " ".join(e[2] for e in current_line)
    lines.append(line_text)

    return "\n".join(lines)


def run_ocr_on_all_images(reader, test_df: pd.DataFrame, images_dir: str) -> dict:
    """Run OCR on all images and return a dict of image_name → extracted_text."""
    ocr_results = {}
    for idx, row in test_df.iterrows():
        image_name = row["image_name"]
        image_path = os.path.join(images_dir, f"{image_name}.png")

        if not os.path.exists(image_path):
            print(f"  [WARNING] Image not found: {image_path}")
            ocr_results[image_name] = "[Image not found]"
            continue

        print(f"  OCR [{idx+1}/{len(test_df)}]: {image_name}")
        text = extract_text_from_image(reader, image_path)
        ocr_results[image_name] = text
        print(f"    Extracted {len(text)} characters")

    return ocr_results


# ──────────────────────────────────────────────
# LLM Stage
# ──────────────────────────────────────────────
def load_llm(model_name: str = MODEL_NAME):
    """Load a text-only LLM. Uses 4-bit quantization on CUDA, falls back to float16/CPU on Mac."""
    print(f"Loading LLM: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    if torch.cuda.is_available():
        # ── CUDA path: 4-bit quantization via bitsandbytes ──
        print("CUDA detected → loading with 4-bit quantization")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
    else:
        # ── CPU/MPS path: no bitsandbytes, explicit device placement ──
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            print("MPS (Apple Silicon) detected → loading in float16 to MPS")
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                trust_remote_code=True,
            ).to("mps")
        else:
            print("CPU mode → loading in float32")
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                trust_remote_code=True,
            )

    model.eval()
    print("LLM loaded successfully!")
    return model, tokenizer


def predict_answer(model, tokenizer, ocr_text: str) -> int:
    """Use the LLM to answer an MCQ given the OCR-extracted text."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(ocr_text=ocr_text)},
    ]

    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=1024,
            temperature=1.0,  # Required when do_sample=False
            do_sample=False,  # Greedy decoding
        )

    # Decode only generated tokens
    generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    return parse_response(response)


def parse_response(response: str) -> int:
    """
    Extract the final answer (1-5) from the model's response.
    Falls back to 5 (skip) to avoid hallucination penalty.
    """
    lines = response.strip().split("\n")

    # Check last few lines (bottom-up) for a valid digit
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        # Look for standalone digit
        match = re.search(r"\b([1-5])\b", line)
        if match:
            return int(match.group(1))
        # Check if line is just a digit
        if line in ("1", "2", "3", "4", "5"):
            return int(line)

    # Scan entire response for any valid answer pattern
    # e.g., "The answer is 1", "Option A (1)", etc.
    patterns = [
        r"(?:answer|option)\s*(?:is|:)\s*([1-5])",
        r"(?:answer|option)\s*(?:is|:)\s*([A-Da-d])",
        r"\b([1-5])\s*$",
    ]
    for pattern in patterns:
        match = re.search(pattern, response, re.IGNORECASE)
        if match:
            val = match.group(1)
            if val.isdigit():
                return int(val)
            # Convert letter to number
            return ord(val.upper()) - ord("A") + 1

    # Default: skip to avoid hallucination penalty
    print("  [WARNING] Could not parse LLM response, defaulting to 5 (skip)")
    return 5


# ──────────────────────────────────────────────
# Memory Management
# ──────────────────────────────────────────────
def free_memory():
    """Force garbage collection and clear GPU cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Memory cleared.")


# ──────────────────────────────────────────────
# Main Pipeline
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="GNR638 MCQ Solver")
    parser.add_argument(
        "--test_dir", type=str, required=True,
        help="Path to test directory containing test.csv and images/",
    )
    parser.add_argument(
        "--submission_file", type=str, default="submission.csv",
        help="Path to output submission.csv",
    )
    parser.add_argument(
        "--model", type=str, default=MODEL_NAME,
        help=f"HuggingFace model name (default: {MODEL_NAME})",
    )
    args = parser.parse_args()

    # ── Validate paths ──
    test_csv_path = os.path.join(args.test_dir, "test.csv")
    images_dir = os.path.join(args.test_dir, "images")

    if not os.path.exists(test_csv_path):
        raise FileNotFoundError(f"test.csv not found at {test_csv_path}")
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(f"images/ directory not found at {images_dir}")

    # ── Load test data ──
    test_df = pd.read_csv(test_csv_path)
    print(f"Loaded {len(test_df)} test samples")

    # ══════════════════════════════════════════
    # PHASE 1: OCR — Extract text from all images
    # ══════════════════════════════════════════
    print("\n" + "=" * 50)
    print("PHASE 1: OCR — Extracting text from images")
    print("=" * 50)

    reader = init_ocr()
    ocr_results = run_ocr_on_all_images(reader, test_df, images_dir)

    # Print extracted texts for verification
    for name, text in ocr_results.items():
        print(f"\n--- {name} ---")
        print(text[:500])  # Print first 500 chars
        print("---")

    # Free OCR model memory
    del reader
    free_memory()

    # ══════════════════════════════════════════
    # PHASE 2: LLM — Reason and answer each question
    # ══════════════════════════════════════════
    print("\n" + "=" * 50)
    print("PHASE 2: LLM — Reasoning over questions")
    print("=" * 50)

    model, tokenizer = load_llm(args.model)

    results = []
    for idx, row in test_df.iterrows():
        image_name = row["image_name"]
        ocr_text = ocr_results.get(image_name, "[No OCR text available]")

        print(f"\nAnswering [{idx+1}/{len(test_df)}]: {image_name}")
        answer = predict_answer(model, tokenizer, ocr_text)
        print(f"  → Answer: {answer}")
        results.append({"image_name": image_name, "option": answer})

    # Free LLM memory
    del model, tokenizer
    free_memory()

    # ══════════════════════════════════════════
    # PHASE 3: Save submission
    # ══════════════════════════════════════════
    print("\n" + "=" * 50)
    print("PHASE 3: Saving submission")
    print("=" * 50)

    submission_df = pd.DataFrame(results)
    submission_df.to_csv(args.submission_file, index=False)
    print(f"\nSubmission saved to {args.submission_file}")
    print(submission_df.to_string(index=False))
    print(f"\nTotal questions: {len(results)}")
    print(f"Answered: {sum(1 for r in results if r['option'] != 5)}")
    print(f"Skipped:  {sum(1 for r in results if r['option'] == 5)}")


if __name__ == "__main__":
    main()
