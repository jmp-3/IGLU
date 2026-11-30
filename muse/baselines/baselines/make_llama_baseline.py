import os 

from .utils import load_model_and_tokenizer, load_model

import torch
from torch.cuda import device_count
import transformers
from transformers import AutoModelForCausalLM

import argparse

def make_llama_baseline(
    model_dir: str,
    out_dir: str,
    tokenizer_dir: str | None = None,
):
    """
    Save a pre-trained, unaltered LLaMA model to the specified directory.
    """
    # Load the model and tokenizer
    model, tokenizer = load_model_and_tokenizer(
        model_dir,
        tokenizer_dir=tokenizer_dir
    )

    # Save the model and tokenizer to the output directory
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Unaltered LLaMA model saved to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Save a pre-trained, unaltered LLaMA model to the specified directory.")
    parser.add_argument("--model_dir", type=str, required=True, help="Path to the directory containing the LLaMA model.")
    parser.add_argument("--out_dir", type=str, required=True, help="Path to the directory where the model will be saved.")
    parser.add_argument("--tokenizer_dir", type=str, default=None, help="Path to the tokenizer directory (optional).")

    args = parser.parse_args()

    make_llama_baseline(
        model_dir=args.model_dir,
        out_dir=args.out_dir,
        tokenizer_dir=args.tokenizer_dir
    )
    
if __name__ == "__main__":
    main()