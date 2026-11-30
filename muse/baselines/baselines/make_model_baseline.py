import os
from transformers import AutoModelForCausalLM, AutoTokenizer
import argparse

def save_huggingface_model(
    model_name: str,
    out_dir: str,
):
    """
    Download and save a pre-trained Hugging Face model to the specified directory.
    """
    # Explicitly download the model and tokenizer
    print(f"Downloading model '{model_name}'...")
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Save the model and tokenizer to the output directory
    os.makedirs(out_dir, exist_ok=True)
    print(f"Saving model to '{out_dir}'...")
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Model '{model_name}' saved to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Download and save a pre-trained Hugging Face model to the specified directory.")
    parser.add_argument("--model_name", type=str, required=True, help="Name of the Hugging Face model (e.g., 'flyingbugs/WMDP_GradDiff_WAGLE_Zephyr_7B').")
    parser.add_argument("--out_dir", type=str, required=True, help="Path to the directory where the model will be saved.")

    args = parser.parse_args()

    save_huggingface_model(
        model_name=args.model_name,
        out_dir=args.out_dir
    )
    
if __name__ == "__main__":
    main()