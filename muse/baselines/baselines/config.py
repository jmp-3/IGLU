import torch
from transformers import BitsAndBytesConfig

def make_quantization_config(choice: str | None):
    """
    Return a BitsAndBytesConfig (or None) based on quantization choice.

    - "llm.int8": 8-bit quantization for frozen backbone
    - "nf4": 4-bit NF4 quantization for frozen backbone
    - "bf16": no quantization, rely on bf16 weights
    - None: alias for "bf16"
    """
    if choice is None or choice == "bf16":
        return None
    if choice == "llm.int8":
        return BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=200.0)
    if choice == "nf4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    raise ValueError(f"Unknown quantization choice: {choice}")

# Keep a module-level default for backward compatibility (defaults to llm.int8)
quantization_config = make_quantization_config("llm.int8")

load_config = {
    "torch_dtype": torch.bfloat16,
    "low_cpu_mem_usage": True,
    "device_map": "auto",
    "quantization_config": quantization_config,
}

MAX_LEN_TOKENS = 4096   # Context length LLaMA 2
