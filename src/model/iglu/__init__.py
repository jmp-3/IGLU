"""IGLU (LoRA init) implementation package.

This package holds the implementation; the public entrypoints remain
available via `model.lora_init_iglu` for backward compatibility.
"""

from .logging_utils import get_iglu_logger
from .types import ABInit, GradPair, GradsByModule, ModuleInits

from .facade import apply_lora_iglu_inits, compute_lora_iglu_inits, initialize_lora_iglu
from .peft_apply import apply_lora_init

__all__ = [
    "get_iglu_logger",
    "ABInit",
    "GradPair",
    "GradsByModule",
    "ModuleInits",
    "compute_lora_iglu_inits",
    "apply_lora_iglu_inits",
    "initialize_lora_iglu",
    "apply_lora_init",
]
