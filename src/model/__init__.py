from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Optional
from omegaconf import DictConfig, open_dict
from typing import Dict, Any
import os
import json
import torch
import logging
from model.probe import ProbedLlamaForCausalLM

from peft import LoraConfig, get_peft_model, PeftModel

from dotenv import load_dotenv
from huggingface_hub import login

load_dotenv()

hf_home = os.getenv("HF_HOME")

logger = logging.getLogger(__name__)

hf_token = os.environ.get("HF_TOKEN", None)
if hf_token is not None and hf_token != "":
    login(hf_token)

# check device

assert torch.cuda.is_available(), "ERROR: No GPU found! Stopping execution."

print("GPU detected - continuing...")

MODEL_REGISTRY: Dict[str, Any] = {}


def _register_model(model_class):
    MODEL_REGISTRY[model_class.__name__] = model_class


def get_dtype(model_args):
    with open_dict(model_args):
        torch_dtype = model_args.pop("torch_dtype", None)
    if model_args.get("attn_implementation", None) == "flash_attention_2":
        # This check handles https://github.com/Dao-AILab/flash-attention/blob/7153673c1a3c7753c38e4c10ef2c98a02be5f778/flash_attn/flash_attn_triton.py#L820
        # If you want to run at other precisions consider running "training or inference using
        # Automatic Mixed-Precision via the `with torch.autocast(device_type='torch_device'):`
        # decorator" or using an attn_implementation compatible with the precision in the model
        # config.
        assert torch_dtype in ["float16", "bfloat16"], ValueError(
            f"Invalid torch_dtype '{torch_dtype}' for the requested attention "
            f"implementation: 'flash_attention_2'. Supported types are 'float16' "
            f"and 'bfloat16'."
        )
    if torch_dtype == "float16":
        return torch.float16
    elif torch_dtype == "bfloat16":
        return torch.bfloat16
    return torch.float32


def _load_backbone(model_cfg: DictConfig):
    """Load the base causal LM (optionally with adapter_path) but no LoRA.

    This is the model on which IGLU should operate: gradients, projections
    and low-rank bases are always computed with respect to these backbone
    weights, before any PEFT/LoRA wrapping is applied.
    """

    assert model_cfg is not None and model_cfg.model_args is not None, ValueError(
        "Model config not found or model_args absent in configs/model."
    )
    # Optional explicit adapter path for evaluation of PEFT/LoRA checkpoints.
    # This lets us keep the base model in `model_args.pretrained_model_name_or_path`
    # and point `model.adapter_path` to a local adapter directory.
    adapter_path = model_cfg.get("adapter_path", None)

    model_args = model_cfg.model_args
    torch_dtype = get_dtype(model_args)
    model_handler = model_cfg.get("model_handler", "AutoModelForCausalLM")
    model_cls = MODEL_REGISTRY[model_handler]
    with open_dict(model_args):
        model_path = model_args.pop("pretrained_model_name_or_path", None)

    # First, try to load the model directly from the given path / repo id.
    # If this fails and the path looks like a PEFT adapter folder, we fall
    # back to loading the base model + adapters.
    try:
        model = model_cls.from_pretrained(
            pretrained_model_name_or_path=model_path,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            **model_args,
            cache_dir=hf_home,
        )
    except Exception:
        logger.warning(f"Model {model_path} requested with {model_cfg.model_args}")
        raise RuntimeError("Failed to load model from pretrained_model_name_or_path.")
        
    # If an explicit adapter_path is provided in the config and points to a
    # PEFT directory, load adapters on top of the base model. This is the
    # preferred way to evaluate adapter-only checkpoints.
    if adapter_path:
        # If user explicitly asked for adapters, we should either succeed
        # in loading them or raise a clear error instead of silently
        # evaluating the frozen backbone.
        if not (PeftModel is not None and isinstance(adapter_path, str) and os.path.isdir(adapter_path)):
            raise RuntimeError(
                f"adapter_path={adapter_path} was provided but is not a valid PEFT directory. "
                "Make sure it exists and contains adapter_config.json / adapter_model.safetensors."
            )
        if isinstance(model, PeftModel):
            logger.info(
                "adapter_path is set to '%s' but model is already a PeftModel; "
                "skipping additional adapter load to avoid double-wrapping.",
                adapter_path,
            )
        else:
            try:
                logger.info(
                    "Loading PEFT adapters from '%s' on top of base model '%s'",
                    adapter_path,
                    model_path,
                )
                model = PeftModel.from_pretrained(model, adapter_path)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load adapters from '{adapter_path}' via adapter_path: {e}"
                ) from e
    else:
        logger.info("No adapter_path provided; using base model only.")
        
    return model


def get_backbone_and_tokenizer(model_cfg: DictConfig):
    """Return backbone model + tokenizer with **no** automatic LoRA wrapping.

    Training pipelines that use IGLU should call this function, run
    `compute_lora_iglu_inits` on the returned model, and then attach PEFT
    adapters plus IGLU inits explicitly in the training script.
    """

    model = _load_backbone(model_cfg)
    tokenizer_args = model_cfg.tokenizer_args
    tokenizer = get_tokenizer(tokenizer_args)
    return model, tokenizer


def get_model(model_cfg: DictConfig):
    """Return model + tokenizer, optionally wrapped with PEFT/LoRA.

    This is suitable for evaluation and for training flows that do **not**
    require IGLU. For IGLU-based training, prefer
    `get_backbone_and_tokenizer` and handle PEFT + IGLU inits explicitly.
    """

    model = _load_backbone(model_cfg)
    tokenizer_args = model_cfg.tokenizer_args

    # Final debug: log what we actually ended up with.
    adapter_path = model_cfg.get("adapter_path", None)
    is_peft = isinstance(model, PeftModel)
    logger.warning(
        f"[DEBUG] get_model: adapter_path={adapter_path}, is_peft={is_peft}"
    )

    # Optionally wrap with PEFT/LoRA adapters for parameter-efficient unlearning.
    # If the model is already a PeftModel (e.g., loaded from an adapter folder
    # or via adapter_path), we skip this step to avoid double-wrapping.
    peft_cfg: Optional[DictConfig] = model_cfg.get("peft", None)

    if peft_cfg and peft_cfg.get("enabled", False) and not isinstance(model, PeftModel):

        lora_args = dict(peft_cfg.get("lora"))
        # Reasonable defaults if not provided
        r = lora_args.get("r", 8)
        lora_alpha = lora_args.get("alpha")
        lora_dropout = lora_args.get("dropout")
        bias = lora_args.get("bias", "none")
        task_type = lora_args.get("task_type", "CAUSAL_LM")
        target_modules = lora_args.get("target_modules", None)
        # Build LoRA config
        lora_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias=bias,
            task_type=task_type,
            target_modules=target_modules,
        )
        logger.info(
            f"Wrapping model with PEFT LoRA: r={r}, alpha={lora_alpha}, dropout={lora_dropout}, target_modules={target_modules}"
        )
        model = get_peft_model(model, lora_config)
        # Print trainable parameters for visibility
        try:
            model.print_trainable_parameters()
        except Exception:
            raise RuntimeError("Failed to print trainable parameters of PEFT model.")

    tokenizer = get_tokenizer(tokenizer_args)
    return model, tokenizer


def _add_or_replace_eos_token(tokenizer, eos_token: str) -> None:
    is_added = tokenizer.eos_token_id is None
    num_added_tokens = tokenizer.add_special_tokens({"eos_token": eos_token})

    if is_added:
        logger.info("Add eos token: {}".format(tokenizer.eos_token))
    else:
        logger.info("Replace eos token: {}".format(tokenizer.eos_token))

    if num_added_tokens > 0:
        logger.info("New tokens have been added, make sure `resize_vocab` is True.")


def get_tokenizer(tokenizer_cfg: DictConfig):
    try:
        tokenizer = AutoTokenizer.from_pretrained(**tokenizer_cfg, cache_dir=hf_home)
    except Exception as e:
        error_message = (
            f"{'--' * 40}\n"
            f"Error {e} fetching tokenizer using AutoTokenizer.\n"
            f"Tokenizer requested from path: {tokenizer_cfg.get('pretrained_model_name_or_path', None)}\n"
            f"Full tokenizer config: {tokenizer_cfg}\n"
            f"{'--' * 40}"
        )
        raise RuntimeError(error_message)

    if tokenizer.eos_token_id is None:
        logger.info("replacing eos_token with <|endoftext|>")
        _add_or_replace_eos_token(tokenizer, eos_token="<|endoftext|>")

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Setting pad_token as eos token: {}".format(tokenizer.pad_token))

    return tokenizer


# register models
_register_model(AutoModelForCausalLM)
_register_model(ProbedLlamaForCausalLM)
