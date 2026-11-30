from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from .cache import make_cache_key


@dataclass(frozen=True)
class IgluRunConfig:
    """Resolved configuration for a single IGLU run.

    This is a typed wrapper around the loose dict configuration historically
    built inside `lora_init_iglu.py`.

    It intentionally preserves the same keys/defaults so behavior does not
    change; it just centralizes the construction to remove redundancy.
    """

    iglu_cfg: Dict[str, Any]


def build_iglu_cfg_from_model_cfg(
    model_cfg,
    *,
    loss_type: Optional[str] = None,
    method_args: Optional[Dict[str, Any]] = None,
    include_apply_only_fields: bool = True,
) -> Dict[str, Any]:
    """Build the legacy `iglu_cfg` dict from `model_cfg.peft.lora`.

    `include_apply_only_fields` is kept for future flexibility; currently both
    compute/apply include the same fields to ensure cache keys match.
    """

    iglu_cfg: Dict[str, Any] = {}
    peft_cfg = getattr(model_cfg, "peft", None)
    if peft_cfg is None:
        raise RuntimeError("[IGLU] Missing PEFT LoRA configuration in model_cfg")

    lora_cfg = peft_cfg.get("lora")
    iglu_cfg["r_use"] = lora_cfg.get("r")
    iglu_cfg["gamma"] = lora_cfg.get("gamma")
    iglu_cfg["cache_dir"] = lora_cfg.get("iglu_cache_dir")

    iglu_cfg["decomposition"] = lora_cfg.get("iglu_decomposition")
    iglu_cfg["scale"] = lora_cfg.get("iglu_scale")

    # Optional importance-based init (VILA)
    iglu_cfg["i_scaler"] = lora_cfg.get("iglu_i_scaler", None)

    # Optional VILA reference reproduction knobs
    iglu_cfg["tmp_adapter_name"] = lora_cfg.get(
        "iglu_tmp_adapter_name", "__iglu_vila_tmp__"
    )
    iglu_cfg["grad_accum_steps"] = int(lora_cfg.get("iglu_grad_accum_steps", 1))

    iglu_cfg["grad_project"] = bool(lora_cfg.get("iglu_grad_project"))
    iglu_cfg["add_retain_grad"] = bool(lora_cfg.get("iglu_add_retain_grad"))
    iglu_cfg["grad_projection_mode"] = str(
        lora_cfg.get("iglu_grad_projection_mode", "per_module")
    ).lower()

    iglu_cfg["grad_clip_enabled"] = bool(lora_cfg.get("iglu_grad_clip"))
    iglu_cfg["grad_clip_value"] = float(lora_cfg.get("iglu_grad_clip_value"))

    iglu_cfg["grad_max_steps"] = int(lora_cfg.get("iglu_grad_max_steps"))
    iglu_cfg["target_patterns"] = lora_cfg.get("target_modules")

    if loss_type is not None:
        iglu_cfg["loss_type"] = loss_type
    if method_args is not None:
        iglu_cfg["method_args"] = dict(method_args)

    return iglu_cfg


def build_cache_keys(
    *,
    model_path: str,
    model_cfg_payload: Dict[str, Any],
    data_cfg_payload: Dict[str, Any],
    template_args: Dict[str, Any],
    forget_split: Optional[str],
    retain_split: Optional[str],
    iglu_cfg: Dict[str, Any],
) -> Tuple[str, str, Dict[str, Any], Dict[str, Any]]:
    """Build grad_base_key and cache_key with their payloads.

    Returns:
        grad_base_key, cache_key, grad_base_payload, cache_payload
    """

    grad_base_payload: Dict[str, Any] = {
        "model_path": model_path,
        "model_cfg": model_cfg_payload,
        "data_cfg": data_cfg_payload,
        "template_args": template_args,
        "forget_split": forget_split,
        "retain_split": retain_split,
        "loss_type": iglu_cfg.get("loss_type"),
        "method_args": iglu_cfg.get("method_args"),
        "grad_max_steps": iglu_cfg.get("grad_max_steps"),
        "grad_project": iglu_cfg.get("grad_project"),
        "add_retain_grad": iglu_cfg.get("add_retain_grad"),
        "grad_projection_mode": iglu_cfg.get("grad_projection_mode"),
        "grad_clip_enabled": iglu_cfg.get("grad_clip_enabled"),
        "grad_clip_value": iglu_cfg.get("grad_clip_value"),
        "target_patterns": iglu_cfg.get("target_patterns"),
    }

    grad_base_key = make_cache_key(grad_base_payload)

    cache_payload: Dict[str, Any] = {
        "model_path": model_path,
        "model_cfg": model_cfg_payload,
        "data_cfg": data_cfg_payload,
        "template_args": template_args,
        "forget_split": forget_split,
        "retain_split": retain_split,
        "iglu_cfg": {k: v for k, v in iglu_cfg.items() if k != "cache_dir"},
        "grad_base_key": grad_base_key,
    }

    cache_key = make_cache_key(cache_payload)

    return grad_base_key, cache_key, grad_base_payload, cache_payload
