from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch import nn

from peft.tuners.lora import Linear as LoraLinear

from .logging_utils import get_iglu_logger

logger = get_iglu_logger()


def map_iglu_keys_to_peft_modules(peft_model: nn.Module, init_keys) -> Dict[str, str]:
    iglu_to_peft: Dict[str, str] = {}

    for name, mod in peft_model.named_modules():
        if isinstance(mod, LoraLinear):
            for k in init_keys:
                if k in name:
                    iglu_to_peft[k] = name
                    logger.info(
                        f"[IGLU] Mapping IGLU init key '{k}' to PEFT module '{name}'"
                    )

    return iglu_to_peft


def apply_lora_init(
    peft_model: nn.Module,
    inits: Dict[str, Dict[str, torch.Tensor]],
    lora_alpha: float,
    r: int,
    eta: float,
    decomposition: Optional[str] = None,
) -> int:
    """Write IGLU A/B into PEFT LoRA layers."""

    skip_absorption = decomposition in {
        "right_singular_vectors",
        "right_singular_vectors_kaiming",
        "right_svd_kaiming_random_basis",
    }

    num_written = 0

    for k, v in list(inits.items())[:1]:
        print(k)
        print(v.keys())
        print(v["A"].shape, v["B"].shape)
        print(v["A"].dtype, v["B"].dtype)

    iglu_to_peft = map_iglu_keys_to_peft_modules(peft_model, inits.keys())

    named_modules = dict(peft_model.named_modules())

    for k, v in inits.items():
        A_tgt = named_modules[iglu_to_peft[k]].lora_A["default"].weight
        B_tgt = named_modules[iglu_to_peft[k]].lora_B["default"].weight

        if A_tgt.shape != v["A"].shape or B_tgt.shape != v["B"].shape:
            raise RuntimeError(
                f"Shape mismatch when applying IGLU init to layer {k}: "
                f"A_tgt.shape={A_tgt.shape}, A_init.shape={v['A'].shape}, "
                f"B_tgt.shape={B_tgt.shape}, B_init.shape={v['B'].shape}"
            )

        with torch.no_grad():
            A_tgt.copy_(v["A"].to(device=A_tgt.device, dtype=A_tgt.dtype))
            B_tgt.copy_(v["B"].to(device=B_tgt.device, dtype=B_tgt.dtype))

            if not skip_absorption:
                base_layer = None
                if hasattr(named_modules[iglu_to_peft[k]], "get_base_layer"):
                    try:
                        base_layer = named_modules[iglu_to_peft[k]].get_base_layer()
                    except Exception:
                        raise RuntimeError(f"Failed to get base layer for LoRA module {k}")

                base_weight = getattr(base_layer, "weight", None) if base_layer is not None else None

                if isinstance(base_weight, torch.nn.Parameter):
                    scaling_val = float(lora_alpha) / float(r)
                    orig_dtype = base_weight.dtype

                    weight_orig32 = base_weight.data.to(torch.float32).clone()
                    B_mat = B_tgt.to(dtype=torch.float32)
                    A_mat = A_tgt.to(dtype=torch.float32)
                    offset32 = (B_mat @ A_mat) * float(scaling_val)

                    weight32 = weight_orig32 - offset32
                    base_weight.data.copy_(weight32.to(orig_dtype))

                    recon32 = weight32 + offset32
                    diff = (recon32 - weight_orig32).abs().max()
                    tol = 1e-4 if orig_dtype in (torch.float16, torch.bfloat16) else 1e-7
                    if diff > tol:
                        logger.warning(
                            "[IGLU] LoRA weight absorption diff for layer %s: "
                            "max|W_frozen+DeltaW-W_orig|=%.3e (tol=%.3e)",
                            k,
                            diff.item(),
                            tol,
                        )
                    else:
                        logger.info(
                            "[IGLU] LoRA weight absorption OK for layer %s: "
                            "max|W_frozen+DeltaW-W_orig|=%.3e (tol=%.3e)",
                            k,
                            diff.item(),
                            tol,
                        )

                    del weight_orig32, weight32, offset32, B_mat, A_mat, recon32, diff
            else:
                logger.info(
                    f"[IGLU] Skipping LoRA weight absorption for layer {k} "
                    f"due to decomposition='{decomposition}'"
                )

        num_written += 1

    logger.info(f"Applied IGLU A/B to {num_written} LoRA modules")
    return num_written
