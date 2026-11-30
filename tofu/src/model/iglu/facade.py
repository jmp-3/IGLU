from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch import nn

from .cache import IgluCacheEntry, load_iglu_cache, save_iglu_cache
from .config import build_cache_keys, build_iglu_cfg_from_model_cfg
from .decomposition import build_ab_from_gradient, get_weight_variance
from .gradients import collect_gradients_for_iglu
from .logging_utils import get_iglu_logger
from .peft_apply import apply_lora_init
from .projection import project_forget_gradients
from .vila import build_ab_from_vila, compute_vila_importances_via_lora_grads

logger = get_iglu_logger()


def compute_lora_iglu_inits(
    model: torch.nn.Module,
    tokenizer,
    model_cfg,
    data_cfg,
    template_args: Dict[str, Any],
    forget_split: Optional[str] = None,
    retain_split: Optional[str] = None,
    loss_type: Optional[str] = None,
    method_args: Optional[Dict[str, Any]] = None,
) -> None:
    """Compute and cache IGLU initializations (A/B) without applying them."""

    from omegaconf import OmegaConf

    logger.info("[IGLU] ==== Computing IGLU initializations (compute-only) ====")

    iglu_cfg = build_iglu_cfg_from_model_cfg(
        model_cfg,
        loss_type=loss_type,
        method_args=method_args,
    )

    model_path = model_cfg.model_args.get("pretrained_model_name_or_path", "unknown")

    model_cfg_payload = OmegaConf.to_container(model_cfg, resolve=True)
    data_cfg_payload = OmegaConf.to_container(data_cfg, resolve=True)

    grad_base_key, cache_key, _grad_base_payload, cache_payload = build_cache_keys(
        model_path=model_path,
        model_cfg_payload=model_cfg_payload,
        data_cfg_payload=data_cfg_payload,
        template_args=template_args,
        forget_split=forget_split,
        retain_split=retain_split,
        iglu_cfg=iglu_cfg,
    )

    logger.info(f"[IGLU] [compute] grad_base_key={grad_base_key}")
    logger.info(f"[IGLU] [compute] cache_key={cache_key}")

    device = next(model.parameters()).device

    grads = collect_gradients_for_iglu(
        model=model,
        tokenizer=tokenizer,
        data_cfg=data_cfg,
        template_args=template_args,
        forget_split=forget_split,
        retain_split=retain_split,
        iglu_cfg=iglu_cfg,
        device=device,
    )

    logger.info("[IGLU] [compute] Collected gradients. Starting projection step.")

    decomposition = iglu_cfg.get("decomposition")
    grad_project = iglu_cfg.get("grad_project")
    add_retain_grad = iglu_cfg.get("add_retain_grad")

    grad_proj_mode = str(iglu_cfg.get("grad_projection_mode")).lower()
    if not grad_project:
        projected = {name: pair["g_f"] for name, pair in grads.items()}
        proj_stats = {}
    else:
        projected, proj_stats = project_forget_gradients(
            grads,
            global_projection=(grad_proj_mode == "global"),
            add_retain_grad=add_retain_grad,
        )
        try:
            import os
            import json as _json

            root_dir = os.path.join(iglu_cfg["cache_dir"], cache_key)
            os.makedirs(root_dir, exist_ok=True)
            stats_path = os.path.join(root_dir, "projection_stats.json")
            with open(stats_path, "w", encoding="utf-8") as _f:
                _json.dump(proj_stats, _f, indent=4)
        except Exception as _e:  # pragma: no cover
            logger.warning(f"Failed to write projection stats: {_e}")

    module_ab: Dict[str, Dict[str, torch.Tensor]] = {}

    r_use = iglu_cfg["r_use"]
    scale = iglu_cfg.get("scale", None)
    i_scaler = iglu_cfg.get("i_scaler", None)

    vila_importances: Dict[str, torch.Tensor] = {}
    vila_ref = str(decomposition).lower() in {"vila_ref", "vila-reference", "vila_ref_impl"}
    if vila_ref:
        vila_importances = compute_vila_importances_via_lora_grads(
            init_model=model,
            tokenizer=tokenizer,
            data_cfg=data_cfg,
            template_args=template_args,
            iglu_cfg=iglu_cfg,
            device=device,
        )

        logger.info(
            f"[IGLU] [compute] VILA(ref) importances computed for {len(vila_importances)} layers"
        )

    retain_grads: Dict[str, torch.Tensor] = {}
    forget_grads: Dict[str, torch.Tensor] = {}
    projection_grads: Dict[str, torch.Tensor] = {}
    weight_vars: Dict[str, torch.Tensor] = {}

    for name, pair in grads.items():
        retain_grads[name] = pair["g_r"]
        forget_grads[name] = pair["g_f"]

    logger.info(f"[IGLU] [compute] Building low-rank A/B for {len(projected)} projected gradients")
    for module_name, g_f_new in projected.items():
        try:
            if not torch.isfinite(g_f_new).all():
                logger.error(
                    f"[IGLU] Non-finite entries in projected gradient for module '{module_name}'."
                )
                raise RuntimeError(
                    f"Non-finite projected gradient for module '{module_name}' in compute_lora_iglu_inits"
                )

            if vila_ref:
                base_layer = model.get_submodule(module_name)
                W = base_layer.weight
                imp = None
                for k_imp, v_imp in vila_importances.items():
                    if module_name.endswith(k_imp) or k_imp in module_name:
                        imp = v_imp
                        break
                if imp is None:
                    short = module_name.split(".")[-1]
                    for k_imp, v_imp in vila_importances.items():
                        if k_imp.endswith(short) or short in k_imp:
                            imp = v_imp
                            break
                if imp is None:
                    raise RuntimeError(
                        f"[IGLU] Missing VILA(ref) importance for module '{module_name}'"
                    )

                print(
                    f"[IGLU][VILA] Importance for module '{module_name}': mean={imp.mean().item()}, var={imp.var().item()}"
                )

                ab = build_ab_from_vila(
                    W=W,
                    importance=imp,
                    r_use=int(r_use),
                    i_scaler=i_scaler,
                )
                weight_var = float(W.detach().to(torch.float32).var().item())

            else:
                G = g_f_new
                weight_var = get_weight_variance(model, module_name)
                logger.debug(
                    f"[IGLU] [compute] SVD input stats for '{module_name}': "
                    f"shape={tuple(G.shape)}, norm={G.norm().item():.6e}, "
                    f"weight_var={weight_var}"
                )

                ab = build_ab_from_gradient(
                    G,
                    r_use=r_use,
                    decomposition=decomposition,
                    scale=scale,
                    weight_var=weight_var,
                )

        except Exception as e:
            logger.error(
                f"[IGLU] Failed to build A/B for module '{module_name}' "
                f"(shape={tuple(g_f_new.shape)}, decomposition={decomposition}): {e}"
            )
            print(f"[IGLU] ERROR while building A/B for module '{module_name}': {e}")
            raise

        module_ab[module_name] = ab
        projection_grads[module_name] = g_f_new
        if weight_var is not None:
            weight_vars[module_name] = torch.tensor(float(weight_var), dtype=torch.float32)

    if not module_ab:
        msg = (
            "IGLU initialization produced no A/B matrices for any target "
            "module. Aborting instead of falling back to default LoRA "
            "initialization."
        )
        logger.error(msg)
        print(msg)
        raise RuntimeError(msg)

    cache_entry = IgluCacheEntry(
        retain=retain_grads,
        forget=forget_grads,
        projection=projection_grads,
        inits=module_ab,
    )
    if weight_vars:
        cache_entry.weights = weight_vars

    save_iglu_cache(
        iglu_cfg["cache_dir"],
        cache_key,
        cache_entry,
        meta={
            "cache_payload": cache_payload,
            "grad_base_key": grad_base_key,
        },
    )

    logger.info(
        f"[IGLU] [compute] Finished computing and caching IGLU initializations for "
        f"{len(module_ab)} modules"
    )


def apply_lora_iglu_inits(
    model: torch.nn.Module,
    model_cfg,
    data_cfg,
    template_args: Dict[str, Any],
    forget_split: Optional[str] = None,
    retain_split: Optional[str] = None,
    loss_type: Optional[str] = None,
    method_args: Optional[Dict[str, Any]] = None,
) -> None:
    """Load cached IGLU initializations and apply them to LoRA modules."""

    from omegaconf import OmegaConf

    logger.info("[IGLU] ==== Applying cached IGLU initializations to LoRA modules ====")

    iglu_cfg = build_iglu_cfg_from_model_cfg(
        model_cfg,
        loss_type=loss_type,
        method_args=method_args,
    )

    model_path = model_cfg.model_args.get("pretrained_model_name_or_path", "unknown")

    model_cfg_payload = OmegaConf.to_container(model_cfg, resolve=True)
    data_cfg_payload = OmegaConf.to_container(data_cfg, resolve=True)

    grad_base_key, cache_key, _grad_base_payload, _cache_payload = build_cache_keys(
        model_path=model_path,
        model_cfg_payload=model_cfg_payload,
        data_cfg_payload=data_cfg_payload,
        template_args=template_args,
        forget_split=forget_split,
        retain_split=retain_split,
        iglu_cfg=iglu_cfg,
    )

    device = next(model.parameters()).device

    logger.info(
        f"[IGLU] [apply] Attempting to load cached IGLU inits from "
        f"dir={iglu_cfg['cache_dir']} with cache_key={cache_key}"
    )

    cache_entry = load_iglu_cache(iglu_cfg["cache_dir"], cache_key, device=device)
    if cache_entry is None or not cache_entry.inits:
        msg = (
            "No cached IGLU inits found for current configuration. "
            "Make sure compute_lora_iglu_inits has been run first."
        )
        logger.error(msg)
        print(msg)
        raise RuntimeError(msg)

    cache_entry.to(device)
    logger.info(
        f"[IGLU] [apply] Loaded cached inits for {len(cache_entry.inits)} modules. "
        "Writing A/B into LoRA adapters."
    )

    peft_cfg = getattr(model_cfg, "peft", None)
    if peft_cfg is None:
        raise RuntimeError("PEFT/LoRA configuration not found in model_cfg; cannot apply IGLU inits")

    lora_section = peft_cfg.get("lora")
    if lora_section is None:
        raise RuntimeError("model_cfg.peft.lora not found; cannot apply IGLU inits")

    lora_args: Dict[str, Any] = dict(lora_section)
    lora_alpha = float(lora_args.get("alpha"))
    r = int(lora_args.get("r", iglu_cfg.get("r_use")))
    decomposition = iglu_cfg.get("decomposition", None)

    num_written = apply_lora_init(
        peft_model=model,
        inits=cache_entry.inits,
        lora_alpha=lora_alpha,
        r=r,
        eta=1.0,
        decomposition=decomposition,
    )
    if num_written == 0:
        msg = (
            "IGLU cached inits were loaded but no matching LoRA modules "
            "were updated. Check that PEFT is enabled and that "
            "target_modules match the IGLU keys. Aborting instead of "
            "falling back to default LoRA initialization."
        )
        logger.error(msg)
        print(msg)
        raise RuntimeError(msg)

    logger.info(f"[IGLU] [apply] Successfully applied IGLU A/B to {num_written} LoRA modules")


def initialize_lora_iglu(
    model: torch.nn.Module,
    tokenizer,
    model_cfg,
    data_cfg,
    template_args: Dict[str, Any],
    forget_split: Optional[str] = None,
    retain_split: Optional[str] = None,
    loss_type: Optional[str] = None,
    method_args: Optional[Dict[str, Any]] = None,
) -> None:
    """Main entry point to perform IGLU initialization of LoRA layers."""

    # Preserve the legacy orchestration: compute-only then apply.
    compute_lora_iglu_inits(
        model=model,
        tokenizer=tokenizer,
        model_cfg=model_cfg,
        data_cfg=data_cfg,
        template_args=template_args,
        forget_split=forget_split,
        retain_split=retain_split,
        loss_type=loss_type,
        method_args=method_args,
    )

    # At this point, callers are expected to have already attached PEFT; the
    # legacy monolith also provided a one-shot function, but the training flow
    # in this repo uses compute+apply explicitly.
    apply_lora_iglu_inits(
        model=model,
        model_cfg=model_cfg,
        data_cfg=data_cfg,
        template_args=template_args,
        forget_split=forget_split,
        retain_split=retain_split,
        loss_type=loss_type,
        method_args=method_args,
    )
