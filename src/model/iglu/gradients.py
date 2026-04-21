from __future__ import annotations

import copy
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from trainer.utils import compute_batch_nll, compute_dpo_loss, compute_kl_divergence

from .logging_utils import get_iglu_logger
from .types import GradsByModule

logger = get_iglu_logger()


def collect_gradients_for_iglu(
    model: torch.nn.Module,
    tokenizer,
    data_cfg,
    template_args: Dict[str, Any],
    forget_split: str,
    retain_split: str,
    iglu_cfg: Dict[str, Any],
    device: torch.device,
) -> GradsByModule:
    """Compute gradient estimates for forget and retain sets with accumulation.

    This is a 1:1 move of `_collect_gradients_for_iglu`.
    """

    from data import get_data, get_collators
    from omegaconf import OmegaConf

    logger.info("[IGLU] Starting gradient collection for IGLU")
    model.to(device)

    max_steps = int(iglu_cfg.get("grad_max_steps"))
    grad_project = bool(iglu_cfg.get("grad_project"))
    add_retain_grad = bool(iglu_cfg.get("add_retain_grad", True))
    grad_clip_enabled = bool(iglu_cfg.get("grad_clip_enabled",))
    grad_clip_value = float(iglu_cfg.get("grad_clip_value"))
    logger.info(
        f"[IGLU] grad_max_steps={max_steps},"
        f" grad_project={grad_project}, "
        f" add_retain_grad={add_retain_grad}, "
        f"grad_clip_enabled={grad_clip_enabled}, grad_clip_value={grad_clip_value}"
    )

    logger.info("[IGLU] Building Forget/Retain datasets for gradient collection")
    data = get_data(data_cfg, mode="unlearn", tokenizer=tokenizer, template_args=template_args)
    train_dataset = data["train"]

    collator_cfg = OmegaConf.create(
        {
            "collator": {
                "handler": "DataCollatorForSupervisedDataset",
                "args": {},
            }
        }
    )
    collator = get_collators(collator_cfg, tokenizer=tokenizer)

    dataloader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collator,
    )

    num_samples = len(train_dataset)

    logger.info(
        f"[IGLU] Built dataloader for gradient collection: " f"num_samples={num_samples}"
    )

    target_patterns = iglu_cfg.get("target_patterns")

    def _is_target_param(name: str) -> bool:
        if "lora_" in name:
            return False
        if not any(pat in name for pat in target_patterns):
            return False
        return name.endswith(".weight")

    param_to_module: Dict[str, str] = {}
    named_params = list(model.named_parameters())
    for name, _ in sorted(named_params, key=lambda x: x[0]):
        if not _is_target_param(name):
            continue
        module_name = name[: -len(".weight")] if name.endswith(".weight") else name
        param_to_module[name] = module_name

    logger.info(
        f"[IGLU] Tracking gradients for {len(param_to_module)} backbone "
        f"projection weights matching patterns={target_patterns}"
    )

    grads_f: Dict[str, torch.Tensor] = {}
    grads_r: Dict[str, torch.Tensor] = {}
    grads_total: Dict[str, torch.Tensor] = {}

    named_params_dict = dict(named_params)
    for name in sorted(param_to_module.keys()):
        module_name = param_to_module.get(name)
        param = named_params_dict.get(name)
        if module_name is None or param is None:
            continue
        grads_f[module_name] = torch.zeros_like(param, device=device)
        grads_r[module_name] = torch.zeros_like(param, device=device)
        grads_total[module_name] = torch.zeros_like(param, device=device)

    loss_type: str = iglu_cfg.get("loss_type", "ga_gdr")
    method_args: Dict[str, Any] = iglu_cfg.get("method_args", {})

    gamma_obj: float = float(method_args.get("gamma", 1.0))
    alpha_obj: float = float(method_args.get("alpha", 0.25))
    beta_obj: float = float(method_args.get("beta", 3.5))
    delta_obj: float = float(method_args.get("delta", 0.0))
    retain_loss_type: str = str(method_args.get("retain_loss_type", "NLL")).upper()

    logger.info(
        "[IGLU] method args: "
        f"loss_type={loss_type}, "
        f"gamma={gamma_obj}, alpha={alpha_obj}, "
        f"beta={beta_obj}, delta={delta_obj}, "
        f"retain_loss_type={retain_loss_type}"
    )

    ref_model: Optional[torch.nn.Module] = None

    def _get_ref_model() -> torch.nn.Module:
        nonlocal ref_model
        if ref_model is None:
            ref_model = copy.deepcopy(model).to(device)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
        return ref_model

    def _compute_retain_loss(retain_inputs: Optional[Dict[str, Any]]) -> torch.Tensor:
        if retain_inputs is None:
            return torch.zeros((), device=device)

        retain_inputs = {
            "input_ids": retain_inputs["input_ids"].to(device),
            "attention_mask": retain_inputs["attention_mask"].to(device),
            "labels": retain_inputs["labels"].to(device),
        }

        if retain_loss_type == "KL":
            ref = _get_ref_model()
            kl_loss, _ = compute_kl_divergence(model, ref, retain_inputs)
            return kl_loss
        outputs = model(**retain_inputs)
        return outputs.loss

    def _compute_forget_retain_losses(batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        forget_inputs = batch.get("forget")
        retain_inputs = batch.get("retain")

        if forget_inputs is None:
            raise RuntimeError("[IGLU] Missing 'forget' inputs in batch")
        if retain_inputs is None:
            raise RuntimeError("[IGLU] Missing 'retain' inputs in batch")

        forget_component = torch.zeros((), device=device)
        retain_component = torch.zeros((), device=device)

        if loss_type == "simnpo_gdr":
            if forget_inputs is not None:
                f_in = {k: v.to(device) for k, v in forget_inputs.items()}
                forget_labels = f_in["labels"]
                loss_mask = forget_labels != -100
                per_seq_nll, _ = compute_batch_nll(model, f_in)
                per_token_nll = per_seq_nll / loss_mask.sum(-1)
                z = per_token_nll - delta_obj
                forget_component = -F.logsigmoid(beta_obj * z).mean() * 2.0 / beta_obj

            if retain_inputs is not None:
                retain_component = _compute_retain_loss(retain_inputs)

        elif loss_type == "npo_gdr":
            if forget_inputs is not None:
                f_in = {k: v.to(device) for k, v in forget_inputs.items()}
                ref = _get_ref_model()
                npo_loss, _ = compute_dpo_loss(
                    model=model,
                    ref_model=ref,
                    win_inputs=None,
                    lose_inputs=f_in,
                    beta=beta_obj,
                )
                forget_component = npo_loss

            if retain_inputs is not None:
                retain_component = _compute_retain_loss(retain_inputs)

        else:
            if forget_inputs is not None:
                f_in = {
                    "input_ids": forget_inputs["input_ids"].to(device),
                    "attention_mask": forget_inputs["attention_mask"].to(device),
                    "labels": forget_inputs["labels"].to(device),
                }
                forget_outputs = model(**f_in)
                forget_component = -forget_outputs.loss

            if retain_inputs is not None:
                retain_component = _compute_retain_loss(retain_inputs)

        forget_loss = forget_component
        retain_loss = retain_component
        return forget_loss, retain_loss

    def _accumulate(split_key: str, grads_store: Dict[str, torch.Tensor]) -> int:
        step = 0
        model.zero_grad()
        for _, batch in enumerate(dataloader):
            if step >= max_steps:
                break
            if split_key not in batch:
                raise RuntimeError(f"Batch missing expected split key '{split_key}'")
            forget_loss, retain_loss = _compute_forget_retain_losses(batch)
            loss = forget_loss if split_key == "forget" else retain_loss

            loss.backward()

            for name, param in model.named_parameters():
                module_name = param_to_module.get(name, None)
                if module_name is not None and param.grad is not None:
                    grads_store[module_name] += param.grad.detach().clone()

            model.zero_grad()
            step += 1

        logger.info(f"[IGLU] _accumulate split='{split_key}': steps={step}")
        return step

    def _accumulate_total(grads_store: Dict[str, torch.Tensor]) -> int:
        step = 0
        model.zero_grad()
        total_forget_examples = 0
        total_retain_examples = 0
        for batch_idx, batch in enumerate(dataloader):
            if step >= max_steps:
                break
            forget_loss, retain_loss = _compute_forget_retain_losses(batch)
            loss = forget_loss + retain_loss

            if not torch.isfinite(loss):
                logger.error(
                    f"[IGLU] Non-finite total loss during grad collection "
                    f"(batch_idx={batch_idx}, step={step}): "
                    f"forget_loss={forget_loss.item()}, retain_loss={retain_loss.item()}, "
                    f"combined={loss.item()}"
                )
                raise RuntimeError("Non-finite total loss in _accumulate_total")

            try:
                f_in = batch.get("forget", None)
                if isinstance(f_in, dict) and "input_ids" in f_in:
                    total_forget_examples += int(f_in["input_ids"].size(0))
                r_in = batch.get("retain", None)
                if isinstance(r_in, dict) and "input_ids" in r_in:
                    total_retain_examples += int(r_in["input_ids"].size(0))
            except Exception:
                raise RuntimeError("Failed to count forget/retain examples in batch")

            loss.backward()
            for name, param in model.named_parameters():
                module_name = param_to_module.get(name, None)
                if module_name is not None and param.grad is not None:
                    grads_store[module_name] += param.grad.detach().clone()

            model.zero_grad()
            step += 1

        logger.info(
            f"forget examples seen={total_forget_examples}, "
            f"retain examples seen={total_retain_examples}, "
            f"steps={step}"
        )

        return step

    if not grad_project:
        logger.info("[IGLU] grad_project=False: accumulating gradients of L = L_f + L_r")
        steps_total = _accumulate_total(grads_total)
        if steps_total == 0:
            logger.error(
                "[IGLU] _accumulate_total took 0 effective steps; cannot form gradients."
            )
            raise RuntimeError("No steps taken in _accumulate_total for grad_project=False")

        result: GradsByModule = {}
        for module_name in grads_total.keys():
            g_f_tensor = grads_total[module_name].detach()
            result[module_name] = {
                "g_f": g_f_tensor / max(1, steps_total),
                "g_r": torch.zeros_like(g_f_tensor, device=device),
            }
    else:
        steps_forget = _accumulate("forget", grads_f)
        steps_retain = _accumulate("retain", grads_r)

        denom_f = max(1, steps_forget)
        denom_r = max(1, steps_retain)
        for name in grads_f.keys():
            grads_f[name] = grads_f[name] / denom_f
        for name in grads_r.keys():
            grads_r[name] = grads_r[name] / denom_r

        result = {}
        for module_name in grads_f.keys():
            gf = grads_f[module_name].detach()
            gr = grads_r[module_name].detach()
            result[module_name] = {"g_f": gf, "g_r": gr}

        for module_name in result.keys():
            result[module_name]["_steps_f"] = torch.tensor(int(steps_forget), device=device)
            result[module_name]["_steps_r"] = torch.tensor(int(steps_retain), device=device)

    if grad_clip_enabled:
        clip_min = -float(grad_clip_value)
        clip_max = float(grad_clip_value)
        for pair in result.values():
            pair["g_f"].clamp_(min=clip_min, max=clip_max)
            pair["g_r"].clamp_(min=clip_min, max=clip_max)

    for idx, (name, pair) in enumerate(result.items()):
        if idx >= 5:
            break
        logger.info(
            f"[IGLU] Grad example {idx}: param={name}, "
            f"g_f_shape={pair['g_f'].shape}, g_r_shape={pair['g_r'].shape}"
        )

    logger.info(
        f"[IGLU] Finished gradient collection for {len(result)} parameters "
        f"(grad_project={grad_project})"
        f"(add_retain_grad={add_retain_grad})"
    )
    return result
