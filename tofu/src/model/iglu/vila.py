from __future__ import annotations

import copy
import math
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from peft import LoraConfig, get_peft_model
from peft.tuners.lora import Linear as LoraLinear

from trainer.utils import compute_batch_nll, compute_dpo_loss, compute_kl_divergence

from .logging_utils import get_iglu_logger

logger = get_iglu_logger()


def temporary_peft_lora_model(
    model: nn.Module,
    *,
    r: int,
    target_modules: list,
    adapter_name: str,
) -> nn.Module:
    """Attach a temporary PEFT LoRA adapter to a backbone model."""

    peft_cfg = LoraConfig(
        r=r,
        lora_alpha=1.0,
        target_modules=target_modules,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, peft_cfg, adapter_name=adapter_name)
    return peft_model


def reinit_temp_lora_adapter_nonzero(peft_model: nn.Module, adapter_name: str) -> None:
    """Re-init ONLY the temporary LoRA adapter so A and B are non-zero."""

    for _, mod in peft_model.named_modules():
        if not isinstance(mod, LoraLinear):
            continue
        if not hasattr(mod, "lora_A") or not hasattr(mod, "lora_B"):
            continue
        if adapter_name not in mod.lora_A or adapter_name not in mod.lora_B:
            continue

        A = mod.lora_A[adapter_name].weight
        B = mod.lora_B[adapter_name].weight
        with torch.no_grad():
            nn.init.kaiming_uniform_(A, a=math.sqrt(5))
            nn.init.kaiming_uniform_(B, a=math.sqrt(5))


def remove_peft_adapter(model: nn.Module, adapter_name: str) -> nn.Module:
    """Best-effort removal of a PEFT adapter."""

    if hasattr(model, "delete_adapter"):
        try:
            model.delete_adapter(adapter_name)
            return model
        except Exception:
            pass
    if hasattr(model, "unload"):
        try:
            return model.unload()
        except Exception:
            pass
    return model


def compute_vila_importances_via_lora_grads(
    init_model: nn.Module,
    tokenizer,
    data_cfg,
    template_args: Dict[str, Any],
    iglu_cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Reproduce reference VILA importance computation exactly."""

    from data import get_data, get_collators
    from omegaconf import OmegaConf

    r = int(iglu_cfg.get("r_use"))
    target_modules = list(iglu_cfg.get("target_patterns") or [])
    grad_accum_steps = int(iglu_cfg.get("grad_accum_steps", 200))
    max_steps = int(iglu_cfg.get("grad_max_steps", 400))
    adapter_name = str(iglu_cfg.get("tmp_adapter_name", "__iglu_vila_tmp__"))
    eps = 1e-5

    data = get_data(data_cfg, mode="unlearn", tokenizer=tokenizer, template_args=template_args)
    train_dataset = data["train"]
    collator_cfg = OmegaConf.create({"collator": {"handler": "DataCollatorForSupervisedDataset", "args": {}}})
    collator = get_collators(collator_cfg, tokenizer=tokenizer)
    dataloader = DataLoader(train_dataset, batch_size=1, shuffle=False, collate_fn=collator)

    peft_model = temporary_peft_lora_model(
        init_model,
        r=r,
        target_modules=target_modules,
        adapter_name=adapter_name,
    )
    peft_model.to(device)
    peft_model.train()

    reinit_temp_lora_adapter_nonzero(peft_model, adapter_name)

    grad_f: Dict[str, torch.Tensor] = {}
    grad_r: Dict[str, torch.Tensor] = {}
    sq_grad_f: Dict[str, torch.Tensor] = {}
    sq_grad_r: Dict[str, torch.Tensor] = {}
    for n, p in peft_model.named_parameters():
        if "lora" in n:
            z = torch.zeros_like(p.detach(), device=device)
            grad_f[n] = z.clone()
            grad_r[n] = z.clone()
            sq_grad_f[n] = z.clone()
            sq_grad_r[n] = z.clone()

    loss_type: str = str(iglu_cfg.get("loss_type", "ga_gdr"))
    method_args: Dict[str, Any] = iglu_cfg.get("method_args", {})
    beta_obj: float = float(method_args.get("beta", 3.5))
    delta_obj: float = float(method_args.get("delta", 0.0))
    retain_loss_type: str = str(method_args.get("retain_loss_type", "NLL")).upper()

    ref_model: Optional[nn.Module] = None

    def _get_ref_model() -> nn.Module:
        nonlocal ref_model
        if ref_model is None:
            ref_model = copy.deepcopy(init_model).to(device)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
        return ref_model

    def _retain_component(retain_inputs: Dict[str, Any]) -> torch.Tensor:
        if retain_loss_type == "KL":
            ref = _get_ref_model()
            kl_loss, _ = compute_kl_divergence(peft_model, ref, retain_inputs)
            return kl_loss
        outputs = peft_model(**retain_inputs)
        return outputs.loss

    def _forget_component(forget_inputs: Dict[str, Any]) -> torch.Tensor:
        if "simnpo" in loss_type:
            per_seq_nll, _ = compute_batch_nll(peft_model, forget_inputs)
            loss_mask = forget_inputs["labels"] != -100
            per_token_nll = per_seq_nll / loss_mask.sum(-1)
            z = per_token_nll - delta_obj
            return -F.logsigmoid(beta_obj * z).mean() * 2.0 / beta_obj
        if "npo" in loss_type and "simnpo" not in loss_type:
            ref = _get_ref_model()
            npo_loss, _ = compute_dpo_loss(
                model=peft_model,
                ref_model=ref,
                win_inputs=None,
                lose_inputs=forget_inputs,
                beta=beta_obj,
            )
            return npo_loss
        outputs = peft_model(**forget_inputs)
        return -outputs.loss

    def _count_tokens(inputs: Dict[str, Any]) -> int:
        try:
            pad = tokenizer.pad_token_id
            return int(torch.sum(inputs["input_ids"] != pad).item())
        except Exception:
            return int(inputs["input_ids"].numel())

    f_cnt = 0
    r_cnt = 0

    def _accumulate(role: str):
        nonlocal f_cnt, r_cnt
        peft_model.zero_grad(set_to_none=True)
        step = 0
        for _, batch in enumerate(dataloader):
            if step >= max_steps:
                break
            split = batch.get(role)
            if split is None:
                continue
            inputs = {k: v.to(device) for k, v in split.items()}
            loss = _forget_component(inputs) if role == "forget" else _retain_component(inputs)
            (loss / max(1, grad_accum_steps)).backward()

            cnt = _count_tokens(inputs)
            if role == "forget":
                f_cnt += cnt
            else:
                r_cnt += cnt

            for n, p in peft_model.named_parameters():
                if "lora" in n and p.grad is not None:
                    g = p.grad.detach()
                    if role == "forget":
                        grad_f[n] += g * cnt
                        sq_grad_f[n] += grad_f[n]
                    else:
                        grad_r[n] += g * cnt
                        sq_grad_r[n] += grad_r[n]

                    p.grad = None
            step += 1

    _accumulate("forget")
    _accumulate("retain")

    importance_f: Dict[str, torch.Tensor] = {}
    importance_r: Dict[str, torch.Tensor] = {}
    for n in grad_f.keys():
        gf = grad_f[n]
        sqf = sq_grad_f[n]
        importance_f[n] = torch.clamp((sqf / max(1, f_cnt)) - (gf / max(1, f_cnt)).pow(2), min=0)
    for n in grad_r.keys():
        gr = grad_r[n]
        sgr = sq_grad_r[n]
        importance_r[n] = torch.clamp((sgr / max(1, r_cnt)) - (gr / max(1, r_cnt)).pow(2), min=0)

    layer_importances: Dict[str, torch.Tensor] = {}
    for n in list(importance_f.keys()):
        if "lora_B" in n:
            continue
        lora_A = n
        lora_B = n.replace(".lora_A", ".lora_B")
        if lora_B not in importance_f or lora_B not in importance_r:
            raise RuntimeError(f"Missing LoRA B importance for A param: {lora_A}")
        try:
            imp_f_ba = importance_f[lora_B].to(device) @ importance_f[lora_A].to(device)
            imp_r_ba = importance_r[lora_B].to(device) @ importance_r[lora_A].to(device)
        except Exception:
            raise RuntimeError(f"Failed to compute B@A importance for LoRA params: {lora_A}, {lora_B}")

        key = (
            lora_A.replace("module.", "")
            .replace(f".lora_A.{adapter_name}.weight", "")
            .replace(".lora_A.default.weight", "")
            .replace(".lora_A.weight", "")
            .replace(".lora_A.default.weight", "")
            .replace(".lora_A.weight", "")
        )
        layer_importances[key] = (imp_f_ba / max(1, f_cnt)) / (eps + (imp_r_ba / max(1, r_cnt)))

    peft_model = remove_peft_adapter(peft_model, adapter_name)

    return layer_importances


def compute_vila_importances_from_backbone_grads(
    grads: Dict[str, Dict[str, torch.Tensor]],
    steps_forget: int,
    steps_retain: int,
    eps: float = 1e-5,
) -> Dict[str, torch.Tensor]:
    denom_f = max(1, int(steps_forget))
    denom_r = max(1, int(steps_retain))

    importances: Dict[str, torch.Tensor] = {}
    for name, pair in grads.items():
        gf = pair.get("g_f")
        gr = pair.get("g_r")
        if gf is None or gr is None:
            continue

        gf_mean = gf / float(denom_f)
        gr_mean = gr / float(denom_r)
        var_f = torch.clamp(gf_mean.pow(2), min=0.0)
        var_r = torch.clamp(gr_mean.pow(2), min=0.0)
        importances[name] = var_f / (var_r + float(eps))

    return importances


def build_ab_from_vila(
    W: torch.Tensor,
    importance: torch.Tensor,
    r_use: int,
    *,
    i_scaler: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    device = W.device
    W32 = W.to(torch.float32)
    imp32 = importance.to(device=device, dtype=torch.float32)

    if imp32.ndim == 1:
        row_importance = imp32.abs()
    else:
        try:
            row_importance = imp32.sum(dim=1).sqrt()
        except Exception:
            row_importance = imp32.reshape(W32.shape).sum(dim=1).sqrt()

    row_importance = row_importance.to(device=device, dtype=torch.float32)

    q = min(4 * int(r_use), min(W32.shape))
    U, S, V = torch.svd_lowrank((row_importance[:, None] * W32), q=q, niter=4)

    if i_scaler == "loram":
        U_r = U[:, :r_use]
        S_r = S[:r_use]
        V_r_rows = V[:, :r_use].t()
        S_r = torch.diag(S_r)
        sqrtS = torch.sqrt(S_r)
        new_lora_A = sqrtS @ V_r_rows
        new_lora_B = (1.0 / (row_importance + 1e-5))[:, None] * (U_r @ sqrtS)

        recon = new_lora_B @ new_lora_A
        eps = 1e-12
        var_recon = float(torch.var(recon).item()) if torch.var(recon).item() != 0.0 else eps
        weight_var = float(W32.var().item())
        variance_ratio = weight_var / (var_recon + eps)
        min_dim = max(2, min(W32.shape))
        r_val = max(2, int(r_use))
        rho = math.log(r_val, min_dim)
        beta = math.pow(max(rho * variance_ratio, eps), 1.0 / 4.0)
        new_lora_A = new_lora_A * beta
        new_lora_B = new_lora_B * beta
        del recon

    elif i_scaler == "ours_high_variance":
        U_r = U[:, :r_use]
        S_r = S[:r_use]
        V_r_rows = V[:, :r_use].t()
        sqrtS = torch.diag(S_r.sqrt())
        new_lora_A = sqrtS @ V_r_rows
        new_lora_B = (1.0 / (row_importance + 1e-5))[:, None] * (U_r @ sqrtS)

        d_out, d_in = W32.shape
        recon = new_lora_B @ new_lora_A
        eps = 1e-12
        var_recon = float(torch.var(recon).item()) if torch.var(recon).item() != 0.0 else eps
        factor = (1.0 / (3.0 * d_in) ** 0.25) / (var_recon ** 0.25)
        new_lora_A = factor * new_lora_A
        new_lora_B = factor * new_lora_B
        del recon

    else:
        U_r = U[:, :r_use]
        S_r = S[:r_use]
        V_r_rows = V[:, :r_use].t()
        sqrtS = torch.diag(S_r.sqrt())
        new_lora_A = sqrtS @ V_r_rows
        new_lora_B = (1.0 / (row_importance + 1e-5))[:, None] * (U_r @ sqrtS)

        print(
            f"[IGLU][VILA] Built A/B: A_shape={new_lora_A.shape}, B_shape={new_lora_B.shape}"
        )
        print(f"A_mean={new_lora_A.mean().item()}, A_var={new_lora_A.var().item()}")
        print(f"B_mean={new_lora_B.mean().item()}, B_var={new_lora_B.var().item()}")

    return {
        "A": new_lora_A.to(dtype=W.dtype, device=device).contiguous(),
        "B": new_lora_B.to(dtype=W.dtype, device=device).contiguous(),
    }
