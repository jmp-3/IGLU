from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn

from .logging_utils import get_iglu_logger

logger = get_iglu_logger()


def get_weight_variance(model: nn.Module, module_name: str) -> Optional[float]:
    """Best-effort helper to fetch variance of the backbone weight for a module."""

    try:
        sub = model.get_submodule(module_name)
    except Exception:  # pragma: no cover
        raise ValueError(f"Module {module_name} not found in model for weight variance")

    weight = getattr(sub, "weight", None)
    if not isinstance(weight, torch.Tensor):
        raise ValueError(f"Module {module_name} has no weight tensor for variance")
    try:
        return float(weight.detach().to(torch.float32).var().item())
    except Exception:  # pragma: no cover
        raise ValueError(f"Failed to compute weight variance for module {module_name}")


def fast_dst_matrix(m: int, n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Generate an m x n DST-I matrix on the given device/dtype."""

    transpose = False
    if m < n:
        m, n = n, m
        transpose = True

    assert n <= m, "n must be smaller than m"

    k = torch.arange(n, device=device, dtype=dtype).unsqueeze(1)  # (n, 1)
    i = torch.arange(m, device=device, dtype=dtype).unsqueeze(0)  # (1, m)

    dst_basis = torch.sin((i + 1) * (k + 1) * torch.pi / (m + 1))
    scale_local = torch.sqrt(torch.tensor(2.0 / (m + 1), device=device, dtype=dtype))
    dst_matrix = (scale_local * dst_basis).t()

    if transpose:
        dst_matrix = dst_matrix.t()

    return dst_matrix.to(device=device, dtype=dtype)


def rand_uniform(shape: Tuple[int, ...], *, device: torch.device) -> torch.Tensor:
    return (2.0 * torch.rand(shape, device=device, dtype=torch.float32) - 1.0)


def rand_normal(shape: Tuple[int, ...], *, device: torch.device) -> torch.Tensor:
    return torch.randn(shape, device=device, dtype=torch.float32)


def rand_arcsine(shape: Tuple[int, ...], *, device: torch.device) -> torch.Tensor:
    u = torch.rand(shape, device=device, dtype=torch.float32)
    return torch.sin(torch.pi * (u - 0.5))


def build_ab_from_gradient(
    G: torch.Tensor,
    r_use: int,
    decomposition: str,
    *,
    scale: Optional[str] = None,
    weight_var: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    """Build LoRA A/B from a projected gradient matrix using various schemes."""

    logger.info(f"[IGLU] Building IGLU A/B from gradient matrix G with shape {G.shape}")

    device = G.device
    d_out, d_in = G.shape
    if r_use == 0:
        raise ValueError("Requested rank r_use=0 for IGLU decomposition")

    if decomposition is None:
        RuntimeError("[IGLU] No decomposition specified'")
    else:
        decomp = decomposition.lower()

    G32 = G.float()
    q = min(4 * r_use, min(G32.shape))
    logger.info(
        f"[IGLU] Building IGLU A/B: decomp={decomp}, scale={scale}, "
        f"G_shape={G32.shape}, r_use={r_use}, q={q}"
    )

    niter = 8

    if decomp == "lora_ga":
        U, S, V = torch.svd_lowrank(G32, q=q, niter=niter)
        Vt = V.t()
        B = U[:, :r_use]
        A = Vt[r_use : 2 * r_use, :]
    elif decomp == "eckart_young_no_singular_values":
        U, S, V = torch.svd_lowrank(G32, q=q, niter=niter)
        U_r = U[:, :r_use]
        V_r_rows = V[:, :r_use].t()
        B = U_r
        A = V_r_rows
    elif decomp == "loram":
        A = fast_dst_matrix(r_use, d_in, device=device, dtype=torch.float32)
        B = fast_dst_matrix(d_out, r_use, device=device, dtype=torch.float32)
    elif decomp == "random_uniform":
        A = rand_uniform((r_use, d_in), device=device)
        B = rand_uniform((d_out, r_use), device=device)
    elif decomp == "random_arcsine":
        A = rand_arcsine((r_use, d_in), device=device)
        B = rand_arcsine((d_out, r_use), device=device)
    elif decomp == "random_normal":
        A = rand_normal((r_use, d_in), device=device)
        B = rand_normal((d_out, r_use), device=device)
    elif decomp == "eckart_young_scaled":
        U, S, V = torch.svd_lowrank(G32, q=q, niter=niter)
        U_r = U[:, :r_use]
        S_r = S[:r_use]
        eps = 1e-12
        norm = torch.linalg.norm(S_r)
        S_n = S / (norm + eps)
        S_r = S_n[:r_use]
        D = torch.diag(S_r.sqrt())
        V_r_rows = V[:, :r_use].t()
        B = U_r @ D
        A = D @ V_r_rows
    elif decomp == "eckart_young":
        U, S, V = torch.svd_lowrank(G32, q=q, niter=niter)
        U_r = U[:, :r_use]
        S_r = S[:r_use]
        V_r_rows = V[:, :r_use].t()
        D = torch.diag(S_r.sqrt())
        B = U_r @ D
        A = D @ V_r_rows
    elif decomp == "right_singular_vectors":
        U, S, V = torch.svd_lowrank(G32, q=q, niter=niter)
        V_r_rows = V[:, :r_use].t()
        B = torch.zeros((d_out, r_use), device=G32.device, dtype=G32.dtype)
        A = V_r_rows
    elif decomp == "right_singular_vectors_kaiming":
        U, S, V = torch.svd_lowrank(G32, q=q, niter=niter)
        V_r_rows = V[:, :r_use].t()
        B = torch.zeros((d_out, r_use), device=G32.device, dtype=G32.dtype)
        A = V_r_rows
        eps = 1e-12
        var_A = float(torch.var(A).item()) if torch.var(A).item() != 0.0 else eps
        A = (math.sqrt(1.0 / (3.0 * d_in)) / math.sqrt(var_A)) * A
    elif decomp == "right_svd_kaiming_random_basis":
        A = fast_dst_matrix(r_use, d_in, device=G32.device, dtype=torch.float32)
        B = torch.zeros((d_out, r_use), device=G32.device, dtype=G32.dtype)
        eps = 1e-12
        var_A = float(torch.var(A).item()) if torch.var(A).item() != 0.0 else eps
        A = (math.sqrt(1.0 / (3.0 * d_in)) / math.sqrt(var_A)) * A
    else:
        raise ValueError(f"Unknown IGLU decomposition method: {decomp}")

    logger.info(f"[IGLU] Built A/B: A_shape={A.shape}, B_shape={B.shape}")

    logger.info(
        "[IGLU] Variances: pre-scaling: var: A=%s, B=%s, mean, A=%s, B=%s"
        % (float(A.var().item()), float(B.var().item()), float(A.mean().item()), float(B.mean().item()))
    )

    if scale == "loram":
        if weight_var is None:
            raise ValueError("weight_var is required to apply 'loram' scale in IGLU")
        eps = 1e-12
        recon = B @ A
        var_recon = float(torch.var(recon).item()) if torch.var(recon).item() != 0.0 else eps
        variance_ratio = float(weight_var) / (var_recon + eps)
        min_dim = max(2, min(d_out, d_in))
        r_val = max(2, r_use)
        rho = math.log(r_val, min_dim)
        beta = math.pow(max(rho * variance_ratio, eps), 1.0 / 4.0)
        B = B * beta
        A = A * beta
        del recon
    elif scale == "lora_ga":
        scale_ga = (d_out ** 0.25) / (64 ** 0.5)
        B = B * scale_ga
        A = A * scale_ga
    elif scale == "ours_low_variance":
        recon = B @ A
        eps = 1e-12
        var_recon = float(torch.var(recon).item()) if torch.var(recon).item() != 0.0 else eps
        factor = math.sqrt(1.0 / (3.0 * d_in)) / math.sqrt(var_recon)
        A = factor * A
        B = factor * B
        del recon
    elif scale == "ours_high_variance":
        recon = B @ A
        eps = 1e-12
        var_recon = float(torch.var(recon).item()) if torch.var(recon).item() != 0.0 else eps
        factor = (1.0 / (3.0 * d_in) ** 0.25) / (var_recon ** 0.25)
        A = factor * A
        B = factor * B
        del recon

    logger.info(
        "[IGLU] Variances: post-scaling: var: A=%s, B=%s, mean, A=%s, B=%s"
        % (float(A.var().item()), float(B.var().item()), float(A.mean().item()), float(B.mean().item()))
    )

    B = B.to(G.dtype).contiguous()
    A = A.to(G.dtype).contiguous()
    return {"A": A.to(device), "B": B.to(device)}
