from __future__ import annotations

from typing import Dict, Tuple

import torch

from .logging_utils import get_iglu_logger
from .types import GradsByModule

logger = get_iglu_logger()


def project_forget_gradients(
    grads: GradsByModule,
    *,
    global_projection: bool = False,
    add_retain_grad: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, float]]]:
    """Project forget gradients using the unified IGLU formulation."""

    logger.info(
        f"[IGLU] Projecting forget gradients against retain gradients "
        f"(unified, mode={'global' if global_projection else 'per-module'})"
        f"(add_retain_grad={add_retain_grad})"
    )
    projected: Dict[str, torch.Tensor] = {}
    stats: Dict[str, Dict[str, float]] = {}
    num_conflicts = 0
    eps = 1e-12

    if not global_projection:
        for name, pair in grads.items():
            g_f = pair["g_f"]
            g_r = pair["g_r"]

            original_shape = g_f.shape

            g_f_flat = g_f.float().view(-1)
            g_r_flat = g_r.float().view(-1)

            g_f_flat = g_f_flat.to(torch.float64)
            g_r_flat = g_r_flat.to(torch.float64)

            dot = torch.dot(g_f_flat, g_r_flat)
            denom = torch.dot(g_r_flat, g_r_flat)
            dot_clipped = torch.relu(-dot)
            _gamma = dot_clipped / (denom + eps)

            g_f_new = g_f_flat + _gamma * g_r_flat
            g_f_new = g_f_new.view(original_shape)

            if add_retain_grad:
                _projected = g_f_new + g_r.to(g_f_new.device)
            else:
                _projected = g_f_new

            projected[name] = _projected.to(g_f.dtype)

            stats[name] = {
                "dot": float(dot.item()),
                "dot_clipped": float(dot_clipped.item()),
                "denom": float(denom.item()),
                "gamma": float(_gamma.item()),
            }

            num_conflicts += 1

    else:
        global_dot = torch.tensor(0.0, device=next(iter(grads.values()))["g_f"].device)
        global_denom = torch.tensor(0.0, device=global_dot.device)

        for pair in grads.values():
            g_f = pair["g_f"]
            g_r = pair["g_r"]

            g_f_flat = g_f.float().view(-1).to(torch.float64)
            g_r_flat = g_r.float().view(-1).to(torch.float64)

            global_dot = global_dot + torch.dot(g_f_flat, g_r_flat)
            global_denom = global_denom + torch.dot(g_r_flat, g_r_flat)

        dot_clipped = torch.relu(-global_dot)
        _gamma = dot_clipped / (global_denom + eps)

        for name, pair in grads.items():
            g_f = pair["g_f"]
            g_r = pair["g_r"]

            g_f_flat = g_f.float().view(-1).to(torch.float64)
            g_r_flat = g_r.float().view(-1).to(torch.float64)

            original_shape = g_f.shape

            g_f_new = g_f_flat + _gamma * g_r_flat
            g_f_new = g_f_new.view(original_shape)

            if add_retain_grad:
                _projected = g_f_new + g_r.to(g_f_new.device)
            else:
                _projected = g_f_new

            projected[name] = _projected.to(g_f.dtype)

        # record the same global stats for each module
        # (preserve original semantics: last `name` in loop is used)
        stats[name] = {
            "dot": float(global_dot.item()),
            "dot_clipped": float(dot_clipped.item()),
            "denom": float(global_denom.item()),
            "gamma": float(_gamma.item()),
        }

        num_conflicts = 1

    logger.info(
        f"[IGLU] Projection complete. modules={len(grads)}, conflicts_resolved={num_conflicts}"
    )
    return projected, stats
