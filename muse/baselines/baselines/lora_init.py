"""
GPU-only LoRA initialization via IGLU:
- Estimate gradients for forget/retain with accumulation
- Detect conflicts and project forget gradients onto normal plane of retain
- Low-rank factorization (Eckart-Young) to build A_init/B_init
- Apply to PEFT LoRA layers with proper scaling
- Cache intermediate tensors on disk to avoid recomputation

Notes
- No CPU offload for the heavy ops; small scalars/metadata may be moved implicitly when calling .item() or saving to disk.
- SVD is performed in fp32 on the layer's CUDA device for stability.
"""
from __future__ import annotations

import os
import json
import hashlib
import contextlib
import uuid
import socket
import time
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import math
from peft import LoraConfig, get_peft_model

from .atomic_io import (
    fsync_dir,
    atomic_path,
    atomic_torch_save,
    atomic_json_dump,
    atomic_create_json,
)
# NOTE: match on LoraLayer, not on lora.Linear. The quantized adapters
# (lora.bnb.Linear8bitLt / Linear4bit, used whenever the frozen backbone is
# loaded with BitsAndBytes) do *not* subclass lora.Linear -- they only share
# LoraLayer -- so an isinstance check against lora.Linear misses every module
# on an int8/nf4 run.
from peft.tuners.lora import LoraLayer

from .dataset import DefaultDataset


@dataclass
class IgluConfig:
    r: int
    eta: float = 1.0
    gamma: float = 1.0
    grad_accum_steps: int = 1
    max_batches: Optional[int] = None
    conflict_mode: str = "per_layer"   # or "global"
    projection_mode: str = "only_if_conflict"  # or "always" / "none" / "sum" (gf + gr, no projection)
    cache_dir: Optional[str] = None
    force_recompute: bool = False
    decomposition: str = "lora_ga"  # or "eckart_young_scaled"
    # Global scaler to apply to the produced basis (None | 'loram' | 'default')
    scale: Optional[str] = None
    # Optional importance-based initialization (see extract_importance_vila.py / vila.py)
    i_type: Optional[str] = None  # 'fila' | 'vila' | None
    i_scaler: Optional[str] = None  # 'loram' | 'default' | None
    importance_file: Optional[str] = None
    # Loss-related fields so gradient estimation matches training
    loss_type: str = "ga"
    retain_loss_weight: float = 1.0
    simnpo_beta: float = 0.75
    npo_beta: float = 0.1
    # Optional reference model used for KL / NPO-style losses
    ref_model: Optional[nn.Module] = None


def _target_linear_modules(model: nn.Module, target_suffixes: List[str]) -> Dict[str, nn.Linear]:
    """Return mapping from full module path to Linear module to be LoRA-adapted.
    Matches on the last component of the module name against target_suffixes.
    """
    out: Dict[str, nn.Linear] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            last = name.split(".")[-1]
            if last in target_suffixes:
                out[name] = mod
    return out


def _dataloader_from_file(
    file_path: str,
    tokenizer,
    max_len: int,
    per_device_batch_size: int,
    add_bos_token: bool = True,
) -> DataLoader:
    ds = DefaultDataset(file_path, tokenizer=tokenizer, max_len=max_len, add_bos_token=add_bos_token)
    return DataLoader(ds, batch_size=per_device_batch_size, shuffle=False, drop_last=False)


@torch.no_grad()
def _cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    an = torch.linalg.vector_norm(a)
    bn = torch.linalg.vector_norm(b)
    if an.item() == 0.0 or bn.item() == 0.0:
        # Numerical guard only. Do NOT read this as "no conflict": a zero-norm
        # gradient means the estimate is degenerate, and callers must reject it
        # upstream rather than trust the 1.0 this returns.
        return torch.tensor(1.0, device=a.device, dtype=a.dtype)
    return (a.flatten() @ b.flatten()) / (an * bn + eps)


def _project(gf: torch.Tensor, gr: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    # Legacy helper no longer used by the main path; kept for backward compatibility
    denom = torch.linalg.vector_norm(gr)
    if denom.item() == 0.0:
        return gf
    alpha = (gf.flatten() @ gr.flatten()) / (denom * denom + eps)
    return gf - alpha * gr


def project_unified(gf: torch.Tensor, gr: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Unified per-layer projection: move gf along +gr to zero-out negative dot.
    If dot(gf, gr) >= 0, returns gf unchanged.
    """
    gf_f = gf.float().flatten()
    gr_f = gr.float().flatten()
    dot = torch.dot(gf_f, gr_f)
    dot_clipped = torch.relu(-dot)
    denom = torch.dot(gr_f, gr_f)
    gamma = dot_clipped / (denom + eps)
    out = gf.float() + gamma * gr.float()
    return out.to(gf.dtype)


def project_unified_global(layer_pairs: List[Tuple[torch.Tensor, torch.Tensor]], eps: float = 1e-12) -> List[torch.Tensor]:
    """Global projection: compute a single gamma from all layers and apply to each.
    Each pair is (gf, gr). If total retain norm is zero, returns original gfs.
    """
    sum_dot = 0.0
    sum_norm_gr_sq = 0.0
    for gf, gr in layer_pairs:
        gf_f = gf.float().flatten()
        gr_f = gr.float().flatten()
        sum_dot += float(torch.dot(gf_f, gr_f).item())
        sum_norm_gr_sq += float(torch.dot(gr_f, gr_f).item())
    dot_clipped = max(-sum_dot, 0.0)
    gamma = dot_clipped / (sum_norm_gr_sq + eps) if sum_norm_gr_sq > 0 else 0.0
    out: List[torch.Tensor] = []
    for gf, gr in layer_pairs:
        out.append((gf.float() + gamma * gr.float()).to(gf.dtype))
    return out


# Bumped whenever a change to the gradient/projection/decomposition pipeline
# makes previously cached artifacts wrong rather than merely stale. It is part
# of every cache key, so old directories are bypassed instead of being reloaded
# under a key that no longer describes how they were built.
#
#   2: the gradient estimator dropped the trailing partial accumulation group.
#      Any split shorter than grad_accum_steps cached an all-zero gradient; for
#      MUSE-Books retain1 (105 micro-batches vs grad_accum_steps=128) that made
#      gf_proj == gf in every layer and turned the IGLU projection into a no-op.
GRAD_PIPELINE_VERSION = 2


def _make_cache_key(
    model_id: str,
    forget_path: str,
    retain_path: Optional[str],
    tokenizer_id: str,
    max_len: int,
    r: int,
    eta: float,
    gamma: float,
    grad_accum_steps: int,
    max_batches: Optional[int],
    target_suffixes: List[str],
    # Every field below changes the A/B inits, so every field below must be in
    # the key. None of them may have a default: a default here is silent cache
    # aliasing between runs that are not the same experiment, and each of these
    # has caused exactly that. Prefer make_iglu_cache_key(), which fills them
    # all from the IgluConfig and cannot be called with a field missing.
    conflict_mode: str,
    projection_mode: str,
    loss_type: str,
    retain_loss_weight: float,
    simnpo_beta: float,
    npo_beta: float,
    extras: Optional[Dict[str, str]] = None,
) -> str:
    payload = {
        "model": model_id,
        "tokenizer": tokenizer_id,
        "forget": os.path.abspath(forget_path),
        "retain": None if retain_path is None else os.path.abspath(retain_path),
        "max_len": max_len,
        "r": r,
        "eta": eta,
        "gamma": gamma,
        "grad_accum_steps": grad_accum_steps,
        "max_batches": max_batches,
        "targets": sorted(target_suffixes),
        # How the forget gradient is projected off the retain gradient. Two runs
        # differing only here (e.g. the IGLU arm and its no-projection control)
        # produce different inits and must not share a directory.
        "conflict_mode": conflict_mode,
        "projection_mode": projection_mode,
        # Loss config, since the gradients themselves are loss-dependent.
        "loss_type": loss_type,
        "retain_loss_weight": retain_loss_weight,
        "simnpo_beta": simnpo_beta,
        "npo_beta": npo_beta,
        "pipeline_version": GRAD_PIPELINE_VERSION,
    }
    if extras:
        payload.update(extras)
    s = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def make_iglu_cache_key(
    cfg: IgluConfig,
    *,
    model_id: str,
    tokenizer_id: str,
    forget_file: str,
    retain_file: Optional[str],
    max_len: int,
    target_suffixes: List[str],
) -> str:
    """The cache key for a IgluConfig -- the only key builder callers should use.

    Every init-affecting knob lives on the config, so deriving the key from the
    config is what keeps the key honest. Hand-rolled _make_cache_key() calls are
    how the writer and the reader drifted onto different keys (the reader passed
    no loss fields and silently got the "ga" defaults, so a simnpo_gdr run never
    found its own cache) and how two projection settings collided on one hash.
    """
    return _make_cache_key(
        model_id=model_id,
        forget_path=forget_file,
        retain_path=retain_file,
        tokenizer_id=tokenizer_id,
        max_len=max_len,
        r=cfg.r,
        eta=cfg.eta,
        gamma=cfg.gamma,
        grad_accum_steps=cfg.grad_accum_steps,
        max_batches=cfg.max_batches,
        target_suffixes=target_suffixes,
        conflict_mode=cfg.conflict_mode,
        projection_mode=cfg.projection_mode,
        loss_type=cfg.loss_type,
        retain_loss_weight=cfg.retain_loss_weight,
        simnpo_beta=cfg.simnpo_beta,
        npo_beta=cfg.npo_beta,
        extras={
            "decomposition": cfg.decomposition,
            "i_type": cfg.i_type,
            "i_scaler": cfg.i_scaler,
            "scale": cfg.scale,
        },
    )


def _make_grad_base_key(
    model_id: str,
    forget_path: str,
    retain_path: Optional[str],
    tokenizer_id: str,
    max_len: int,
    grad_accum_steps: int,
    max_batches: Optional[int],
    target_suffixes: List[str],
    conflict_mode: str,
    projection_mode: str,
    # Loss-awareness: projections depend on how losses are formed
    loss_type: str = "ga",
    retain_loss_weight: float = 1.0,
    simnpo_beta: float = 0.75,
    npo_beta: float = 0.1,
) -> str:
    """A cache key for reusing gradients/projections across runs with different r/gamma.

    This key intentionally excludes rank (r), eta, and gamma since gf/gr/gf_proj do not depend on them
    in the unified projection formulation used here.
    """
    payload = {
        "model": model_id,
        "tokenizer": tokenizer_id,
        "forget": os.path.abspath(forget_path),
        "retain": None if retain_path is None else os.path.abspath(retain_path),
        "max_len": max_len,
        "grad_accum_steps": grad_accum_steps,
        "max_batches": max_batches,
        "targets": sorted(target_suffixes),
        "conflict_mode": conflict_mode,
        "projection_mode": projection_mode,
        # include loss settings that affect gradient / projection computations
        "loss_type": loss_type,
        "retain_loss_weight": retain_loss_weight,
        "simnpo_beta": simnpo_beta,
        "npo_beta": npo_beta,
        "pipeline_version": GRAD_PIPELINE_VERSION,
    }
    s = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


# Writers must never be observed half-done: `torch.save` truncates and rewrites
# its target in place, so a concurrent reader (another run in the same cache
# dir, or this run's own later stage) can open a partial zip and die with
# "PytorchStreamReader failed reading file data/N". Every cache write goes
# through the temp-file + os.replace helpers in atomic_io, whose temp names do
# not end in `.pt`, so `_iter_layer_files` skips them while in flight.
_fsync_dir = fsync_dir
_atomic_path = atomic_path
_atomic_torch_save = atomic_torch_save
_atomic_json_dump = atomic_json_dump


# A stage directory full of .pt files is not the same thing as a finished
# stage: a run killed midway through stage 4 leaves a plausible-looking
# inits/ that the next run would happily train on. Completion is therefore
# recorded explicitly, and only when the last layer has landed.
_LOCK_POLL_SECONDS = 30.0
_LOCK_TIMEOUT_SECONDS = 12 * 3600


def _stage_marker_path(base: str, stage: str) -> str:
    return os.path.join(base, f".done-{stage}.json")


def _mark_stage_done(base: str, stage: str, num_layers: int) -> None:
    _atomic_json_dump(
        {
            'stage': stage,
            'num_layers': num_layers,
            'pid': os.getpid(),
            'host': socket.gethostname(),
            'finished_at': time.time(),
        },
        _stage_marker_path(base, stage),
        indent=2,
    )


def _stage_is_complete(base: str, stage: str) -> bool:
    """True only if `stage` was marked done and still holds that many layers."""
    path = _stage_marker_path(base, stage)
    if not os.path.exists(path):
        return False
    try:
        with open(path, 'r') as f:
            marker = json.load(f)
    except Exception:
        return False
    expected = marker.get('num_layers')
    if not isinstance(expected, int) or expected <= 0:
        return False
    found = sum(1 for _ in _iter_layer_files(base, stage))
    if found != expected:
        print(f"[IGLU][cache] {base}/{stage}: marker says {expected} layers, found {found}; treating as incomplete.")
        return False
    return True


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by someone else
    return True


@contextlib.contextmanager
def _cache_dir_lock(base: str, wait_for=None, poll_seconds: float = _LOCK_POLL_SECONDS,
                    timeout_seconds: float = _LOCK_TIMEOUT_SECONDS):
    """Give one writer at a time exclusive use of a cache directory.

    Atomic writes stop a reader from seeing half a file; they do not stop two
    runs with the same config from recomputing over each other. This does: the
    second run blocks instead of duplicating an hour of GPU work, and picks up
    the first run's result via `wait_for`.

    Yields True if we own the lock and should compute, False if `wait_for`
    became true while waiting (the other run produced what we needed).

    A holder that dies takes its lock with it: the lock records pid and host, so
    a waiter on the same host reclaims it as soon as the pid is gone. Across
    hosts, only `timeout_seconds` can break it -- the error then names the file
    to delete rather than hanging forever.
    """
    _ensure_dir(base)
    lock_path = os.path.join(base, '.lock')
    token = uuid.uuid4().hex
    deadline = time.time() + timeout_seconds
    owned = False

    while True:
        # Ask "is it already done?" before "may I compute it?", so a run that
        # finishes while we are queued hands us its result instead of the lock.
        if wait_for is not None and wait_for():
            break

        # Created with its full payload or not at all. With a plain O_EXCL open
        # a kill between create and write left an *empty* lock, which no waiter
        # could attribute to a pid and so nobody reclaimed until the 12h timeout.
        if atomic_create_json(
            {'token': token, 'pid': os.getpid(), 'host': socket.gethostname(),
             'acquired_at': time.time()},
            lock_path,
        ):
            owned = True
            break

        try:
            with open(lock_path, 'r') as f:
                holder = json.load(f)
        except Exception:
            holder = {}

        same_host = holder.get('host') == socket.gethostname()
        holder_pid = holder.get('pid')
        if same_host and isinstance(holder_pid, int) and not _pid_alive(holder_pid):
            print(f"[IGLU][lock] Holder pid {holder_pid} is gone; reclaiming {lock_path}")
            try:
                # Re-read before unlinking so we never delete a lock some other
                # waiter has just legitimately taken.
                with open(lock_path, 'r') as f:
                    if json.load(f).get('token') == holder.get('token'):
                        os.unlink(lock_path)
            except Exception:
                pass
            continue

        if time.time() > deadline:
            raise TimeoutError(
                f"Timed out after {timeout_seconds / 3600:.1f}h waiting for the IGLU cache lock "
                f"{lock_path} (held by pid={holder_pid} host={holder.get('host')}). If that process "
                f"is definitely dead, delete the lock file and rerun."
            )

        print(f"[IGLU][lock] {base} is being computed by pid={holder_pid} "
              f"host={holder.get('host')}; waiting {poll_seconds:.0f}s")
        time.sleep(poll_seconds)

    try:
        yield owned
    finally:
        if owned:
            try:
                # Only remove a lock that is still ours: if it was reclaimed
                # from under us, the file now belongs to another run.
                with open(lock_path, 'r') as f:
                    still_ours = json.load(f).get('token') == token
                if still_ours:
                    os.unlink(lock_path)
                    _fsync_dir(base)
            except FileNotFoundError:
                pass
            except Exception:
                pass


def _save_cache(cache_dir: str, key: str, per_layer: Dict[str, Dict[str, torch.Tensor]], meta: Dict):
    base = os.path.join(cache_dir, key)
    _ensure_dir(base)
    _atomic_json_dump(meta, os.path.join(base, "meta.json"), indent=2)
    for lname, tensors in per_layer.items():
        _atomic_torch_save({k: v.detach().to(v.device) for k, v in tensors.items()}, os.path.join(base, f"{lname}.pt"))


def _load_cache(cache_dir: str, key: str) -> Optional[Tuple[Dict[str, Dict[str, torch.Tensor]], Dict]]:
    base = os.path.join(cache_dir, key)
    meta_path = os.path.join(base, "meta.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "r") as f:
        meta = json.load(f)
    per_layer: Dict[str, Dict[str, torch.Tensor]] = {}
    for fn in os.listdir(base):
        if fn.endswith(".pt"):
            lname = fn[:-3]
            per_layer[lname] = torch.load(os.path.join(base, fn), map_location="cuda")
    return per_layer, meta


def _find_compatible_grad_proj(
    cache_dir: Optional[str],
    grad_base_key: str,
    device: str = "cuda",
) -> Optional[Dict[str, torch.Tensor]]:
    """Search the cache directory for any run with matching grad_base_key and return gf_proj tensors.

    Supports both non-staged cache layout (layer .pt files at base) and staged layout (base/proj/*.pt).
    Returns mapping layer_name -> gf_proj tensor on the requested device, or None if not found.
    """
    if not cache_dir or not os.path.isdir(cache_dir):
        return None

    # Iterate subdirectories and check meta.json for grad_base_key match
    if not cache_dir or not os.path.isdir(cache_dir):
        return None

    try:
        for sub in os.listdir(cache_dir):
            base = os.path.join(cache_dir, sub)
            if not os.path.isdir(base):
                continue
            meta_path = os.path.join(base, "meta.json")
            if not os.path.exists(meta_path):
                continue
            try:
                with open(meta_path, "r") as f:
                    meta = json.load(f)
            except Exception:
                continue

            if meta.get("grad_base_key") != grad_base_key:
                continue

            # Prefer staged 'proj' directory if present, but only once that run
            # has actually finished writing it -- otherwise we would decompose a
            # partial or still-changing projection from a concurrent run.
            proj_dir = os.path.join(base, "proj")
            out: Dict[str, torch.Tensor] = {}
            if os.path.isdir(proj_dir) and not _stage_is_complete(base, 'proj'):
                print(f"[IGLU][cache] Skipping {base}: projections not marked complete.")
            elif os.path.isdir(proj_dir):
                for fn in os.listdir(proj_dir):
                    if not fn.endswith('.pt'):
                        continue
                    lname = fn[:-3]
                    payload = torch.load(os.path.join(proj_dir, fn), map_location=device)
                    if isinstance(payload, dict) and 'gf_proj' in payload:
                        t = payload['gf_proj']
                        if isinstance(t, torch.Tensor):
                            out[lname] = t.to(device)
                if out:
                    return out

            # Fallback: check base for layer files containing gf_proj
            found_any = False
            for fn in os.listdir(base):
                if not fn.endswith('.pt'):
                    continue
                lname = fn[:-3]
                payload = torch.load(os.path.join(base, fn), map_location=device)
                if isinstance(payload, dict) and 'gf_proj' in payload:
                    t = payload['gf_proj']
                    if isinstance(t, torch.Tensor):
                        out[lname] = t.to(device)
                        found_any = True
            if found_any:
                return out
    except Exception:
        return None
    return None

def _fast_dst_matrix(m, n, device='cuda', dtype=torch.float32):
    """
    generate m x n DST-I matrix
    """
    transpose = False
    if m < n:
        m, n = n, m
        transpose = True
        
    assert n <= m, "n must be smaller than m"
    
    k = torch.arange(n, device=device, dtype=dtype).unsqueeze(1)  # shape (n,1)
    i = torch.arange(m, device=device, dtype=dtype).unsqueeze(0)  # shape (1,m)
    
    dst_basis = torch.sin((i + 1) * (k + 1) * torch.pi / (m + 1))
    
    scale = torch.sqrt(torch.tensor(2 / (m + 1), device=device, dtype=dtype))
    
    dst_matrix = (scale * dst_basis).T

    if transpose:
        dst_matrix = dst_matrix.T
    
    return dst_matrix.to(device=device)

def _build_ab_for_layer(
    G: torch.Tensor,
    r_use: int,
    cfg: IgluConfig,
    weight_var: Optional[float] = None,
    device: str = 'cuda',
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build (A, B) for one layer from its projected gradient `G`.

    This is the single implementation shared by the cached-projection fast path
    and by stage 4 of the staged pipeline; the two used to carry ~400 duplicated
    lines that had drifted apart. Keeping the body in its own function also
    means every SVD intermediate is freed on return, so the caller only has to
    call `torch.cuda.empty_cache()` once per layer.

    `A` has shape (r_use, d_in) and `B` has shape (d_out, r_use), both in
    `G.dtype` and contiguous.
    """
    d_out, d_in = G.shape
    q = min(4 * r_use, min(G.shape))
    niter = 4

    if cfg.decomposition == 'eckart_young_scaled':
        U, S, V = torch.svd_lowrank(G.float(), q=q, niter=niter)
        U_r = U[:, :r_use]
        S_r = S[:r_use]
        V_r_rows = V[:, :r_use].T
        eps = 1e-12
        target = float(r_use) ** 0.5
        current = torch.linalg.norm(S_r)
        c = target / (current + eps)
        D = torch.diag((c * S_r).sqrt())
        B = U_r @ D
        A = D @ V_r_rows
    elif cfg.decomposition == 'eckart_young_scaled_2':
        # Low-rank SVD approximation: G ~ U @ diag(S) @ V^T, singular values
        # normalized by ||S_r|| before the square root.
        U, S, V = torch.svd_lowrank(G.float(), q=q, niter=niter)
        U_r = U[:, :r_use]
        S_r = S[:r_use]
        eps = 1e-12
        norm = torch.linalg.norm(S_r)
        S_n = S / (norm + eps)
        S_r = S_n[:r_use]
        D = torch.diag(S_r.sqrt())
        V_r_rows = V[:, :r_use].T
        B = U_r @ D
        A = D @ V_r_rows
    elif cfg.decomposition == 'eckart_young_no_scaling':
        U, S, V = torch.svd_lowrank(G.float(), q=q, niter=niter)
        U_r = U[:, :r_use]
        S_r = S[:r_use]
        V_r_rows = V[:, :r_use].T
        D = torch.diag(S_r.sqrt())
        B = U_r @ D
        A = D @ V_r_rows
    elif cfg.decomposition == 'right_singular_vectors':
        U, S, V = torch.svd_lowrank(G.float(), q=q, niter=niter)
        V_r_rows = V[:, :r_use].T
        B = torch.zeros((d_out, r_use), device=G.device, dtype=torch.float32)
        A = V_r_rows
    elif cfg.decomposition == 'right_singular_vectors_kaiming':
        U, S, V = torch.svd_lowrank(G.float(), q=q, niter=niter)
        V_r_rows = V[:, :r_use].T
        B = torch.zeros((d_out, r_use), device=G.device, dtype=torch.float32)
        A = V_r_rows
        eps = 1e-12
        var_A = float(torch.var(A).item()) if torch.var(A).item() != 0.0 else eps
        A = (math.sqrt(1 / (3 * d_in)) / math.sqrt(var_A)) * A
    elif cfg.decomposition == 'lora_ga':
        U, S, V = torch.svd_lowrank(G.float(), q=q, niter=niter)
        Vt = V.T
        B = U[:, :r_use]
        A = Vt[r_use: 2 * r_use, :]
        B = B * d_out ** 0.25 / cfg.gamma ** 0.5
        A = A * d_out ** 0.25 / cfg.gamma ** 0.5
    elif cfg.decomposition == 'lora_ga_loram_scale':
        U, S, V = torch.svd_lowrank(G.float(), q=q, niter=niter)
        U_r = U[:, :r_use]
        V_r_rows = V[:, :r_use].T
        recon = U_r @ V_r_rows
        eps = 1e-12
        var_recon = float(torch.var(recon).item()) if torch.var(recon).item() != 0.0 else eps
        if weight_var is None:
            raise AssertionError("variance of weights not avaiable for loram init")
        variance_ratio = float(weight_var) / (var_recon + eps)
        min_dim = max(2, min(d_out, d_in))
        r_val = max(2, r_use)
        rho = math.log(r_val, min_dim)
        beta = math.pow(max(rho * variance_ratio, eps), 1.0 / 4.0)
        B = U_r * beta
        A = V_r_rows * beta
        del recon
    elif cfg.decomposition == 'eckart_young_loram_scale':
        U, S, V = torch.svd_lowrank(G.float(), q=q, niter=niter)
        U_r = U[:, :r_use]
        S_r = S[:r_use]
        V_r_rows = V[:, :r_use].T
        D = torch.diag(S_r.sqrt())
        recon = U_r @ D @ V_r_rows
        eps = 1e-12
        var_recon = float(torch.var(recon).item()) if torch.var(recon).item() != 0.0 else eps
        if weight_var is None:
            raise AssertionError("variance of weights not avaiable for loram init")
        variance_ratio = float(weight_var) / (var_recon + eps)
        min_dim = max(2, min(d_out, d_in))
        r_val = max(2, r_use)
        rho = math.log(r_val, min_dim)
        beta = math.pow(max(rho * variance_ratio, eps), 1.0 / 4.0)
        B = U_r * beta
        A = V_r_rows * beta
        del recon
    elif cfg.decomposition == 'loram':
        A = _fast_dst_matrix(r_use, d_in, device, torch.float32)
        B = _fast_dst_matrix(d_out, r_use, device, torch.float32)
    else:
        raise ValueError(f"Unknown decomposition method: {cfg.decomposition}")

    # Universal post-scaling, decoupled from the decomposition name. Skipped
    # when the decomposition already encodes loram scaling.
    scale = getattr(cfg, 'scale', None)
    if scale == 'loram' and 'loram_scale' not in cfg.decomposition:
        eps = 1e-12
        if weight_var is None:
            raise ValueError("weight_var is needed to compute loram scale")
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
    elif scale == 'ours_low_variance':
        recon = B @ A
        eps = 1e-12
        var_recon = float(torch.var(recon).item()) if torch.var(recon).item() != 0.0 else eps
        factor = math.sqrt(1 / (3 * d_in)) / math.sqrt(var_recon)
        A = factor * A
        B = factor * B
        del recon
    elif scale == 'ours_high_variance':
        recon = B @ A
        eps = 1e-12
        var_recon = float(torch.var(recon).item()) if torch.var(recon).item() != 0.0 else eps
        factor = (1 / (3 * d_in) ** 0.25) / (var_recon ** 0.25)
        A = factor * A
        B = factor * B
        del recon

    A = A.to(G.dtype).contiguous()
    B = B.to(G.dtype).contiguous()
    return A, B


def compute_gradients_for_sets(
    model: nn.Module,
    tokenizer,
    forget_file: str,
    retain_file: Optional[str],
    max_len: int,
    per_device_batch_size: int,
    grad_accum_steps: int,
    max_batches: Optional[int],
    target_suffixes: List[str],
    cfg: Optional[IgluConfig] = None,
) -> Dict[str, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """Return per-target-layer grads: mapping layer_name -> (g_f, g_r).
    Gradients are accumulated and normalized by number of micro-steps.
    """
    model.train()

    modules = _target_linear_modules(model, target_suffixes)

    def _compute_loss_component_for_batch(batch, role: str):
        # role: 'forget' or 'retain'
        outputs = model(
            batch,
            labels=batch,
            attention_mask=torch.ones_like(batch, dtype=torch.bool),
            output_hidden_states=False,
        )
        loss_f = outputs.loss
        loss_type = cfg.loss_type if cfg is not None else "ga"
        outputs_ref = None
        if any(x in loss_type for x in ['npo', 'klf', 'klr']) and cfg is not None and cfg.ref_model is not None:
            with torch.no_grad():
                outputs_ref = cfg.ref_model(
                    batch,
                    labels=batch,
                    attention_mask=torch.ones_like(batch, dtype=torch.bool),
                    output_hidden_states=False,
                )

        if role == 'forget':
            if 'ga' in loss_type:
                return -loss_f
            if 'npo' in loss_type and 'simnpo' not in loss_type:
                if outputs_ref is None:
                    raise RuntimeError("ref_model required for npo/kl-based losses in IgluConfig")
                neg_log_ratio = outputs_ref.logits - outputs.logits
                beta = cfg.npo_beta if cfg is not None else 0.1
                return -F.logsigmoid(beta * neg_log_ratio).mean() * 2 / beta
            if 'simnpo' in loss_type:
                sim_beta = cfg.simnpo_beta if cfg is not None else 0.75
                gamma = 0.0
                neg_log_ratio = - outputs.logits - gamma
                return -F.logsigmoid(sim_beta * neg_log_ratio).mean() * 2 / sim_beta
            if 'klf' in loss_type:
                if outputs_ref is None:
                    raise RuntimeError("ref_model required for klf in IgluConfig")
                kl_f = F.kl_div(
                    input=outputs.logits,
                    target=outputs_ref.logits,
                    reduction='batchmean',
                    log_target=True,
                )
                return -kl_f
            raise NotImplementedError(f"Forget loss type not supported by IGLU init: {loss_type}")

        # retain
        if role == 'retain':
            if cfg is None:
                return torch.tensor(0.0, device=loss_f.device)
            if 'gdr' in cfg.loss_type:
                return (cfg.retain_loss_weight) * loss_f
            if 'klr' in cfg.loss_type:
                if outputs_ref is None:
                    raise RuntimeError("ref_model required for klr in IgluConfig")
                kl_r = F.kl_div(
                    input=outputs.logits,
                    target=outputs_ref.logits,
                    reduction='batchmean',
                    log_target=True,
                )
                return (cfg.retain_loss_weight) * kl_r
            return torch.tensor(0.0, device=loss_f.device)

    def run_one(file_path: str, role: str) -> Dict[str, torch.Tensor]:
        dl = _dataloader_from_file(file_path, tokenizer, max_len, per_device_batch_size)
        accum = max(1, grad_accum_steps)
        steps = 0     # groups folded into acc
        banked = 0    # micro-batches folded into acc
        pending = 0   # micro-batches backwarded but not yet folded in
        acc: Dict[str, torch.Tensor] = {n: torch.zeros_like(m.weight, dtype=m.weight.dtype, device=m.weight.device) for n, m in modules.items()}

        def bank():
            """Fold the live .grad buffers into acc.

            Called on every full group *and* once more for the trailing partial
            group. Without that last call a split shorter than `accum` never
            banks anything and the estimate comes back as exact zeros -- see
            the note on the identical loop in _compute_single_split_grads().
            """
            nonlocal steps, banked, pending
            if pending == 0:
                return
            for n, m in modules.items():
                if m.weight.grad is not None:
                    acc[n] = acc[n] + m.weight.grad.detach()
            model.zero_grad(set_to_none=True)
            banked += pending
            pending = 0
            steps += 1

        for batch in dl:
            batch = batch.to(next(model.parameters()).device) if isinstance(batch, torch.Tensor) else batch
            loss_component = _compute_loss_component_for_batch(batch, role)
            loss = loss_component / accum
            loss.backward()
            pending += 1

            if pending == accum:
                bank()
                if max_batches is not None and steps >= max_batches:
                    break
        bank()

        if banked == 0:
            raise RuntimeError(
                f"IGLU {role} gradient estimate consumed 0 batches from {file_path}. "
                f"The split is empty."
            )
        # Each backward divided its loss by `accum`, so acc holds sum(g)/accum.
        # Rescale to the mean gradient per micro-batch: that is what the caller
        # expects, and it weighs a partial trailing group correctly.
        for n in acc:
            acc[n] = acc[n] * (accum / banked)
        return acc

    g_f = run_one(forget_file, role='forget')
    g_r = run_one(retain_file, role='retain') if retain_file is not None else {n: None for n in modules.keys()}

    out: Dict[str, Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}
    for n in modules.keys():
        out[n] = (g_f[n], g_r[n] if n in g_r else None)
    return out


def conflict_and_project(
    grads: Dict[str, Tuple[torch.Tensor, Optional[torch.Tensor]]],
    mode: str = "per_layer",
    projection_mode: str = "only_if_conflict",
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Given grads, compute projection using unified formulation.
    Returns per-layer dicts with:
    - gf: original forget grad
    - gr: retain grad (zeros if None)
    - gf_proj: projected forget grad (gf + gamma*gr)
    - cos: cosine similarity between original gf and gr
    """
    out: Dict[str, Dict[str, torch.Tensor]] = {}

    if mode == "global":
        names = list(grads.keys())
        missing = [n for n in names if grads[n][1] is None]
        if missing:
            raise RuntimeError(f"Retain gradient missing for layers {missing} in global conflict mode.")
        pairs = [(grads[n][0], grads[n][1]) for n in names]
        if projection_mode == "none":
            projected = [gf for gf, _ in pairs]
        elif projection_mode == "sum":
            projected = [(gf.float() + gr.float()).to(gf.dtype) for gf, gr in pairs]
        else:
            projected = project_unified_global(pairs)
        for n, (gf, gr), gf_proj in zip(names, pairs, projected):
            out[n] = {"gf": gf, "gr": gr, "gf_proj": gf_proj, "cos": _cosine(gf.float(), gr.float())}
        return out

    # Per-layer mode
    for lname, (gf, gr) in grads.items():
        if gr is None:
            # zeros = torch.zeros_like(gf)
            # out[lname] = {"gf": gf, "gr": zeros, "gf_proj": gf, "cos": torch.tensor(1.0, device=gf.device)}
            # continue
            raise RuntimeError(f"Retain gradient missing for layer {lname} in per-layer conflict mode.")
        cos = _cosine(gf.float(), gr.float())
        # Unified projection zeroes negative dot; no-op otherwise.
        if projection_mode == "none":
            gf_proj = gf
        elif projection_mode == "sum":
            gf_proj = (gf.float() + gr.float()).to(gf.dtype)
        else:
            gf_proj = project_unified(gf, gr)
        out[lname] = {"gf": gf, "gr": gr, "gf_proj": gf_proj, "cos": cos}
    return out
 
def map_init_keys_to_peft_modules(peft_model: nn.Module, init_keys: Iterable[str]) -> Dict[str, str]:
    """Map init keys (backbone module paths) to PEFT LoRA module names.

    Init keys are produced by `_target_linear_modules()` on the *unwrapped*
    backbone, e.g. ``model.layers.0.self_attn.q_proj``. Once PEFT wraps the
    model, `named_modules()` prefixes every name, e.g.
    ``base_model.model.model.layers.0.self_attn.q_proj``. Matching is therefore
    done by substring containment, mirroring
    `reference-iglu/src/model/iglu/peft_apply.py::map_iglu_keys_to_peft_modules`.

    The mapping is required to be injective: each init key must match exactly
    one LoRA module, and no two init keys may claim the same module. Anything
    else is a hard error -- silently skipping layers would leave LoRA at its
    default kaiming-A / zero-B init.
    """
    init_keys = list(init_keys)
    matches: Dict[str, List[str]] = {k: [] for k in init_keys}

    for name, mod in peft_model.named_modules():
        if not isinstance(mod, LoraLayer):
            continue
        for k in init_keys:
            if k in name:
                matches[k].append(name)

    unmatched = [k for k, v in matches.items() if not v]
    if unmatched:
        raise RuntimeError(
            f"No PEFT LoRA module found for {len(unmatched)} init key(s); "
            f"first few: {unmatched[:5]}. Check that PEFT is enabled and that "
            f"target_modules cover the layers the init was computed for."
        )

    ambiguous = {k: v for k, v in matches.items() if len(v) > 1}
    if ambiguous:
        raise RuntimeError(
            f"Init key(s) matched multiple PEFT LoRA modules (mapping must be "
            f"injective): { {k: v for k, v in list(ambiguous.items())[:5]} }"
        )

    init_to_peft: Dict[str, str] = {k: v[0] for k, v in matches.items()}

    reverse: Dict[str, List[str]] = {}
    for k, name in init_to_peft.items():
        reverse.setdefault(name, []).append(k)
    collisions = {name: ks for name, ks in reverse.items() if len(ks) > 1}
    if collisions:
        raise RuntimeError(
            f"Multiple init keys map to the same PEFT LoRA module (mapping must "
            f"be injective): { {n: ks for n, ks in list(collisions.items())[:5]} }"
        )

    return init_to_peft


def _adapter_key(mod: nn.Module) -> str:
    """Resolve the single active adapter name of a PEFT LoRA module."""
    adapter = getattr(mod, "active_adapter", None)
    if adapter is None:
        keys = list(mod.lora_A.keys())
        if not keys:
            raise RuntimeError("PEFT LoRA module has no adapters in lora_A")
        return keys[0]
    if isinstance(adapter, (list, tuple)):
        if len(adapter) != 1:
            raise ValueError(f"Expected a single adapter name, got: {adapter}")
        return adapter[0]
    return adapter


# Decompositions whose B is identically zero, so `scaling * B @ A` is exactly
# the zero matrix and absorbing it into the backbone is a no-op.
ZERO_B_DECOMPOSITIONS = {
    "right_singular_vectors",
    "right_singular_vectors_kaiming",
    "right_svd_kaiming_random_basis",
}


def _get_base_weight(mod: nn.Module, lname: str) -> torch.nn.Parameter:
    """Return the frozen backbone weight of a PEFT LoRA module."""
    base_layer = None
    if hasattr(mod, "get_base_layer"):
        try:
            base_layer = mod.get_base_layer()
        except Exception as e:
            raise RuntimeError(f"Failed to get base layer for LoRA module {lname}: {e}")
    if base_layer is None:
        base_layer = getattr(mod, "base_layer", None)
    if base_layer is None:
        raise RuntimeError(f"LoRA module {lname} exposes no base layer to absorb into")

    w = getattr(base_layer, "weight", None)
    if not isinstance(w, torch.nn.Parameter):
        raise RuntimeError(f"Base layer of {lname} has no weight Parameter to absorb into")

    # bitsandbytes stores Int8Params/Params4bit whose `.data` holds quantized
    # bytes plus separate scales; subtracting a dense fp32 offset from it would
    # silently corrupt the backbone (nf4 does not even keep the 2-D shape).
    if w.__class__.__module__.startswith("bitsandbytes") or not w.dtype.is_floating_point:
        raise RuntimeError(
            f"Cannot absorb the LoRA init into a quantized backbone (layer {lname}, "
            f"weight type {type(w).__name__}, dtype {w.dtype}). A non-zero LoRA init "
            f"is only function-preserving if `scaling * B @ A` is subtracted from the "
            f"frozen weight, so run with backbone_quantization='bf16', or pass "
            f"absorb_init=False if you deliberately want the init to perturb the model."
        )
    return w


def apply_lora_init(
    peft_model: nn.Module,
    inits: Dict[str, Dict[str, torch.Tensor]],
    lora_alpha: float,
    r: int,
    eta: float,
    decomposition: Optional[str] = None,
    absorb_init: bool = True,
) -> int:
    """Write A/B into PEFT LoRA layers. Returns the number of layers written.

    PEFT computes `W x + scaling * B A x` with `scaling = lora_alpha / r`, so a
    non-zero (A, B) init changes the model's function at step 0. LoRA-GA / PiSSA
    style inits are only meant to change the *gradient geometry*, so the offset
    is absorbed into the frozen backbone (`W <- W - scaling * B A`) and the model
    starts out functionally identical to the target model. Without this the run
    starts from a badly damaged backbone: with `decomposition='lora_ga'` and
    `scale='loram'` the offset has ~18% of the backbone's weight std on every
    linear layer, which pushes cross-entropy to ~8-9 nats before a single step.

    Set `absorb_init=False` only if a perturbed starting point is the intent.
    """
    init_to_peft = map_init_keys_to_peft_modules(peft_model, inits.keys())
    named_modules = dict(peft_model.named_modules())

    scaling = float(lora_alpha) / float(r)
    absorb = absorb_init and decomposition not in ZERO_B_DECOMPOSITIONS
    if absorb_init and not absorb:
        print(f"[IGLU] decomposition='{decomposition}' has B=0; absorption is a no-op, skipping")

    num_written = 0
    num_absorbed = 0
    max_recon_err = 0.0        # max |(W_frozen + scaling*B@A) - W_orig|, relative
    max_delta_ratio = 0.0      # max std(scaling*B@A) / std(W_orig)
    for lname, ab in inits.items():
        mod = named_modules[init_to_peft[lname]]
        adapter_key = _adapter_key(mod)

        A_init = ab["A_init"]
        B_init = ab["B_init"]

        # Shapes: A: [r, in_features]; B: [out_features, r]
        A_tgt = mod.lora_A[adapter_key].weight
        B_tgt = mod.lora_B[adapter_key].weight

        if A_tgt.shape != A_init.shape or B_tgt.shape != B_init.shape:
            raise RuntimeError(
                f"Shape mismatch when applying LoRA init to layer {lname} "
                f"(PEFT module {init_to_peft[lname]}): "
                f"A_tgt.shape={A_tgt.shape}, A_init.shape={A_init.shape}, "
                f"B_tgt.shape={B_tgt.shape}, B_init.shape={B_init.shape}"
            )

        with torch.no_grad():
            A_tgt.copy_(A_init.to(device=A_tgt.device, dtype=A_tgt.dtype))
            B_tgt.copy_(B_init.to(device=B_tgt.device, dtype=B_tgt.dtype))

            if absorb:
                w = _get_base_weight(mod, lname)
                # Build the offset from the *stored* A/B (post dtype cast), since
                # that is what the forward pass will add back.
                offset32 = (B_tgt.to(torch.float32) @ A_tgt.to(torch.float32)) * scaling
                orig32 = w.data.to(torch.float32)
                if orig32.data_ptr() == w.data.data_ptr():
                    # `.to()` is a no-op on an already-fp32 backbone, so `orig32`
                    # would alias the weight and be clobbered by the copy_ below.
                    orig32 = orig32.clone()
                w.data.copy_((orig32 - offset32).to(w.dtype))

                # Real round-trip check: the backbone is stored in bf16, so the
                # subtraction is not exactly invertible. Measure what survives.
                recon_err = float(
                    (w.data.to(torch.float32) + offset32 - orig32).abs().max()
                )
                denom = float(orig32.abs().max()) + 1e-12
                max_recon_err = max(max_recon_err, recon_err / denom)
                max_delta_ratio = max(
                    max_delta_ratio,
                    float(offset32.std()) / (float(orig32.std()) + 1e-12),
                )

                del offset32, orig32
                num_absorbed += 1

        num_written += 1

    print(f"[IGLU] Applied A/B to {num_written} LoRA modules")
    if num_absorbed:
        print(
            f"[IGLU] Absorbed scaling={scaling:g} * B@A into {num_absorbed} backbone "
            f"weights; max std(dW)/std(W)={max_delta_ratio:.3f}, "
            f"max relative reconstruction error={max_recon_err:.2e}"
        )
        if max_recon_err > 1e-2:
            print(
                f"[IGLU] WARNING: absorption lost {max_recon_err:.1%} of the weight "
                f"scale to rounding; the model is not function-preserving at step 0."
            )
    elif absorb_init and num_written:
        print("[IGLU] WARNING: init applied WITHOUT absorption; the model is perturbed at step 0")
    return num_written

# ========================= STAGED PIPELINE (Memory-Reduced) ========================= #

def _save_stage_tensor(base: str, stage: str, lname: str, payload: Dict[str, torch.Tensor]):
    stage_dir = os.path.join(base, stage)
    _ensure_dir(stage_dir)
    _atomic_torch_save({k: v.detach().to(v.device) for k, v in payload.items()}, os.path.join(stage_dir, f"{lname}.pt"))


def _iter_layer_files(base: str, stage: str) -> Iterable[Tuple[str, str]]:
    stage_dir = os.path.join(base, stage)
    if not os.path.isdir(stage_dir):
        return []
    for fn in os.listdir(stage_dir):
        if fn.endswith('.pt'):
            lname = fn[:-3]
            yield lname, os.path.join(stage_dir, fn)


def _load_weight_var(base: str, lname: str, device: Optional[str] = None) -> Optional[float]:
    """Load the cached backbone weight variance for a layer, or None if absent."""
    weight_path = os.path.join(base, 'weights', f"{lname}.pt")
    if not os.path.exists(weight_path):
        return None
    try:
        wobj = _load_layer_tensor(weight_path, device)
    except Exception:
        raise ValueError(f"Could not load weight variance for layer {lname} during staged IGLU init.")
    if 'weight_var' not in wobj:
        return None
    wv = wobj['weight_var']
    return float(wv.item()) if isinstance(wv, torch.Tensor) else float(wv)


def _load_layer_tensor(path: str, device: Optional[str] = None) -> Dict[str, torch.Tensor]:
    if device is None:
        device = 'cuda'
    obj = torch.load(path, map_location=device)
    # ensure tensors are on GPU (no CPU offload lingering)
    for k, v in obj.items():
        if isinstance(v, torch.Tensor) and not v.is_cuda:
            obj[k] = v.to(device)
    return obj


def _load_inits_dir(base: str, device: Optional[str] = None) -> Dict[str, Dict[str, torch.Tensor]]:
    """Read every A_init/B_init pair out of `base/inits`."""
    inits: Dict[str, Dict[str, torch.Tensor]] = {}
    for lname, path in _iter_layer_files(base, 'inits'):
        payload = _load_layer_tensor(path, device)
        if 'A_init' in payload and 'B_init' in payload:
            inits[lname] = {'A_init': payload['A_init'], 'B_init': payload['B_init']}
    return inits


@contextlib.contextmanager
def _grad_estimation_mode(model: nn.Module, target_suffixes: List[str]):
    """Trim GPU memory for the gradient-estimation stages, then restore.

    Two savings, both undone on exit so the caller gets its model back
    untouched (it is the same object that later gets LoRA-wrapped):

    * Only the targeted linear weights need a gradient. Freezing everything
      else (embeddings, lm_head, norms) drops their .grad buffers.
    * Activation checkpointing, since a full 2048-token forward/backward over a
      7B backbone is otherwise held in full. HF only *applies* checkpointing
      when `self.gradient_checkpointing and self.training`, and from_pretrained
      hands the model back in eval mode, so the model is switched to train mode
      here as well. Without that the flag is set but silently ignored, and the
      npo/klr estimation (two resident backbones + full-weight grads) OOMs a
      49 GB card. Llama has no dropout (attention_dropout=0.0), so train mode
      changes nothing numerically.
    """
    modules = _target_linear_modules(model, target_suffixes)
    keep = {m.weight for m in modules.values()}
    saved = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in saved:
        p.requires_grad_(p in keep)

    was_ckpt = getattr(model, 'is_gradient_checkpointing', False)
    was_training = model.training
    prev_use_cache = getattr(model.config, 'use_cache', None)
    if not was_ckpt and hasattr(model, 'gradient_checkpointing_enable'):
        # use_reentrant=False so checkpointing still works for segments whose
        # inputs (frozen embedding outputs) do not require grad.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if prev_use_cache is not None:
            model.config.use_cache = False
    model.train()
    try:
        yield
    finally:
        model.train(was_training)
        if not was_ckpt and hasattr(model, 'gradient_checkpointing_disable'):
            model.gradient_checkpointing_disable()
            if prev_use_cache is not None:
                model.config.use_cache = prev_use_cache
        for p, flag in saved:
            p.requires_grad_(flag)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()


def _compute_single_split_grads(
    model: nn.Module,
    file_path: str,
    tokenizer,
    max_len: int,
    per_device_batch_size: int,
    grad_accum_steps: int,
    max_batches: Optional[int],
    target_suffixes: List[str],
    cfg: Optional[IgluConfig] = None,
    role: str = 'forget',
) -> Dict[str, torch.Tensor]:
    modules = _target_linear_modules(model, target_suffixes)
    dl = _dataloader_from_file(file_path, tokenizer, max_len, per_device_batch_size)
    accum = max(1, grad_accum_steps)
    steps = 0     # groups folded into acc
    banked = 0    # micro-batches folded into acc
    pending = 0   # micro-batches backwarded but not yet folded in
    # Accumulate on CPU: this buffer mirrors every targeted weight (~12 GiB in
    # bf16 for a 7B backbone) and is only ever written out to disk, so keeping
    # it on the GPU alongside the weights and their .grad is what pushes the
    # gradient-estimation stages over the card.
    acc: Dict[str, torch.Tensor] = {n: torch.zeros_like(m.weight, dtype=m.weight.dtype, device='cpu') for n, m in modules.items()}

    def _loss_component(batch):
        outputs = model(batch, labels=batch, attention_mask=torch.ones_like(batch, dtype=torch.bool), output_hidden_states=False)
        loss_f = outputs.loss
        if cfg is None:
            return loss_f
        loss_type = cfg.loss_type
        outputs_ref = None
        if any(x in loss_type for x in ['npo', 'klf', 'klr']) and cfg.ref_model is not None:
            with torch.no_grad():
                outputs_ref = cfg.ref_model(batch, labels=batch, attention_mask=torch.ones_like(batch, dtype=torch.bool), output_hidden_states=False)

        if role == 'forget':
            if 'ga' in loss_type:
                return -loss_f
            if 'npo' in loss_type and 'simnpo' not in loss_type:
                if outputs_ref is None:
                    raise RuntimeError("ref_model required for npo/kl-based losses in IgluConfig")
                neg_log_ratio = outputs_ref.logits - outputs.logits
                beta = cfg.npo_beta
                return -F.logsigmoid(beta * neg_log_ratio).mean() * 2 / beta
            if 'simnpo' in loss_type:
                sim_beta = cfg.simnpo_beta
                # Mirrors IterativeUnlearner.compute_loss: SimNPO's forget term
                # uses the length-normalized NLL (a scalar), not raw logits.
                neg_log_ratio = loss_f
                return -F.logsigmoid(sim_beta * neg_log_ratio).mean() * 2 / sim_beta
            if 'klf' in loss_type:
                if outputs_ref is None:
                    raise RuntimeError("ref_model required for klf in IgluConfig")
                kl_f = F.kl_div(input=outputs.logits, target=outputs_ref.logits, reduction='batchmean', log_target=True)
                return -kl_f
            raise NotImplementedError(f"Forget loss type not supported by IGLU init: {loss_type}")

        # retain
        if role == 'retain':
            if 'gdr' in loss_type:
                return (cfg.retain_loss_weight) * loss_f
            if 'klr' in loss_type:
                if outputs_ref is None:
                    raise RuntimeError("ref_model required for klr in IgluConfig")
                kl_r = F.kl_div(input=outputs.logits, target=outputs_ref.logits, reduction='batchmean', log_target=True)
                return (cfg.retain_loss_weight) * kl_r
            return torch.tensor(0.0, device=loss_f.device)

    def bank():
        """Fold the live .grad buffers into acc, then clear them.

        Called on every full accumulation group *and* once more after the loop
        for the trailing partial group. That last call is load-bearing: with
        `grad_accum_steps` larger than the split (MUSE-Books retain1 is 105
        micro-batches at max_len=2048, against grad_accum_steps=128) the modulo
        test below never fires, so nothing is ever banked and the estimate
        comes back as *exact zeros* -- which then makes the IGLU projection a
        silent no-op rather than an error.
        """
        nonlocal steps, banked, pending
        if pending == 0:
            return
        for n, m in modules.items():
            if m.weight.grad is not None:
                acc[n] += m.weight.grad.detach().to('cpu')
        model.zero_grad(set_to_none=True)
        banked += pending
        pending = 0
        steps += 1
        torch.cuda.empty_cache()

    for batch in dl:
        batch = batch.to(next(model.parameters()).device) if isinstance(batch, torch.Tensor) else batch
        loss_component = _loss_component(batch)
        loss = loss_component / accum
        loss.backward()
        pending += 1
        if pending == accum:
            bank()
            if max_batches is not None and steps >= max_batches:
                break
    bank()

    if banked == 0:
        raise RuntimeError(
            f"IGLU {role} gradient estimate consumed 0 batches from {file_path}. "
            f"The split is empty."
        )
    # Each backward divided its loss by `accum`, so acc holds sum(g)/accum.
    # Rescale to the mean gradient per micro-batch, which is what every caller
    # assumes and what weighs a partial trailing group correctly.
    for n in acc:
        acc[n] = acc[n] * (accum / banked)
    print(
        f"[IGLU] {role} gradient: {banked} micro-batches over {steps} accumulation "
        f"group(s) from {os.path.basename(file_path)}"
    )
    return acc


def run_iglu_initialization_staged(
    init_model: nn.Module,
    tokenizer,
    forget_file: str,
    retain_file: Optional[str],
    max_len: int,
    per_device_batch_size: int,
    target_suffixes: List[str],
    cfg: IgluConfig,
    model_id: str,
    tokenizer_id: str,
    device: str = 'cuda',
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Compute (or reuse) the IGLU A/B inits for `cfg`, one writer at a time.

    Thin entry point around the staged pipeline: resolve the cache directory,
    return a *completed* cache as-is, and otherwise take the directory lock so
    that two runs of the same config queue up instead of interleaving their
    writes. Runs of *different* configs no longer meet here at all -- the key
    now covers projection and loss settings -- so this lock is for genuine
    duplicates, which wait and then reuse rather than recompute.
    """
    key = make_iglu_cache_key(
        cfg,
        model_id=model_id,
        tokenizer_id=tokenizer_id,
        forget_file=forget_file,
        retain_file=retain_file,
        max_len=max_len,
        target_suffixes=target_suffixes,
    )
    base = os.path.join(cfg.cache_dir if cfg.cache_dir else '.', key)
    _ensure_dir(base)
    print(base)

    def _inits_ready() -> bool:
        return (not cfg.force_recompute) and _stage_is_complete(base, 'inits')

    if _inits_ready():
        print(f"[IGLU][cache] Complete inits found for key {key}; loading.")
        return _load_inits_dir(base, device)

    with _cache_dir_lock(base, wait_for=_inits_ready) as owned:
        if not owned:
            print(f"[IGLU][cache] Another run finished key {key} while we waited; loading its inits.")
            return _load_inits_dir(base, device)
        # Re-check under the lock: the previous holder may have just finished.
        if _inits_ready():
            print(f"[IGLU][cache] Complete inits found for key {key} after acquiring lock; loading.")
            return _load_inits_dir(base, device)
        return _run_iglu_initialization_staged_locked(
            init_model=init_model,
            tokenizer=tokenizer,
            forget_file=forget_file,
            retain_file=retain_file,
            max_len=max_len,
            per_device_batch_size=per_device_batch_size,
            target_suffixes=target_suffixes,
            cfg=cfg,
            model_id=model_id,
            tokenizer_id=tokenizer_id,
            device=device,
            key=key,
            base=base,
        )


def _run_iglu_initialization_staged_locked(
    init_model: nn.Module,
    tokenizer,
    forget_file: str,
    retain_file: Optional[str],
    max_len: int,
    per_device_batch_size: int,
    target_suffixes: List[str],
    cfg: IgluConfig,
    model_id: str,
    tokenizer_id: str,
    device: str,
    key: str,
    base: str,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Staged memory-reduced pipeline:
    1. Compute retain gradients -> save to cache (stage 'retain/')
    2. Free retain grads from memory.
    3. Compute forget gradients -> save (stage 'forget/')
    4. Free forget grads and model (delete model) to reduce peak.
    5. Load gradients layer-by-layer, compute projection, save gf_proj (stage 'proj/') freeing layer grads immediately.
       Global conflict mode handled streaming.
    6. Load projections layer-by-layer, run SVD, save A_init/B_init (stage 'inits/').
    7. Return in-memory dictionary of A_init/B_init (loaded after writing; relatively small vs gradients).

    Heavy tensors are only ever resident per stage; no CPU offload (only saved to disk).

    Called only by run_iglu_initialization_staged(), which owns `base`'s lock
    for the duration -- nothing here may assume it is safe to run concurrently
    against the same `base`.
    """
    grad_base_key = _make_grad_base_key(
        model_id=model_id,
        forget_path=forget_file,
        retain_path=retain_file,
        tokenizer_id=tokenizer_id,
        max_len=max_len,
        grad_accum_steps=cfg.grad_accum_steps,
        max_batches=cfg.max_batches,
        target_suffixes=target_suffixes,
        conflict_mode=cfg.conflict_mode,
        projection_mode=cfg.projection_mode,
        loss_type=cfg.loss_type,
        retain_loss_weight=cfg.retain_loss_weight,
        simnpo_beta=cfg.simnpo_beta,
        npo_beta=cfg.npo_beta,
    )
    # Map of module name -> module for saving weights in staged pipeline
    modules_map = _target_linear_modules(init_model, target_suffixes)


    for lname, mod in modules_map.items():
        # base_layer = modules_map[lname]
        # orig_shape = base_layer.weight.data.reshape(base_layer.weight.data.shape).shape
        # W = base_layer.weight.data.reshape(orig_shape).to(torch.float32)
        try:
            var_val = mod.weight.data.to(torch.float32).var()
            _save_stage_tensor(base, 'weights', lname, {'weight_var': var_val})
        except Exception:
            # best-effort: skip if something goes wrong saving weight variance
            raise ValueError(f"Could not compute or save weight variance for layer {lname} during staged IGLU init.")

    # Meta file
    meta = {
        'key': key,
        'grad_base_key': grad_base_key,
        'model_id': model_id,
        'tokenizer_id': tokenizer_id,
        'max_len': max_len,
        "loss_type": cfg.loss_type,
        "forget": forget_file,
        "retain": None if retain_file is None else retain_file,
        "retain_loss_weight": cfg.retain_loss_weight,
        "simnpo_beta": cfg.simnpo_beta,
        "npo_beta": cfg.npo_beta,
        'params': {
            'r': cfg.r,
            'eta': cfg.eta,
            'gamma': cfg.gamma,
            'grad_accum_steps': cfg.grad_accum_steps,
            "projection_mode": cfg.projection_mode,
            "decomposition": cfg.decomposition,
            "i_type": cfg.i_type,
            "i_scaler": cfg.i_scaler,
            "scale": cfg.scale,
            'conflict_mode': cfg.conflict_mode,
            'projection_mode': cfg.projection_mode,
            'staged': True,
        },
        'stages': {}
    }
    _atomic_json_dump(meta, os.path.join(base, 'meta.json'), indent=2)

    # Fast path: if importance-driven init requested, compute importances in-process via LoRA grads
    if cfg.i_type is not None:
        print("Computing importance-driven initialization")
        # compute importances by temporarily wrapping the model with LoRA and accumulating grads
        def _compute_importances_staged(model_for_init: nn.Module):
            target_modules = list({n.split('.')[-1] for n in modules_map.keys()})
            peft_cfg = LoraConfig(r=cfg.r, lora_alpha=1.0, target_modules=target_modules, lora_dropout=0.0, bias='none', task_type='CAUSAL_LM')
            peft_model = get_peft_model(model_for_init, peft_cfg)
            peft_model.to(device)

            grad_f = {}
            grad_r = {}
            square_grad_f = {}
            square_grad_r = {}
            for n, p in peft_model.named_parameters():
                if 'lora' in n:
                    grad_f[n] = torch.zeros_like(p.detach(), device=device)
                    grad_r[n] = torch.zeros_like(p.detach(), device=device)
                    square_grad_f[n] = torch.zeros_like(p.detach(), device=device)
                    square_grad_r[n] = torch.zeros_like(p.detach(), device=device)

            f_cnt = 0
            r_cnt = 0

            dl_f = _dataloader_from_file(forget_file, tokenizer, max_len, per_device_batch_size)
            dl_r = _dataloader_from_file(retain_file, tokenizer, max_len, per_device_batch_size) if retain_file is not None else None

            def _loss_component(batch, role: str):
                outputs = peft_model(batch, labels=batch, attention_mask=torch.ones_like(batch, dtype=torch.bool))
                loss_f = outputs.loss
                loss_type = cfg.loss_type
                outputs_ref = None
                if any(x in loss_type for x in ['npo', 'klf', 'klr']) and cfg.ref_model is not None:
                    with torch.no_grad():
                        outputs_ref = cfg.ref_model(batch, labels=batch, attention_mask=torch.ones_like(batch, dtype=torch.bool))
                if role == 'forget':
                    if 'ga' in loss_type:
                        return -loss_f
                    if 'npo' in loss_type and 'simnpo' not in loss_type:
                        if outputs_ref is None:
                            raise RuntimeError("ref_model required for npo/kl-based losses in IgluConfig")
                        neg_log_ratio = outputs_ref.logits - outputs.logits
                        beta = cfg.npo_beta
                        return -F.logsigmoid(beta * neg_log_ratio).mean() * 2 / beta
                    if 'simnpo' in loss_type:
                        sim_beta = cfg.simnpo_beta
                        neg_log_ratio = - outputs.logits
                        return -F.logsigmoid(sim_beta * neg_log_ratio).mean() * 2 / sim_beta
                    if 'klf' in loss_type:
                        if outputs_ref is None:
                            raise RuntimeError("ref_model required for klf in IgluConfig")
                        kl_f = F.kl_div(input=outputs.logits, target=outputs_ref.logits, reduction='batchmean', log_target=True)
                        return -kl_f
                    raise NotImplementedError(f"Forget loss type not supported by IGLU init: {loss_type}")
                else:
                    if 'gdr' in cfg.loss_type:
                        return (cfg.retain_loss_weight) * loss_f
                    if 'klr' in cfg.loss_type:
                        if outputs_ref is None:
                            raise RuntimeError("ref_model required for klr in IgluConfig")
                        kl_r = F.kl_div(input=outputs.logits, target=outputs_ref.logits, reduction='batchmean', log_target=True)
                        return (cfg.retain_loss_weight) * kl_r
                    return torch.tensor(0.0, device=loss_f.device)

            # accumulate forget
            peft_model.train()
            for step, batch in enumerate(dl_f):
                batch = batch.to(device)
                loss_component = _loss_component(batch, 'forget')
                loss = loss_component / max(1, cfg.grad_accum_steps)
                loss.backward()
                try:
                    cnt = int(torch.sum(batch != tokenizer.pad_token_id).item())
                except Exception:
                    cnt = int(batch.numel())
                for n, p in peft_model.named_parameters():
                    if 'lora' in n and p.grad is not None:
                        g = p.grad.detach().to(device)
                        grad_f[n] += g * cnt
                        square_grad_f[n] += (g * g) * cnt
                        p.grad = None
                f_cnt += cnt
                if cfg.max_batches is not None and step + 1 >= cfg.max_batches:
                    break

            # accumulate retain
            if dl_r is not None:
                for step, batch in enumerate(dl_r):
                    batch = batch.to(device)
                    loss_component = _loss_component(batch, 'retain')
                    loss = loss_component / max(1, cfg.grad_accum_steps)
                    loss.backward()
                    try:
                        cnt = int(torch.sum(batch != tokenizer.pad_token_id).item())
                    except Exception:
                        cnt = int(batch.numel())
                    for n, p in peft_model.named_parameters():
                        if 'lora' in n and p.grad is not None:
                            g = p.grad.detach().to(device)
                            grad_r[n] += g * cnt
                            square_grad_r[n] += (g * g) * cnt
                            p.grad = None
                    r_cnt += cnt
                    if cfg.max_batches is not None and step + 1 >= cfg.max_batches:
                        break

            importance_f = {}
            importance_r = {}
            for n in grad_f.keys():
                gf = grad_f[n]
                sqf = square_grad_f[n]
                importance_f[n] = torch.clamp((sqf / max(1, f_cnt)) - (gf / max(1, f_cnt)).pow(2), min=0)
            for n in grad_r.keys():
                gr = grad_r[n]
                sgr = square_grad_r[n]
                importance_r[n] = torch.clamp((sgr / max(1, r_cnt)) - (gr / max(1, r_cnt)).pow(2), min=0)

            return {'f_cnt': f_cnt, 'r_cnt': r_cnt, 'importance_f': importance_f, 'importance_r': importance_r}

        imp_file = _compute_importances_staged(init_model)
        f_cnt = imp_file.get('f_cnt')
        r_cnt = imp_file.get('r_cnt')
        importance_f = imp_file.get('importance_f')
        importance_r = imp_file.get('importance_r')

        importances = {}
        if cfg.i_type == 'fila':
            for n in importance_f.keys():
                if n not in importance_r:
                    continue
                imp_f = importance_f[n]
                imp_r = importance_r[n]
                denom = 1e-5 + (imp_r / (r_cnt if r_cnt is not None else 1))
                importances[n] = (imp_f / (f_cnt if f_cnt is not None else 1)) / denom
        elif cfg.i_type == 'vila':
            for n in importance_f.keys():
                if 'lora_B' in n:
                    continue
                lora_A = n
                lora_B = n.replace('.lora_A', '.lora_B')
                if lora_B not in importance_f or lora_B not in importance_r:
                    continue
                try:
                    importance_f_BA = importance_f[lora_B].to(device) @ importance_f[lora_A].to(device)
                    importance_r_BA = importance_r[lora_B].to(device) @ importance_r[lora_A].to(device)
                except Exception:
                    importance_f_BA = (importance_f[lora_B].to(device) * importance_f[lora_A].to(device)).sum(dim=0, keepdim=True)
                    importance_r_BA = (importance_r[lora_B].to(device) * importance_r[lora_A].to(device)).sum(dim=0, keepdim=True)
                name = n.replace('module.', '').replace('.lora_A.default.weight', '').replace('.lora_A.weight', '')
                importances[name] = (importance_f_BA / (f_cnt if f_cnt is not None else 1)) / (1e-5 + (importance_r_BA / (r_cnt if r_cnt is not None else 1)))
        else:
            raise ValueError(f"Unknown i_type: {cfg.i_type}")

        # Build inits from importances and save to staged inits
        inits: Dict[str, Dict[str, torch.Tensor]] = {}
        for lname, mod in modules_map.items():
            matched_key = None
            for ik in importances.keys():
                if lname.endswith(ik) or ik in lname:
                    matched_key = ik
                    break
            if matched_key is None:
                short = lname.split('.')[-1]
                for ik in importances.keys():
                    if ik.endswith(short) or short in ik:
                        matched_key = ik
                        break
            if matched_key is None:
                continue
            importance = importances[matched_key]
            base_layer = modules_map[lname]
            orig_shape = base_layer.weight.data.reshape(base_layer.weight.data.shape).shape
            W = base_layer.weight.data.reshape(orig_shape).to(torch.float32)
            try:
                imp = importance.to(W.device).to(torch.float32)
            except Exception:
                imp = importance.float()
                imp = imp.to(W.device)
            if imp.ndim == 1:
                row_importance = imp.abs().to(W.device)
            else:
                row_importance = imp.sum(dim=1).sqrt().to(W.device)
            try:
                U, S, V = torch.svd_lowrank(row_importance[:, None] * W, q=min(4 * cfg.r, min(W.shape)), niter=4)
            except Exception:
                U, S, V = torch.svd_lowrank((row_importance[:, None] * W).float(), q=min(4 * cfg.r, min(W.shape)), niter=4)
            if cfg.i_scaler == "loram":
                
                new_lora_A = (V * torch.sqrt(S)).t()
                new_lora_B = (1.0 / (row_importance + 1e-5))[:, None] * (U * torch.sqrt(S))
                # compute variance ratio using provided weight when possible
                recon = new_lora_B @ new_lora_A
                eps = 1e-12
                var_recon = float(torch.var(recon).item()) if torch.var(recon).item() != 0.0 else eps
                # Always initialize weight_var to None before use
                weight_var = W.data.var()
                variance_ratio = weight_var / (var_recon + eps)
                min_dim = max(2, min(W.shape))
                r_val = max(2, cfg.r)
                rho = math.log(r_val, min_dim)
                beta = math.pow(max(rho * variance_ratio, eps), 1.0 / 4.0)
                new_lora_A = (new_lora_A * beta)
                new_lora_B = (new_lora_B * beta)
                del recon
            else:
                new_lora_A = (V * torch.sqrt(S)).t()
                new_lora_B = (1.0 / (row_importance + 1e-5))[:, None] * (U * torch.sqrt(S))

            A = new_lora_A.to(mod.weight.dtype).contiguous()
            B = new_lora_B.to(mod.weight.dtype).contiguous()
            _save_stage_tensor(base, 'inits', lname, {'A_init': A, 'B_init': B})
            inits[lname] = {'A_init': A, 'B_init': B}
        if inits:
            _mark_stage_done(base, 'inits', len(inits))
            return inits
    
    print("Computing gradient approximation based initialization")
    # Fast-path: try to reuse projections from a compatible prior run (same grads/projections)
    if cfg.cache_dir and not cfg.force_recompute:
        proj_from_other = _find_compatible_grad_proj(cfg.cache_dir, grad_base_key, device=device)
        if proj_from_other is not None and len(proj_from_other) > 0:
            print(f"Computing decomposition from cached grad with grad_key {grad_base_key}")
            # Directly run SVD streaming on loaded projections and save inits
            inits: Dict[str, Dict[str, torch.Tensor]] = {}
            print("decomposition:", cfg.decomposition)
            for lname, G in proj_from_other.items():
                if G.ndim != 2:
                    G = G.view(G.shape[0], -1)
                d_out, d_in = G.shape
                r_use = min(cfg.r, min(d_out, d_in))
                if r_use == 0:
                    continue
                # Loaded the same way stage 4 does; the *_loram_scale
                # decompositions and the 'loram' scale need it.
                weight_var = _load_weight_var(base, lname, device)

                A, B = _build_ab_for_layer(G, r_use, cfg, weight_var, device)
                _save_stage_tensor(base, 'inits', lname, {'A_init': A, 'B_init': B})
                inits[lname] = {'A_init': A, 'B_init': B}
                del G, A, B
                torch.cuda.empty_cache()
            _mark_stage_done(base, 'inits', len(inits))
            return inits

    with _grad_estimation_mode(init_model, target_suffixes):
        # Stage 1: Retain gradients (if provided)
        print("Computing stage 1: Retain gradients")
        if retain_file is not None:
            retain_grads = _compute_single_split_grads(
                model=init_model,
                file_path=retain_file,
                tokenizer=tokenizer,
                max_len=max_len,
                per_device_batch_size=per_device_batch_size,
                grad_accum_steps=cfg.grad_accum_steps,
                max_batches=cfg.max_batches,
                target_suffixes=target_suffixes,
                cfg=cfg,
                role='retain',
            )
            # A retain gradient that is identically zero makes every
            # projection mode a no-op, so the IGLU arm silently degenerates
            # into its own control and the ablation measures nothing but SVD
            # seed noise. Refuse to cache that.
            total_gr = sum(float(g.float().abs().sum()) for g in retain_grads.values())
            if total_gr == 0.0:
                raise RuntimeError(
                    f"IGLU retain gradient is identically zero across all "
                    f"{len(retain_grads)} target layers (retain_file={retain_file}). "
                    f"Every projection mode would be a no-op. Check that the retain "
                    f"split is non-empty and that grad_accum_steps="
                    f"{cfg.grad_accum_steps} / max_batches={cfg.max_batches} leave "
                    f"batches to accumulate."
                )
            for lname, g in retain_grads.items():
                _save_stage_tensor(base, 'retain', lname, {'gr': g})
            del retain_grads
            torch.cuda.empty_cache()

        # Stage 2: Forget gradients
        print("Computing stage 2: Forget gradients")
        forget_grads = _compute_single_split_grads(
            model=init_model,
            file_path=forget_file,
            tokenizer=tokenizer,
            max_len=max_len,
            per_device_batch_size=per_device_batch_size,
            grad_accum_steps=cfg.grad_accum_steps,
            max_batches=cfg.max_batches,
            target_suffixes=target_suffixes,
            cfg=cfg,
            role='forget',
        )
        for lname, g in forget_grads.items():
            _save_stage_tensor(base, 'forget', lname, {'gf': g})
        del forget_grads
    # Save current module weight variances for later normalization in staged SVD (memory efficient)

    # # Free model early before projection stage
    # del init_model
    # torch.cuda.empty_cache()

    # Stage 3: Projection (streaming per layer)
    print("Computing stage 3: Projection")
    # 'none' skips projection entirely (gf_proj == gf); otherwise the unified
    # projection is applied, either with a per-layer gamma or a single global
    # gamma pooled across all layers.
    eps = 1e-12
    if cfg.projection_mode == 'none':
        print("projection_mode='none': using raw forget gradients")
        for lname, fpath in _iter_layer_files(base, 'forget'):
            gf = _load_layer_tensor(fpath, device)['gf']
            rpath = os.path.join(base, 'retain', f"{lname}.pt")
            if os.path.exists(rpath):
                gr_store = _load_layer_tensor(rpath, device)['gr']
                cos = _cosine(gf.float(), gr_store.float())
            else:
                cos = torch.tensor(1.0, device=gf.device)
                gr_store = torch.zeros_like(gf)
            # cos/gr are kept only for diagnostics here; gf is passed through.
            _save_stage_tensor(base, 'proj', lname, {'gf_proj': gf, 'cos': cos, 'gr': gr_store})
            del gf, gr_store, cos
            torch.cuda.empty_cache()
    elif cfg.projection_mode == 'sum':
        # No projection; decompose the gradient of the full two-term loss,
        # G = grad(L_f + L_r) = gf + gr. Matches the TOFU LoRA-GA baseline
        # (open-unlearning iglu_grad_project=false). gr already carries
        # retain_loss_weight (see _compute_single_split_grads), so this is the
        # gradient of exactly the loss being trained. conflict_mode is unused.
        print("projection_mode='sum': using gf + gr (gradient of L_f + L_r)")
        for lname, fpath in _iter_layer_files(base, 'forget'):
            gf = _load_layer_tensor(fpath, device)['gf']
            rpath = os.path.join(base, 'retain', f"{lname}.pt")
            if not os.path.exists(rpath):
                # Without gr this silently becomes the projection_mode='none'
                # control, which is exactly what this mode exists to differ from.
                raise RuntimeError(
                    f"projection_mode='sum' needs a retain gradient, but none was "
                    f"cached for layer {lname} (retain_file={retain_file})."
                )
            gr_store = _load_layer_tensor(rpath, device)['gr']
            cos = _cosine(gf.float(), gr_store.float())
            gf_proj = (gf.float() + gr_store.float()).to(gf.dtype)
            _save_stage_tensor(base, 'proj', lname, {'gf_proj': gf_proj, 'cos': cos, 'gr': gr_store})
            del gf, gr_store, gf_proj, cos
            torch.cuda.empty_cache()
    elif cfg.conflict_mode == 'global':
        # Pass 1: pool dot(gf, gr) and ||gr||^2 over every layer to get one gamma.
        # Streamed in two passes so only one layer is resident at a time.
        sum_dot = 0.0
        sum_norm_gr_sq = 0.0
        for lname, fpath in _iter_layer_files(base, 'forget'):
            rpath = os.path.join(base, 'retain', f"{lname}.pt")
            if not os.path.exists(rpath):
                continue
            gf = _load_layer_tensor(fpath, device)['gf'].float().flatten()
            gr = _load_layer_tensor(rpath, device)['gr'].float().flatten()
            sum_dot += float(torch.dot(gf, gr).item())
            sum_norm_gr_sq += float(torch.dot(gr, gr).item())
            del gf, gr
            torch.cuda.empty_cache()
        gamma_g = (max(-sum_dot, 0.0) / (sum_norm_gr_sq + eps)) if sum_norm_gr_sq > 0 else 0.0
        print(f"global projection: sum_dot={sum_dot:.6g}, gamma={gamma_g:.6g}")
        if gamma_g == 0.0:
            print(
                "!!! [IGLU] pooled gamma is 0, so gf_proj == gf in every layer: "
                "this run is identical to a projection_mode='none' control."
            )

        # Pass 2: apply the shared gamma to every layer.
        for lname, fpath in _iter_layer_files(base, 'forget'):
            gf = _load_layer_tensor(fpath, device)['gf']
            rpath = os.path.join(base, 'retain', f"{lname}.pt")
            if os.path.exists(rpath):
                gr_store = _load_layer_tensor(rpath, device)['gr']
                cos = _cosine(gf.float(), gr_store.float())
                gf_proj = (gf.float() + gamma_g * gr_store.float()).to(gf.dtype)
            else:
                cos = torch.tensor(1.0, device=gf.device)
                gf_proj = gf
                gr_store = torch.zeros_like(gf)
            _save_stage_tensor(base, 'proj', lname, {'gf_proj': gf_proj, 'cos': cos, 'gr': gr_store})
            del gf, gr_store, gf_proj, cos
            torch.cuda.empty_cache()
    else:
        # Per-layer unified projection
        n_moved = 0
        n_total = 0
        for lname, fpath in _iter_layer_files(base, 'forget'):
            n_total += 1
            gf = _load_layer_tensor(fpath, device)['gf']
            rpath = os.path.join(base, 'retain', f"{lname}.pt")
            if os.path.exists(rpath):
                gr = _load_layer_tensor(rpath, device)['gr']
                cos = _cosine(gf.float(), gr.float())
                gf_proj = project_unified(gf, gr)
                if not torch.equal(gf_proj, gf):
                    n_moved += 1
                gr_store = gr
                del gr
            else:
                cos = torch.tensor(1.0, device=gf.device)
                gf_proj = gf
                gr_store = torch.zeros_like(gf)
            _save_stage_tensor(base, 'proj', lname, {'gf_proj': gf_proj, 'cos': cos, 'gr': gr_store})
            del gf, gr_store, gf_proj, cos
            torch.cuda.empty_cache()
        print(f"per-layer projection: {n_moved}/{n_total} layers moved")
        if n_moved == 0:
            print(
                "!!! [IGLU] projection_mode="
                f"{cfg.projection_mode!r} left every layer untouched: this run is "
                "identical to a projection_mode='none' control."
            )

    # Every branch above wrote one proj/ entry per forget layer; record that the
    # stage is whole so other runs may reuse it (and so a kill mid-stage-3 is
    # not mistaken for a finished projection).
    _mark_stage_done(base, 'proj', sum(1 for _ in _iter_layer_files(base, 'proj')))

    # Stage 4: SVD (Eckart–Young) streaming
    print("Computing stage 4: Decomposition")
    inits: Dict[str, Dict[str, torch.Tensor]] = {}
    print("decomposition", cfg.decomposition)
    for lname, ppath in _iter_layer_files(base, 'proj'):
        payload = _load_layer_tensor(ppath, device)
        G = payload['gf_proj']
        weight_var = _load_weight_var(base, lname, device)
        if G.ndim != 2:
            G = G.view(G.shape[0], -1)
        r_use = min(cfg.r, min(G.shape))
        if r_use == 0:
            continue
        A, B = _build_ab_for_layer(G, r_use, cfg, weight_var, device)
        _save_stage_tensor(base, 'inits', lname, {'A_init': A, 'B_init': B})
        inits[lname] = {'A_init': A, 'B_init': B}
        del payload, G, A, B
        torch.cuda.empty_cache()

    _mark_stage_done(base, 'inits', len(inits))
    return inits


def load_inits_from_cache(cache_dir: Optional[str], key: str, device: str = 'cuda') -> Optional[Dict[str, Dict[str, torch.Tensor]]]:
    """Load cached A/B inits for a given config key.

    Returns None if the cache dir/key doesn't exist or contains no inits,
    so callers can proceed to compute fresh inits.
    Also prints concise diagnostics to aid understanding of cache state.
    """
    if not cache_dir:
        print("[IGLU][cache] No cache_dir specified; will compute inits.")
        return None

    base = os.path.join(cache_dir, key)
    print(f"[IGLU][cache] Looking for inits at: {base}")
    if not os.path.isdir(base):
        print("[IGLU][cache] Cache base directory not found for this config.")
        return None

    inits_dir = os.path.join(base, 'inits')
    if not os.path.isdir(inits_dir):
        # Fallback: some runs may store layer files directly at base
        print("[IGLU][cache] 'inits/' subdir missing; checking base for inits.")

    # A populated inits/ is not a finished inits/. Without this check a run
    # killed partway through stage 4 hands the next run a partial init set,
    # which trains happily and silently on the wrong initialization.
    if not _stage_is_complete(base, 'inits'):
        print("[IGLU][cache] Inits for this config are absent or incomplete; will recompute.")
        return None

    inits = _load_inits_dir(base, device)
    if not inits:
        print("[IGLU][cache] Init files present but missing A_init/B_init tensors.")
        return None

    print(f"[IGLU][cache] Loaded inits for {len(inits)} layers from cache.")
    return inits
