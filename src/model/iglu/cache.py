from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, Optional

import torch

from .logging_utils import get_iglu_logger

logger = get_iglu_logger()


class IgluCacheEntry:
    """Container for cached IGLU results for a single model configuration.

    It stores per-module artifacts for different phases of the initialization:
      - retain gradients
      - forget gradients
      - projected forget gradients
      - final LoRA A/B initializations
    """

    def __init__(
        self,
        retain: Optional[Dict[str, torch.Tensor]] = None,
        forget: Optional[Dict[str, torch.Tensor]] = None,
        projection: Optional[Dict[str, torch.Tensor]] = None,
        inits: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    ):
        self.retain = retain or {}
        self.forget = forget or {}
        self.projection = projection or {}
        # mapping: module_name -> {"A": tensor, "B": tensor}
        self.inits = inits or {}
        # optional mapping: module_name -> scalar variance tensor
        self.weights: Dict[str, torch.Tensor] = {}

    def to(self, device: torch.device) -> "IgluCacheEntry":
        def _move_dict(d):
            for k, v in d.items():
                d[k] = v.to(device)

        _move_dict(self.retain)
        _move_dict(self.forget)
        _move_dict(self.projection)
        _move_dict(self.weights)
        for _, ab in self.inits.items():
            for k, v in ab.items():
                ab[k] = v.to(device)
        return self


def make_cache_key(payload: Dict[str, Any]) -> str:
    """Build a deterministic hashed cache key string for IGLU artifacts."""

    def _to_json_safe(obj: Any) -> Any:
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return obj
        if isinstance(obj, dict):
            return {str(k): _to_json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple, set)):
            return [_to_json_safe(v) for v in obj]
        return str(obj)

    safe_payload = _to_json_safe(payload)
    payload_str = json.dumps(safe_payload, sort_keys=True, separators=(",", ":"))
    cache_hash = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()
    return cache_hash


def load_iglu_cache(
    cache_dir: str,
    cache_key: str,
    device: Optional[torch.device] = None,
) -> Optional[IgluCacheEntry]:
    """Try to load cached IGLU artifacts from disk."""

    root_dir = os.path.join(cache_dir, cache_key)
    if not os.path.isdir(root_dir):
        RuntimeError(f"IGLU cache dir missing: {root_dir}")

    def _load_subdir(sub: str, *, required: bool = False) -> Dict[str, torch.Tensor]:
        subdir = os.path.join(root_dir, sub)
        if not os.path.isdir(subdir):
            if required:
                raise RuntimeError(f"IGLU cache subdir missing: {subdir}")
            return {}

        out: Dict[str, torch.Tensor] = {}
        for fname in os.listdir(subdir):
            if not fname.endswith(".pt"):
                continue
            path = os.path.join(subdir, fname)
            key = fname[:-3]
            try:
                map_loc = device if device is not None else "cpu"
                payload = torch.load(path, map_location=map_loc)
                if isinstance(payload, torch.Tensor):
                    out[key] = payload
                elif isinstance(payload, dict):
                    for v in payload.values():
                        if isinstance(v, torch.Tensor):
                            out[key] = v
                            break
            except Exception as e:  # pragma: no cover
                logger.warning(f"Failed to load cache tensor {path}: {e}")
        return out

    retain = _load_subdir("retain", required=False)
    forget = _load_subdir("forget", required=False)
    projection = _load_subdir("proj", required=False)
    weights = _load_subdir("weights", required=False)

    inits_dir = os.path.join(root_dir, "inits")
    inits: Dict[str, Dict[str, torch.Tensor]] = {}
    if os.path.isdir(inits_dir):
        for fname in os.listdir(inits_dir):
            if not fname.endswith(".pt"):
                continue
            path = os.path.join(inits_dir, fname)
            key = fname[:-3]
            try:
                map_loc = device if device is not None else "cpu"
                payload = torch.load(path, map_location=map_loc)
                if isinstance(payload, dict) and "A" in payload and "B" in payload:
                    inits[key] = {"A": payload["A"], "B": payload["B"]}
            except Exception as e:  # pragma: no cover
                logger.warning(f"Failed to load init {path}: {e}")

    if not inits:
        RuntimeError(f"IGLU cache at {root_dir} has no inits; treating as miss")

    logger.info(f"Loaded IGLU cache from {root_dir}")
    entry = IgluCacheEntry(retain=retain, forget=forget, projection=projection, inits=inits)
    if weights:
        entry.weights = weights
    return entry


def load_iglu_grads_by_base_key(
    cache_dir: str,
    grad_base_key: str,
    device: Optional[torch.device] = None,
) -> Optional[IgluCacheEntry]:
    """Search all cache entries for one with a matching grad_base_key."""

    if not os.path.isdir(cache_dir):
        return None

    for sub in os.listdir(cache_dir):
        root_dir = os.path.join(cache_dir, sub)
        if not os.path.isdir(root_dir):
            continue
        meta_path = os.path.join(root_dir, "meta.json")
        if not os.path.isfile(meta_path):
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            continue
        if meta.get("grad_base_key") == grad_base_key:
            return load_iglu_cache(cache_dir, sub, device=device)

    return None


def save_iglu_cache(
    cache_dir: str,
    cache_key: str,
    entry: IgluCacheEntry,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Persist IGLU artifacts to disk for later reuse."""

    root_dir = os.path.join(cache_dir, cache_key)
    for sub in ["retain", "forget", "proj", "inits", "weights"]:
        os.makedirs(os.path.join(root_dir, sub), exist_ok=True)

    # Save inits (A/B) per module
    for name, ab in entry.inits.items():
        payload = {"A": ab["A"], "B": ab["B"]}
        torch.save(payload, os.path.join(root_dir, "inits", f"{name}.pt"))

    if meta is not None:
        meta_path = os.path.join(root_dir, "meta.json")

        def _to_json_safe_meta(obj: Any) -> Any:
            if obj is None or isinstance(obj, (bool, int, float, str)):
                return obj
            if isinstance(obj, dict):
                return {str(k): _to_json_safe_meta(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple, set)):
                return [_to_json_safe_meta(v) for v in obj]
            return str(obj)

        try:
            safe_meta = _to_json_safe_meta(meta)
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(safe_meta, f, sort_keys=True, indent=4)
        except Exception as e:  # pragma: no cover
            logger.warning(f"Failed to write full IGLU cache metadata at {meta_path}: {e}")

    logger.info(f"Saved IGLU cache to {root_dir}")
