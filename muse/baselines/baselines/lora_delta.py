"""Delta adapters for runs whose LoRA init was absorbed into the backbone.

An IGLU run trains on an absorbed backbone,

    W_train = W_base - s * B0 @ A0            (s = lora_alpha / r)

and learns (A_t, B_t) on top of it, so the trained model is

    W_final = W_base - s * B0 @ A0 + s * B_t @ A_t

A raw training checkpoint holds only (A_t, B_t). Loaded onto W_base -- which is
what every eval path does -- it reconstructs the wrong model, and the run's own
init is not recoverable from the checkpoint at all: (A0, B0) live in the IGLU
cache. Rather than dump a merged 13 GB backbone per run, fold both terms into a
single adapter that is correct against the *unmodified* base weights, by
stacking the two rank-r products into one rank-2r factorization:

    A* = [[A_t],                B* = [B_t, -B0]
          [A0 ]]

    B* @ A* = B_t @ A_t - B0 @ A0

The scaling has to come out unchanged, and PEFT computes it as alpha/r, so
r' = 2r forces alpha' = 2 * alpha. Every eval then shares one copy of the base
model and pays a rank-2r adapter per run.
"""
from typing import Dict, Optional, Tuple
import json
import os

import torch

from .atomic_io import atomic_json_dump, staged_dir


# PEFT saves adapter tensors as "base_model.model." + <path in the base model>.
_PEFT_PREFIX = "base_model.model."
_MARKER_FILE = "iglu_delta.json"
_ABSORBED_MARKER_FILE = "absorbed_init.json"


def adapter_key_to_init_key(key: str) -> Optional[Tuple[str, str]]:
    """Map "base_model.model.<path>.lora_{A,B}.weight" -> ("<path>", "A"|"B")."""
    for which in ("A", "B"):
        suffix = f".lora_{which}.weight"
        if key.endswith(suffix) and key.startswith(_PEFT_PREFIX):
            return key[len(_PEFT_PREFIX): -len(suffix)], which
    return None


def build_delta_state_dict(
    trained_sd: Dict[str, torch.Tensor],
    inits: Dict[str, Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """Stack trained factors and negated init factors into a rank-2r adapter.

    `trained_sd` is a PEFT adapter state dict, `inits` is the IGLU cache mapping
    backbone module path -> {"A_init", "B_init"}. Every layer must appear in
    both: a partial delta would silently leave some layers reconstructing the
    wrong weights.
    """
    modules: Dict[str, Dict[str, torch.Tensor]] = {}
    for key, tensor in trained_sd.items():
        parsed = adapter_key_to_init_key(key)
        if parsed is None:
            raise ValueError(f"Unrecognized adapter key (not a lora_A/lora_B weight): {key}")
        path, which = parsed
        modules.setdefault(path, {})[which] = tensor

    missing_init = sorted(set(modules) - set(inits))
    if missing_init:
        raise ValueError(
            f"{len(missing_init)} trained layer(s) have no IGLU init, so the "
            f"absorbed offset cannot be undone; first few: {missing_init[:5]}"
        )
    missing_trained = sorted(set(inits) - set(modules))
    if missing_trained:
        raise ValueError(
            f"{len(missing_trained)} init layer(s) are absent from the checkpoint; "
            f"first few: {missing_trained[:5]}"
        )

    out: Dict[str, torch.Tensor] = {}
    for path, ab in modules.items():
        if set(ab) != {"A", "B"}:
            raise ValueError(f"Layer {path} is missing its lora_{'B' if 'A' in ab else 'A'} weight")
        A_t, B_t = ab["A"], ab["B"]
        A_0 = inits[path]["A_init"].to(device=A_t.device, dtype=A_t.dtype)
        B_0 = inits[path]["B_init"].to(device=B_t.device, dtype=B_t.dtype)

        if A_0.shape != A_t.shape or B_0.shape != B_t.shape:
            raise ValueError(
                f"Shape mismatch at {path}: trained A{tuple(A_t.shape)} B{tuple(B_t.shape)} "
                f"vs init A{tuple(A_0.shape)} B{tuple(B_0.shape)}"
            )

        out[f"{_PEFT_PREFIX}{path}.lora_A.weight"] = torch.cat([A_t, A_0], dim=0).contiguous()
        out[f"{_PEFT_PREFIX}{path}.lora_B.weight"] = torch.cat([B_t, -B_0], dim=1).contiguous()

    return out


def delta_adapter_config(src_cfg: Dict) -> Dict:
    """Adapter config for the stacked adapter: rank and alpha both doubled."""
    if src_cfg.get("use_rslora"):
        raise NotImplementedError(
            "use_rslora scales by alpha/sqrt(r); doubling the rank would change the "
            "scaling, so the delta adapter cannot keep alpha/r fixed by doubling alpha"
        )
    if src_cfg.get("use_dora"):
        raise NotImplementedError("DoRA adapters are not a plain B@A product; cannot stack")

    cfg = dict(src_cfg)
    cfg["r"] = 2 * int(src_cfg["r"])
    cfg["lora_alpha"] = 2 * float(src_cfg["lora_alpha"])
    if float(cfg["lora_alpha"]) == int(cfg["lora_alpha"]):
        cfg["lora_alpha"] = int(cfg["lora_alpha"])
    # rank_pattern/alpha_pattern would override the doubled values per module.
    for k in ("rank_pattern", "alpha_pattern"):
        if src_cfg.get(k):
            raise NotImplementedError(f"per-module {k} is not supported by the delta adapter")
    return cfg


def save_delta_adapter(
    out_dir: str,
    state_dict: Dict[str, torch.Tensor],
    adapter_config: Dict,
    provenance: Dict,
) -> None:
    """Write the stacked adapter plus a marker recording what it is.

    Crash-safe: everything lands in a staging dir first and is published to
    `out_dir` as a unit, with the marker file last. Both the grid scripts and
    `utils.load_model` require the marker before they will touch the adapter,
    so a run killed or starved of disk mid-save leaves nothing loadable rather
    than a truncated adapter_model.safetensors.
    """
    from safetensors.torch import save_file

    marker = {
        "kind": "iglu_delta_adapter",
        "note": (
            "B*A* = B_t A_t - B0 A0. Apply to the ORIGINAL base weights: this "
            "adapter already undoes the absorbed init, so the backbone must NOT "
            "be absorbed again."
        ),
        "r": adapter_config["r"],
        "lora_alpha": adapter_config["lora_alpha"],
        "scaling": float(adapter_config["lora_alpha"]) / float(adapter_config["r"]),
    }
    marker.update(provenance)

    with staged_dir(out_dir, publish_last=("adapter_config.json", _MARKER_FILE)) as staging:
        os.makedirs(staging, exist_ok=True)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in state_dict.items()},
            os.path.join(staging, "adapter_model.safetensors"),
            metadata={"format": "pt"},
        )
        atomic_json_dump(adapter_config, os.path.join(staging, "adapter_config.json"), indent=2, sort_keys=True)
        atomic_json_dump(marker, os.path.join(staging, _MARKER_FILE), indent=2, sort_keys=True)


def read_delta_marker(model_dir: str) -> Optional[Dict]:
    """Return the delta marker of an adapter directory, or None."""
    path = os.path.join(model_dir, _MARKER_FILE)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def write_absorbed_marker(ckpt_dir: str, provenance: Dict) -> None:
    """Flag a raw training checkpoint as not loadable on the unmodified base."""
    payload = {
        "kind": "absorbed_init_checkpoint",
        "note": (
            "This adapter was trained on a backbone with the IGLU init absorbed "
            "(W <- W - (alpha/r) * B0 @ A0). Loading it on the base model gives "
            "the wrong weights. Convert it first: "
            "python scripts/iglu_delta_adapter.py --checkpoint <this dir>"
        ),
    }
    payload.update(provenance)
    try:
        os.makedirs(ckpt_dir, exist_ok=True)
        atomic_json_dump(payload, os.path.join(ckpt_dir, _ABSORBED_MARKER_FILE), indent=2, sort_keys=True)
    except Exception as e:  # never fail a run over a marker file
        print(f"[warn] could not write {_ABSORBED_MARKER_FILE} in {ckpt_dir}: {e}")


def read_absorbed_marker(model_dir: str) -> Optional[Dict]:
    path = os.path.join(model_dir, _ABSORBED_MARKER_FILE)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)
