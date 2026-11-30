"""Turn a raw IGLU training checkpoint into a shareable delta adapter.

Training runs on an absorbed backbone (W <- W - (alpha/r) * B0 @ A0), so the
adapter a checkpoint holds is only meaningful against that modified backbone.
This rewrites it into a rank-2r adapter that is correct against the *unmodified*
base model, so every eval can share one copy of the base weights:

    B* @ A* = B_t @ A_t - B0 @ A0     (see baselines/baselines/lora_delta.py)

It is pure tensor work -- no model is loaded, no GPU is needed. The init factors
(A0, B0) come from the IGLU cache; the cache key is rebuilt from the config the
run used, or given directly with --iglu_key.

  python scripts/iglu_delta_adapter.py \
      --config configs/simnpo_gdr.json \
      --checkpoint ckpt/<run>/checkpoint-85 \
      --lora_init_projection_mode none --lora_init_conflict_mode per_layer
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from safetensors.torch import load_file

from baselines.baselines.lora_init import (
    IgluConfig,
    make_iglu_cache_key,
    load_inits_from_cache,
)
from baselines.baselines.lora_delta import (
    build_delta_state_dict,
    delta_adapter_config,
    save_delta_adapter,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="Training checkpoint directory (holds adapter_model.safetensors)")
    p.add_argument("--config", help="Training config JSON; supplies model/data/loss fields of the cache key")
    p.add_argument("--out_dir", help="Where to write the delta adapter (default: <run>/delta-<checkpoint>)")
    p.add_argument("--iglu_key", help="IGLU cache key, if you would rather not rebuild it from the config")
    p.add_argument("--iglu_cache_dir", help="Override the config's lora_init_cache_dir")
    # Fields of the cache key that the run overrode on the command line.
    p.add_argument("--lora_init_rank", type=int)
    p.add_argument("--lora_init_eta", type=float)
    p.add_argument("--lora_init_gamma", type=float)
    p.add_argument("--lora_init_decomposition", type=str)
    p.add_argument("--lora_init_scale", type=str)
    p.add_argument("--lora_init_projection_mode", type=str)
    p.add_argument("--lora_init_conflict_mode", type=str)
    p.add_argument("--lora_init_grad_accum_steps", type=int)
    p.add_argument("--lora_init_max_batches", type=int)
    p.add_argument("--lora_init_i_type", type=str)
    p.add_argument("--lora_init_i_scaler", type=str)
    p.add_argument("--lora_init_importance_file", type=str)
    p.add_argument("--simnpo_beta", type=float)
    p.add_argument("--force", action="store_true", help="Overwrite an existing out_dir")
    return p.parse_args()


def rebuild_cache_key(cfg: dict, args: argparse.Namespace, adapter_cfg: dict) -> str:
    """Rebuild the IGLU cache key the training run used.

    Mirrors how baselines/baselines/iterative.py builds IgluConfig. The target
    suffixes come from the checkpoint's adapter_config.json, which recorded
    exactly the modules the run wrapped -- so no model has to be loaded.
    """
    def pick(name, default=None):
        v = getattr(args, name, None)
        if v is not None:
            return v
        return cfg.get(name, default)

    lora_args = cfg.get("lora_args", {}) or {}
    rank = pick("lora_init_rank", lora_args.get("r", adapter_cfg["r"]))

    iglu = IgluConfig(
        r=rank,
        eta=pick("lora_init_eta", 1.0),
        gamma=pick("lora_init_gamma", 1.0),
        grad_accum_steps=pick(
            "lora_init_grad_accum_steps",
            max(1, (cfg.get("training_args", {}) or {}).get("gradient_accumulation_steps", 1)),
        ),
        max_batches=pick("lora_init_max_batches"),
        conflict_mode=pick("lora_init_conflict_mode", "per_layer"),
        projection_mode=pick("lora_init_projection_mode", "only_if_conflict"),
        cache_dir=pick("iglu_cache_dir") or cfg.get("lora_init_cache_dir"),
        decomposition=pick("lora_init_decomposition"),
        i_type=pick("lora_init_i_type"),
        i_scaler=pick("lora_init_i_scaler"),
        scale=pick("lora_init_scale"),
        importance_file=pick("lora_init_importance_file"),
        loss_type=cfg["algo"],
        retain_loss_weight=cfg.get("retain_loss_weight", 1.0),
        simnpo_beta=pick("simnpo_beta", 0.75),
        npo_beta=0.1,
    )
    return make_iglu_cache_key(
        iglu,
        model_id=cfg["model_dir"],
        tokenizer_id=cfg.get("tokenizer_dir") or cfg["model_dir"],
        forget_file=cfg["data_file"],
        retain_file=cfg.get("retain_data_file"),
        max_len=cfg["max_len"],
        target_suffixes=list(adapter_cfg["target_modules"]),
    )


def describe_cache(cache_dir: str) -> str:
    """List what is in the cache, to make a key miss diagnosable."""
    lines = []
    for name in sorted(os.listdir(cache_dir)):
        meta_path = os.path.join(cache_dir, name, "meta.json")
        if not os.path.isfile(meta_path):
            continue
        with open(meta_path) as f:
            params = (json.load(f) or {}).get("params", {})
        keep = {k: params.get(k) for k in
                ("r", "projection_mode", "conflict_mode", "decomposition", "scale",
                 "max_batches", "grad_accum_steps")}
        n = len(os.listdir(os.path.join(cache_dir, name, "inits"))) \
            if os.path.isdir(os.path.join(cache_dir, name, "inits")) else 0
        lines.append(f"    {name}  inits={n}  {keep}")
    return "\n".join(lines) or "    (cache is empty)"


def verify(delta_sd, trained_sd, inits, scaling, n_layers=3):
    """Check B* A* == B_t A_t - B0 A0 on a few layers, in fp64."""
    from baselines.baselines.lora_delta import adapter_key_to_init_key

    paths = sorted({adapter_key_to_init_key(k)[0] for k in trained_sd})[:n_layers]
    worst = 0.0
    for path in paths:
        # The cache hands inits back on GPU; compare everything on the CPU.
        A_t = trained_sd[f"base_model.model.{path}.lora_A.weight"].cpu().double()
        B_t = trained_sd[f"base_model.model.{path}.lora_B.weight"].cpu().double()
        A_0 = inits[path]["A_init"].cpu().double()
        B_0 = inits[path]["B_init"].cpu().double()
        A_s = delta_sd[f"base_model.model.{path}.lora_A.weight"].cpu().double()
        B_s = delta_sd[f"base_model.model.{path}.lora_B.weight"].cpu().double()

        want = scaling * (B_t @ A_t - B_0 @ A_0)
        got = scaling * (B_s @ A_s)
        err = (got - want).abs().max().item()
        denom = want.abs().max().item() + 1e-12
        worst = max(worst, err / denom)
    return worst


def main() -> None:
    args = parse_args()

    ckpt = args.checkpoint.rstrip("/")
    adapter_path = os.path.join(ckpt, "adapter_model.safetensors")
    if not os.path.isfile(adapter_path):
        raise SystemExit(f"!!! no adapter_model.safetensors in {ckpt}")
    with open(os.path.join(ckpt, "adapter_config.json")) as f:
        adapter_cfg = json.load(f)

    trained_sd = load_file(adapter_path)
    if not trained_sd:
        raise SystemExit(
            f"!!! {adapter_path} is empty. The final save of a merged run writes an "
            f"empty adapter; use one of the checkpoint-N directories instead."
        )

    cfg = {}
    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)

    cache_dir = args.iglu_cache_dir or cfg.get("lora_init_cache_dir")
    if not cache_dir:
        raise SystemExit("!!! need --iglu_cache_dir or a config with lora_init_cache_dir")

    if args.iglu_key:
        key = args.iglu_key
    elif cfg:
        key = rebuild_cache_key(cfg, args, adapter_cfg)
    else:
        raise SystemExit("!!! need --config (to rebuild the cache key) or --iglu_key")

    print(f"[delta] checkpoint : {ckpt}")
    print(f"[delta] cache key  : {key}")
    inits = load_inits_from_cache(cache_dir, key)
    if inits is None:
        raise SystemExit(
            f"!!! no IGLU inits at {os.path.join(cache_dir, key)}.\n"
            f"    The key is rebuilt from the config plus the init flags the run used;\n"
            f"    pass the same --lora_init_* flags, or --iglu_key directly.\n"
            f"    Available:\n{describe_cache(cache_dir)}"
        )
    print(f"[delta] inits      : {len(inits)} layers")

    delta_sd = build_delta_state_dict(trained_sd, inits)
    delta_cfg = delta_adapter_config(adapter_cfg)
    scaling = float(adapter_cfg["lora_alpha"]) / float(adapter_cfg["r"])
    new_scaling = float(delta_cfg["lora_alpha"]) / float(delta_cfg["r"])
    assert abs(scaling - new_scaling) < 1e-12, "delta adapter changed the LoRA scaling"

    err = verify(delta_sd, trained_sd, inits, scaling)
    print(f"[delta] stacking check: max relative error {err:.2e} (fp64, first layers)")
    if err > 1e-6:
        raise SystemExit("!!! delta adapter does not reproduce B_t A_t - B0 A0")

    out_dir = args.out_dir or os.path.join(os.path.dirname(ckpt), f"delta-{os.path.basename(ckpt)}")
    if os.path.exists(out_dir) and not args.force:
        raise SystemExit(f"!!! {out_dir} already exists (pass --force to overwrite)")

    save_delta_adapter(
        out_dir,
        delta_sd,
        delta_cfg,
        provenance={
            "base_model": adapter_cfg.get("base_model_name_or_path"),
            "source_checkpoint": os.path.abspath(ckpt),
            "iglu_cache_dir": os.path.abspath(cache_dir),
            "iglu_cache_key": key,
            "source_r": adapter_cfg["r"],
            "source_lora_alpha": adapter_cfg["lora_alpha"],
        },
    )
    size = sum(v.numel() * v.element_size() for v in delta_sd.values()) / 1e9
    print(f"[delta] wrote {out_dir}  (r={delta_cfg['r']}, alpha={delta_cfg['lora_alpha']}, {size:.2f} GB)")


if __name__ == "__main__":
    main()
