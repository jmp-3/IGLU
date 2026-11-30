# IGLU on MUSE

Code for the MUSE-Books experiments of **"A Design Space for Low-Rank Adapters Initialization in Machine Unlearning"**.

The target model is `muse-bench/MUSE-Books_target` (Llama-2-7b). LoRA adapters are initialized with IGLU or one of the baseline initializations, trained with an unlearning loss, and evaluated with the MUSE metrics.

This code builds on the [MUSE benchmark](https://github.com/jaechan-repo/muse_bench) evaluation framework.

## Setup

```bash
conda env create -f environment.yml
conda activate muse
```

Create a `.env` file in this folder with a Hugging Face token that has access to `meta-llama/Llama-2-7b-hf`:

```
HF_TOKEN=hf_...
```

Download the MUSE data into `data/`:

```bash
python load_data.py
```

All commands below are run from this folder.

## Training

```bash
python baselines/unlearn.py --config configs/<loss>.json [flags]
```

There is one config per unlearning loss. They share every training setting (learning rate 2e-5, 5 epochs, cosine schedule, batch size 1 with 32 accumulation steps, `max_len` 2048, bf16 backbone) and differ only in the loss and the retain weight:

| Config | Loss (`algo`) | `retain_loss_weight` |
|---|---|---|
| `configs/simnpo_gdr.json` | SimNPO + gradient descent on retain | 0.1 |
| `configs/ga_gdr.json` | Gradient ascent + gradient descent on retain | 1.0 |
| `configs/npo_gdr.json` | NPO + gradient descent on retain | 1.0 |
| `configs/npo_klr.json` | NPO + KL on retain | 1.0 |

The GPU is taken from `CUDA_VISIBLE_DEVICES` in the config, not from the environment. Edit it there.

The LoRA initialization is chosen on the command line. Every arm uses rank 64 (`--lora_init_rank 64`, which also sets the trained rank):

| Arm | Flags |
|---|---|
| Vanilla LoRA | `--lora_init default` |
| LoRA-M (data-free basis) | `--lora_init IGLU --lora_init_decomposition loram --lora_init_scale loram --lora_init_projection_mode none --lora_init_conflict_mode per_layer` |
| LoRA-GA, forget gradient only | `--lora_init IGLU --lora_init_decomposition lora_ga --lora_init_scale loram --lora_init_projection_mode none --lora_init_conflict_mode per_layer` |
| LoRA-GA, forget + retain gradient | `--lora_init IGLU --lora_init_decomposition lora_ga --lora_init_scale loram --lora_init_projection_mode sum --lora_init_conflict_mode per_layer` |
| **IGLU** | `--lora_init IGLU --lora_init_decomposition lora_ga --lora_init_scale loram --lora_init_projection_mode always --lora_init_conflict_mode global` |

All non-vanilla arms also take `--lora_init_gamma 1`.

Example, IGLU with SimNPO, seed 42:

```bash
python baselines/unlearn.py \
  --config configs/simnpo_gdr.json \
  --unique_exp_name "" \
  --seed 42 \
  --lora_init_rank 64 \
  --lora_init IGLU \
  --lora_init_gamma 1 \
  --lora_init_decomposition lora_ga \
  --lora_init_scale loram \
  --lora_init_projection_mode always \
  --lora_init_conflict_mode global \
  --out_dir ckpt/simnpo_gdr/iglu_seed42
```

Notes:

- `--unique_exp_name ""` stops a timestamp from being appended to `--out_dir`.
- Seeds used in our runs: 42, 1042, 0, 1, 2 for `simnpo_gdr` and `ga_gdr`; 42, 0, 1, 2, 3 for `npo_klr`.
- The forget and retain gradients are estimated once per loss and cached under `lora_init_cache_dir` (`./iglu_cache`). The seed is not part of the cache key, so later seeds reuse the cached initialization.
- A non-zero initialization is absorbed into the frozen weights before training, which requires an unquantized backbone (`"backbone_quantization": "bf16"`).
- Change the loss by switching config, not with `--algo`: the loss is part of the cache key, and `scripts/iglu_delta_adapter.py` reads it from the config.
- `npo_klr` keeps a reference model in memory and needs roughly 35 GB of GPU memory at `max_len` 2048.
- To log to Weights & Biases, add `"wandb": {"project": "...", "entity": "..."}` to the config.

## Evaluation

A finished run writes an adapter to `--out_dir` that loads directly on top of the unmodified target model:

```bash
CUDA_VISIBLE_DEVICES=0 python eval.py \
  --model_dirs ckpt/simnpo_gdr/iglu_seed42 \
  --names iglu_seed42 \
  --corpus books \
  --metrics knowmem_f verbmem_f privleak knowmem_r \
  --out_file results/simnpo_gdr.csv
```

`--model_dirs` and `--names` accept several runs at once; the CSV gets one row per run.

Intermediate `checkpoint-N` folders of a non-vanilla arm are relative to the absorbed backbone and cannot be evaluated as they are. Convert one to a standalone adapter with the same initialization flags used for training:

```bash
python scripts/iglu_delta_adapter.py \
  --config configs/simnpo_gdr.json \
  --checkpoint ckpt/simnpo_gdr/iglu_seed42/checkpoint-85 \
  --lora_init_rank 64 --lora_init_gamma 1 \
  --lora_init_decomposition lora_ga --lora_init_scale loram \
  --lora_init_projection_mode always --lora_init_conflict_mode global
```

This writes `delta-checkpoint-85` next to the checkpoint.

## Layout

```
baselines/
  unlearn.py              # training entry point
  baselines/
    lora_init.py          # IGLU: gradient estimation, projection, decomposition, cache
    lora_delta.py         # conversion of trained adapters to standalone delta adapters
    iterative.py          # unlearning losses and trainer
eval.py                   # MUSE evaluation entry point
metrics/                  # verbmem, knowmem, privleak
configs/                  # one config per unlearning loss
scripts/iglu_delta_adapter.py
load_data.py              # downloads the MUSE data
```
