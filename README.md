# IGLU

Code accompanying the paper **"Low-Rank Adapters Initialization via Gradient Surgery for Machine Unlearning in LLMs"**.

IGLU initializes LoRA adapters using gradient information from the forget and retain sets, with a gradient-surgery projection step that resolves conflicts between the two objectives before the low-rank decomposition. This yields adapters that move toward forgetting from the very first optimizer step without degrading retain-set utility.

## Attribution

This repository is built on top of [open-unlearning](https://github.com/locuslab/open-unlearning) by Dorna, Mekala, et al. The training, evaluation, and benchmark scaffolding, including the TOFU / MUSE / WMDP integrations, are inherited from that project. Everything under `src/model/iglu/` and the `iglu_*` options in `configs/model/*.yaml` are this paper's contribution.

Please cite both the IGLU paper and the OpenUnlearning technical report if you use this code (see [Citation](#citation)).

## Installation

```bash
conda create -n iglu python=3.11
conda activate iglu
pip install .[lm_eval]
pip install --no-build-isolation flash-attn==2.6.3

# Evaluation log files (retain-model baselines used by TOFU metrics)
python setup_data.py --eval
```

## Running IGLU

Enable IGLU by setting `model.peft.lora.lora_init=IGLU` on any `src/train.py` invocation. The `iglu_*` fields under `model.peft.lora` control the decomposition, gradient projection, and caching.

Minimal example on TOFU `forget01` with Llama-3.2-3B-Instruct and SimNPO:

```bash
python src/train.py --config-name=unlearn.yaml \
  experiment=unlearn/tofu/default \
  model=Llama-3.2-3B-Instruct \
  trainer=SimNPO \
  forget_split=forget01 retain_split=retain99 holdout_split=holdout01 \
  model.model_args.pretrained_model_name_or_path=open-unlearning/tofu_Llama-3.2-3B-Instruct_full \
  model.peft.enabled=true \
  model.peft.lora.lora_init=IGLU \
  model.peft.lora.iglu_decomposition=lora_ga \
  model.peft.lora.iglu_scale=ours_high_variance \
  model.peft.lora.iglu_grad_project=true \
  model.peft.lora.iglu_grad_projection_mode=global \
  model.peft.lora.iglu_cache_dir=./iglu_cache \
  task_name=iglu_example
```

Key knobs (all under `model.peft.lora`):

| Config | Purpose |
|---|---|
| `lora_init` | Set to `IGLU` to enable IGLU initialization; `default` falls back to standard LoRA |
| `iglu_decomposition` | Low-rank decomposition scheme: `lora_ga`, `loram`, `eckart_young`, `right_singular_vectors`, ... (see `src/model/iglu/decomposition.py`) |
| `iglu_scale` | Post-decomposition scaling: `lora_ga`, `loram`, `ours_low_variance`, `ours_high_variance` |
| `iglu_grad_project` | If true, applies gradient-surgery projection between forget and retain gradients before decomposition |
| `iglu_grad_projection_mode` | `global` (single projection across all modules) or `per_module` |
| `iglu_grad_max_steps` | Number of minibatches used for gradient estimation |
| `iglu_cache_dir` | Directory for caching computed A/B inits keyed by config hash |

See [`src/model/iglu/`](src/model/iglu/) for the full implementation and [`configs/model/`](configs/model/) for default values per model.

## Reproducing paper results

The experiment sweeps used in the paper are in [`scripts/all.sh`](scripts/all.sh). A fast smoke test is in [`scripts/iglu_smoke.sh`](scripts/iglu_smoke.sh). The non-IGLU distributed baselines are in [`scripts/all_no_iglu_dist.sh`](scripts/all_no_iglu_dist.sh).

```bash
bash scripts/iglu_smoke.sh   # ~minutes, sanity-check only
bash scripts/all.sh          # full sweep (edit model / trainer / split lists at the top)
```

Expected results and hyperparameter ranges are documented in the paper.

## Repository layout

```
src/
  train.py              # training entry point (invokes IGLU before PEFT wrap when lora_init=IGLU)
  model/
    iglu/               # IGLU implementation
      facade.py         # compute_lora_iglu_inits / apply_lora_iglu_inits
      gradients.py      # forget/retain gradient estimation
      projection.py     # gradient-surgery projection
      decomposition.py  # SVD / DST / random low-rank decompositions
      peft_apply.py     # writing A/B into PEFT LoRA modules
      cache.py          # disk cache for A/B inits
configs/
  model/                # per-model LoRA + IGLU defaults
  trainer/              # unlearning trainers inherited from open-unlearning
  experiment/           # benchmark-specific experiment configs
scripts/
  all.sh                # paper sweeps
  iglu_smoke.sh         # smoke test
```

## Citation

If you use this code, please cite the IGLU paper and the upstream OpenUnlearning work:

```bibtex
@article{iglu2026,
  title   = {Low-Rank Adapters Initialization via Gradient Surgery for Machine Unlearning in LLMs},
  author  = {<TODO: authors>},
  year    = {2026},
  note    = {<TODO: venue / arxiv link>}
}

@article{openunlearning2025,
  title   = {{OpenUnlearning}: Accelerating {LLM} Unlearning via Unified Benchmarking of Methods and Metrics},
  author  = {Dorna, Vineeth and Mekala, Anmol and Zhao, Wenlong and McCallum, Andrew and Lipton, Zachary C and Kolter, J Zico and Maini, Pratyush},
  journal = {arXiv preprint arXiv:2506.12618},
  year    = {2025},
  url     = {https://arxiv.org/abs/2506.12618}
}
```

## License

MIT, inherited from the upstream [open-unlearning](https://github.com/locuslab/open-unlearning) repository. See [`LICENSE`](LICENSE).
