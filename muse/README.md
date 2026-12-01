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

