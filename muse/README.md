# IGLU on MUSE

Code for the MUSE-Books experiments of **"A Design Space for Low-Rank Adapters Initialization in Machine Unlearning"**.

The target model is `muse-bench/MUSE-Books_target` (Llama-2-7b). LoRA adapters are initialized with IGLU or one of the baseline initializations, trained with an unlearning loss, and evaluated with the MUSE metrics.

This code builds on the [MUSE benchmark](https://github.com/jaechan-repo/muse_bench) evaluation framework.
