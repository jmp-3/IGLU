# IGLU

Code accompanying the paper **"A Design Space for Low-Rank Adapters Initialization in Machine Unlearning"**.

IGLU initializes LoRA adapters using gradient information from the forget and retain sets, with a gradient-surgery projection step that resolves conflicts between the two objectives before the low-rank decomposition.

The repository has two independent codebases, one per benchmark. Each has its own environment and README:

| Folder | Benchmark | Built on |
|---|---|---|
| [`tofu/`](tofu/) | TOFU | [open-unlearning](https://github.com/locuslab/open-unlearning) |
| [`muse/`](muse/) | MUSE-Books | [MUSE benchmark](https://github.com/jaechan-repo/muse_bench) |

## Citation

```bibtex
@article{iglu2026,
  title   = {A Design Space for Low-Rank Adapters Initialization in Machine Unlearning},
  author  = {<TODO: authors>},
  year    = {2026},
  note    = {<TODO: venue / arxiv link>}
}
```

Please also cite the benchmark you use; see the README in each folder.

## License

MIT. See [`LICENSE`](LICENSE).
