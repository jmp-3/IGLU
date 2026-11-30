"""
This module handles the unlearning baselines using different algorithms.
It reads configuration from a JSON file, initializes wandb, and runs the specified algorithms.

Inspired by:
https://github.com/jaechan-repo/muse_bench/blob/main/baselines/unlearn.py

"""
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import pathlib
import json
import argparse
from datetime import datetime
from os.path import basename, dirname, join as pathjoin
from typing import Dict, Any
from huggingface_hub import login
from dotenv import load_dotenv
import wandb

BASELINE_PATH = pathlib.Path(__file__).parent.resolve()
sys.path.append(BASELINE_PATH)

from baselines import it_unlearn, tv_unlearn, finetune

import warnings
warnings.filterwarnings("ignore", message="MatMul8bitLt: inputs will be cast from torch.bfloat16 to float16 during quantization")

def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from a JSON file.

    Args:
        config_path (str): Path to the JSON configuration file.

    Returns:
        Dict[str, Any]: Configuration dictionary.
    """
    with open(config_path, "r", encoding="utf-8") as file:
        return json.load(file)


def merge_args_with_config(config: Dict[str, Any], cli_args: argparse.Namespace) -> argparse.Namespace:
    """
    Merge command-line arguments with configuration, giving priority to command-line arguments.

    Args:
        config (Dict[str, Any]): Configuration dictionary.
        cli_args (argparse.Namespace): Parsed command-line arguments.

    Returns:
        argparse.Namespace: Merged arguments.
    """
    # Convert config to argparse-compatible namespace
    config_args = argparse.Namespace(**config)

    # Overwrite config values with CLI args if provided
    for key, value in vars(cli_args).items():
        if value is not None:  # Only overwrite if CLI arg is provided
            setattr(config_args, key, value)

    # Attach nested arguments (training_args and lora_args) from config
    config_args.training_args = config.get("training_args", {})
    config_args.lora_args = config.get("lora_args", {})

    # If a LoRA init rank is provided via CLI, mirror it into lora_args.r
    # so training uses the same rank. Keeps change minimal and explicit.
    if getattr(cli_args, "lora_init_rank", None) is not None:
        # Ensure it's a dict before mutation
        config_args.lora_args = dict(config_args.lora_args or {})
        config_args.lora_args["r"] = cli_args.lora_init_rank

    # Handle boolean flag explicitly
    if "adam_l1" in config:
        config_args.adam_l1 = config["adam_l1"]

    # Add cache_dir if present in config but not in CLI
    if "cache_dir" in config and getattr(config_args, "cache_dir", None) is None:
        config_args.cache_dir = config["cache_dir"]

    return config_args


def parse_cli_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description="Unlearning baselines")
    parser.add_argument("--algo", type=str, help="Algorithm to use")
    parser.add_argument("--model_dir", type=str, help="Path to the model directory")
    parser.add_argument("--unique_exp_name", type=str, help="Unique experiment name")
    parser.add_argument("--tokenizer_dir", type=str, help="Path to the tokenizer directory")
    parser.add_argument("--data_file", type=str, help="Path to the forget data file")
    parser.add_argument("--out_dir", type=str, help="Output directory")
    parser.add_argument("--max_len", type=int, help="Maximum sequence length")
    parser.add_argument("--retain_data_file", type=str, help="Path to the retain data file")
    parser.add_argument("--resume_from_checkpoint", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--alpha", type=float, help="Alpha value for the algorithm")
    parser.add_argument("--retain_loss_weight", type=float, help="Multiplicative weight for retain loss (KLR, GDR).")
    parser.add_argument("--simnpo_beta", type=float, help="beta for simnpo.")
    # Default None so a "seed" in the config is not silently overridden; the
    # training code falls back to 42 when neither supplies one.
    parser.add_argument("--seed", type=int, default=None, help="Seed for LoRA init and Trainer data order (default 42)")
    parser.add_argument("--adam_l1", action="store_true")
    parser.add_argument("--config", type=str, required=True, help="Path to the config file")
    parser.add_argument("--cache_dir", type=str, help="Cache directory for models/tokenizers")
    # Backbone quantization for LoRA frozen base
    parser.add_argument(
        "--backbone_quantization",
        type=str,
        choices=["llm.int8", "nf4", "bf16"],
        # Must stay None: merge_args_with_config() overwrites the config value
        # with any CLI arg that is not None, so a non-None default here would
        # silently override "backbone_quantization" from the JSON config.
        default=None,
        help="Quantization for the frozen backbone when using LoRA (default: llm.int8)",
    )
    # IGLU init arguments
    parser.add_argument("--lora_init", type=str, choices=["default", "IGLU"], help="LoRA initialization strategy")
    parser.add_argument("--lora_init_cache_dir", type=str, help="Cache directory for IGLU init artifacts")
    parser.add_argument("--lora_init_force_recompute", action="store_true", help="Force recomputation of IGLU cache")
    parser.add_argument("--lora_init_eta", type=float, help="Eta scaling for IGLU deltaW magnitude")
    parser.add_argument("--lora_init_gamma", type=float, help="Gamma scaling for B_init in IGLU")
    parser.add_argument("--lora_init_rank", type=int, help="Rank to use for IGLU (defaults to lora_args.r)")
    parser.add_argument("--lora_init_grad_accum_steps", type=int, help="Grad accumulation steps for IGLU gradient estimation")
    parser.add_argument("--lora_init_max_batches", type=int, help="Cap the number of batches per split for IGLU gradient estimation")
    parser.add_argument("--lora_init_conflict_mode", type=str, choices=["global", "per_layer"], help="Conflict check scope for IGLU")
    parser.add_argument("--lora_init_projection_mode", type=str, choices=["always", "only_if_conflict", "none", "sum"], help="When to project gradients in IGLU ('none' disables projection and uses gf only; 'sum' disables projection and uses gf + gr, i.e. the gradient of L_f + L_r)")
    parser.add_argument(
        "--lora_init_decomposition",
        type=str,
        choices=[
            "lora_ga",
            "eckart_young_scaled",
            "eckart_young_scaled_2",
            "eckart_young_no_scaling",
            "right_singular_vectors",
            "lora_ga_loram_scale",
            "eckart_young_loram_scale",
            "right_singular_vectors_loram_scale",
            "right_singular_vectors_kaiming",
            "loram",
            ],
        help="Decomposition method for building A/B"
    )
    parser.add_argument("--lora_init_i_type", type=str, choices=["fila", "vila"], help="Importance-based init type for IGLU (fila|vila)")
    parser.add_argument("--lora_init_i_scaler", type=str, choices=["loram", "default"], help="Scale for (fila|vila)")
    parser.add_argument("--lora_init_scale", type=str, choices=["loram", "default", "ours_low_variance", "ours_high_variance"], help="Global scale to apply to computed bases (loram|default)")
    parser.add_argument("--lora_init_importance_file", type=str, help="Path to precomputed importance file for IGLU (optional)")
    return parser.parse_args()


def run_algorithm(args: argparse.Namespace) -> None:
    """
    Run the specified algorithm with the provided arguments.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.
    """
    if args.algo == "kn":
        raise NotImplementedError()

    if args.algo == "tv":
        ft_model_dir = pathjoin(dirname(args.out_dir), basename(args.out_dir) + "_ft")
        finetune(
            args.model_dir,
            args.data_file,
            ft_model_dir,
            epochs=args.training_args["num_train_epochs"],
            per_device_batch_size=args.training_args["per_device_train_batch_size"],
            learning_rate=args.training_args["learning_rate"],
            max_len=args.max_len,
            tokenizer_dir=args.tokenizer_dir,
            cache_dir=getattr(args, "cache_dir", None),
        )
        tv_unlearn(
            args.model_dir,
            args.out_dir,
            some_pt_model_dir=args.model_dir,
            some_ft_model_dir=ft_model_dir,
            alpha=args.alpha,
        )

    else:
        it_unlearn(
            args.model_dir,
            args.data_file,
            args.out_dir,
            retain_data_file=args.retain_data_file,
            loss_type=args.algo,
            max_len=args.max_len,
            tokenizer_dir=args.tokenizer_dir,
            resume_from_checkpoint=args.resume_from_checkpoint,
            training_args=args.training_args,
            lora_args=args.lora_args,
            adam_l1=args.adam_l1,
            cache_dir=getattr(args, "cache_dir", None),
            retain_loss_weight=args.retain_loss_weight,
            simnpo_beta=getattr(args, "simnpo_beta", 0.75),
            backbone_quantization=getattr(args, "backbone_quantization", None) or "llm.int8",
            seed=getattr(args, "seed", None) if getattr(args, "seed", None) is not None else 42,
            # IGLU init options
            lora_init=getattr(args, "lora_init", "default"),
            lora_init_cache_dir=getattr(args, "lora_init_cache_dir", None) or getattr(args, "cache_dir", None),
            lora_init_force_recompute=getattr(args, "lora_init_force_recompute", False),
            lora_init_eta=getattr(args, "lora_init_eta", None),
            lora_init_gamma=getattr(args, "lora_init_gamma", None),
            lora_init_rank=getattr(args, "lora_init_rank", None),
            lora_init_grad_accum_steps=getattr(args, "lora_init_grad_accum_steps", None),
            lora_init_max_batches=getattr(args, "lora_init_max_batches", None),
            lora_init_conflict_mode=getattr(args, "lora_init_conflict_mode", None),
            lora_init_projection_mode=getattr(args, "lora_init_projection_mode", None),
            lora_init_decomposition=getattr(args, "lora_init_decomposition", None),
            lora_init_i_type=getattr(args, "lora_init_i_type", None),
            lora_init_i_scaler=getattr(args, "lora_init_i_scaler", None),
            lora_init_scale=getattr(args, "lora_init_scale", None),
            lora_init_importance_file=getattr(args, "lora_init_importance_file", None),
        )


def main() -> None:
    """
    Main function to load environment variables, login to Hugging Face,
    load configuration, initialize wandb (if available), and run the specified algorithm.
    """
    # Parse CLI arguments
    cli_args = parse_cli_args()

    # Load configuration from the JSON file
    config = load_config(cli_args.config)

    # Merge CLI arguments with configuration
    args = merge_args_with_config(config, cli_args)

    load_dotenv()
    login(os.environ["HF_TOKEN"])

    # Set CUDA_VISIBLE_DEVICES
    os.environ["CUDA_VISIBLE_DEVICES"] = args.CUDA_VISIBLE_DEVICES

    # Determine the output directory name
    if args.unique_exp_name:
        # Generate a unique name with a timestamp
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        args.out_dir = f"{args.out_dir}_{timestamp}"

    run_name = args.out_dir.split("/")[-1]

    # Initialize wandb only if the "wandb" key exists in the config
    if "wandb" in config:
        run = wandb.init(
            project=config["wandb"]["project"],
            entity=config["wandb"]["entity"],
            config=args,
            name=run_name,
        )
        # Log the original JSON config file as a wandb artifact for reproducibility
        try:
            cfg_path = cli_args.config  # original path passed on CLI
            if os.path.isfile(cfg_path):
                artifact = wandb.Artifact(f"config-{run.id}", type="config")
                artifact.add_file(cfg_path)
                run.log_artifact(artifact)
            else:
                print(f"Warning: config path not a file: {cfg_path}")
        except Exception as e:
            print(f"Warning: failed to log config artifact: {e}")

    # Pass the determined output_dir_name to the algorithm
    print(args)
    print("cache_dir:", getattr(args, "cache_dir", None))

    run_algorithm(args)


if __name__ == "__main__":
    main()
