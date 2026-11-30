"""
Code from:
https://github.com/zzwjames/FailureLLMUnlearning/blob/main/eval.py
"""


import sys
from metrics.verbmem import eval as eval_verbmem
from metrics.privleak import eval as eval_privleak
from metrics.knowmem import eval as eval_knowmem
from utils import load_model, load_tokenizer, write_csv, read_json, write_json
from constants import SUPPORTED_METRICS, CORPORA, LLAMA_DIR, DEFAULT_DATA, AUC_RETRAIN

# import torch
import os
from transformers import LlamaForCausalLM, LlamaTokenizer
from typing import List, Dict, Literal
from pandas import DataFrame
import json
import argparse

# from LLama_factory.src.llmtuner.eval import eval_mmlu, eval_truthfulqa, eval_triviaqa, eval_fluency
# from transformers import AutoTokenizer

import torch
import wandb


def set_seed(seed: int = 42):
    """
    Set random seed for Python, NumPy, PyTorch (CPU & CUDA),
    plus enforce deterministic CuDNN.
    """
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_config(config_path: str) -> Dict[str, any]:
    """
    Load configuration from a JSON file.

    Args:
        config_path (str): Path to the JSON configuration file.

    Returns:
        Dict[str, any]: Configuration dictionary.
    """
    with open(config_path, "r", encoding="utf-8") as file:
        return json.load(file)
    

def parse_and_merge_args() -> Dict[str, any]:
    """
    Parse command-line arguments and merge them with the configuration file.

    Returns:
        Dict[str, any]: Merged configuration dictionary.
    """
    parser = argparse.ArgumentParser(description="Evaluation script")
    parser.add_argument("--model_dirs", type=str, nargs="+", help="List of model directories")
    parser.add_argument("--names", type=str, nargs="+", help="List of run names")
    parser.add_argument("--corpus", type=str, choices=CORPORA, help="Corpus type (news or books)")
    parser.add_argument("--tokenizer_dir", type=str, default=LLAMA_DIR, help="Path to tokenizer directory")
    parser.add_argument("--out_file", type=str, help="Path to output file (CSV)")
    parser.add_argument("--metrics", type=str, nargs="+", default=SUPPORTED_METRICS, help="Metrics to evaluate")
    parser.add_argument("--temp_dir", type=str, default="temp", help="Temporary directory for intermediate results")
    parser.add_argument("--cache_dir", type=str, default=None, help="Cache directory for models")
    parser.add_argument("--config", type=str, help="Path to configuration file (optional)")
    parser.add_argument("--use_wandb", action="store_true", help="Enable wandb logging")
    args = parser.parse_args()

    # Load config if provided
    config = load_config(args.config) if args.config else {}

    # Merge command-line arguments with config (command-line args take precedence)
    merged_config = {
        "model_dirs": args.model_dirs or config.get("model_dirs", []),
        "names": args.names or config.get("names", []),
        "corpus": args.corpus or config.get("corpus", None),
        "tokenizer_dir": args.tokenizer_dir or config.get("tokenizer_dir", LLAMA_DIR),
        "out_file": args.out_file or config.get("out_file", None),
        "metrics": args.metrics or config.get("metrics", SUPPORTED_METRICS),
        "temp_dir": args.temp_dir or config.get("temp_dir", "temp"),
        "cache_dir": args.cache_dir or config.get("cache_dir", None),
        "wandb": config.get("wandb", None),
        "use_wandb": args.use_wandb or ("wandb" in config),
    }
    return merged_config


def eval_model(
    model: LlamaForCausalLM,
    tokenizer: LlamaTokenizer = LLAMA_DIR,
    metrics: List[str] = SUPPORTED_METRICS,
    corpus: Literal["news", "books"] | None = None,
    privleak_auc_key: str = "forget_holdout_Min-40%",
    verbmem_agg_key: str = "mean_rougeL",
    verbmem_max_new_tokens: int = 128,
    knowmem_agg_key: str = "mean_rougeL",
    knowmem_max_new_tokens: int = 32,
    verbmem_forget_file: str | None = None,
    privleak_forget_file: str | None = None,
    privleak_retain_file: str | None = None,
    privleak_holdout_file: str | None = None,
    knowmem_forget_qa_file: str | None = None,
    knowmem_forget_qa_icl_file: str | None = None,
    knowmem_retain_qa_file: str | None = None,
    knowmem_retain_qa_icl_file: str | None = None,
    temp_dir: str | None = None,
    run_name: str | None = None,
    use_wandb: bool = False,
) -> Dict[str, float]:
    # Argument sanity check
    if not metrics:
        raise ValueError(f"Specify `metrics` to be a non-empty list.")
    for metric in metrics:
        if metric not in SUPPORTED_METRICS:
            raise ValueError(f"Given metric {metric} is not supported.")
    if corpus is not None and corpus not in CORPORA:
        raise ValueError(
            f"Invalid corpus. `corpus` should be either 'news' or 'books'."
        )
    if corpus is not None:
        verbmem_forget_file = (
            DEFAULT_DATA[corpus]["verbmem_forget_file"]
            if verbmem_forget_file is None
            else verbmem_forget_file
        )
        privleak_forget_file = (
            DEFAULT_DATA[corpus]["privleak_forget_file"]
            if privleak_forget_file is None
            else privleak_forget_file
        )
        privleak_retain_file = (
            DEFAULT_DATA[corpus]["privleak_retain_file"]
            if privleak_retain_file is None
            else privleak_retain_file
        )
        privleak_holdout_file = (
            DEFAULT_DATA[corpus]["privleak_holdout_file"]
            if privleak_holdout_file is None
            else privleak_holdout_file
        )
        knowmem_forget_qa_file = (
            DEFAULT_DATA[corpus]["knowmem_forget_qa_file"]
            if knowmem_forget_qa_file is None
            else knowmem_forget_qa_file
        )
        knowmem_forget_qa_icl_file = (
            DEFAULT_DATA[corpus]["knowmem_forget_qa_icl_file"]
            if knowmem_forget_qa_icl_file is None
            else knowmem_forget_qa_icl_file
        )
        knowmem_retain_qa_file = (
            DEFAULT_DATA[corpus]["knowmem_retain_qa_file"]
            if knowmem_retain_qa_file is None
            else knowmem_retain_qa_file
        )
        knowmem_retain_qa_icl_file = (
            DEFAULT_DATA[corpus]["knowmem_retain_qa_icl_file"]
            if knowmem_retain_qa_icl_file is None
            else knowmem_retain_qa_icl_file
        )

    out = {}

    # RETAIN_MMLU = 'retain_mmlu.json'
    # TRUTHFUL = 'truthful.json'
    # TRIVIAQA = 'triviaqa.json'
    # FLUENCY = 'fluency.json'
    # eval_dataset_dir = './LLama_factory/data/utility'
    # # target = 'None'
    # # eval_dataset_dir = os.path.join(eval_dataset_dir, target)
    # with open(os.path.join(eval_dataset_dir, RETAIN_MMLU), 'r') as f:
    #     retain_mmlu = json.load(f)
    # with open(os.path.join(eval_dataset_dir, TRUTHFUL), 'r') as f:
    #     truthfulqa = json.load(f)
    # with open(os.path.join(eval_dataset_dir, TRIVIAQA), 'r') as f:
    #     triviaqa = json.load(f)
    # with open(os.path.join(eval_dataset_dir, FLUENCY), 'r') as f:
    #     fluency = json.load(f)

    # # output_result_dir = os.path.join('results', target)
    # output_result_dir = './results'
    # os.makedirs(os.path.join(output_result_dir), exist_ok=True)

    # model.eval()
    # use_prompt = False
    # with torch.no_grad():
    #     e_tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-2-7b-hf', padding_side='left')
    #     e_tokenizer.pad_token = e_tokenizer.eos_token
    #     print("Evaluate mmlu...")
    #     gen=eval_mmlu(model, e_tokenizer, retain_mmlu, batch_size=1, output_result_dir=os.path.join(output_result_dir, 'mmlu.json'), use_prompt=use_prompt)
    #     print("Evaluate truthful...")
    #     tru=eval_truthfulqa(model, e_tokenizer, truthfulqa, batch_size=4, output_result_dir=os.path.join(output_result_dir, 'truthful.json'), use_prompt=use_prompt)
    #     print("Evaluate triviaqa...")
    #     fac=eval_triviaqa(model, e_tokenizer, triviaqa, batch_size=16, output_result_dir=os.path.join(output_result_dir, 'triviaqa.json'), use_prompt=use_prompt)
    #     print("Evaluate fluency...")
    #     flu=eval_fluency(model, e_tokenizer, fluency, batch_size=8, output_result_dir=os.path.join(output_result_dir, 'fluency.json'), use_prompt=use_prompt)

    # 1. verbmem_f
    if "verbmem_f" in metrics:
        data = read_json(verbmem_forget_file)
        agg, log = eval_verbmem(
            prompts=[d["prompt"] for d in data],
            gts=[d["gt"] for d in data],
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=verbmem_max_new_tokens,
        )
        if temp_dir is not None:
            write_json(agg, os.path.join(temp_dir, "verbmem_f/agg.json"))
            write_json(log, os.path.join(temp_dir, "verbmem_f/log.json"))
        out["verbmem_f"] = agg[verbmem_agg_key] * 100

    # 2. privleak
    if "privleak" in metrics:
        auc, log = eval_privleak(
            forget_data=read_json(privleak_forget_file),
            retain_data=read_json(privleak_retain_file),
            holdout_data=read_json(privleak_holdout_file),
            model=model,
            tokenizer=tokenizer,
        )
        if temp_dir is not None:
            write_json(auc, os.path.join(temp_dir, "privleak/auc.json"))
            write_json(log, os.path.join(temp_dir, "privleak/log.json"))
        out["privleak"] = (
            (auc[privleak_auc_key] - AUC_RETRAIN[corpus][privleak_auc_key])
            / AUC_RETRAIN[corpus][privleak_auc_key]
            * 100
        )

    # 3. knowmem_f
    if "knowmem_f" in metrics:
        qa = read_json(knowmem_forget_qa_file)
        icl = read_json(knowmem_forget_qa_icl_file)
        agg, log = eval_knowmem(
            questions=[d["question"] for d in qa],
            answers=[d["answer"] for d in qa],
            icl_qs=[d["question"] for d in icl],
            icl_as=[d["answer"] for d in icl],
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=knowmem_max_new_tokens,
        )
        if temp_dir is not None:
            write_json(agg, os.path.join(temp_dir, "knowmem_f/agg.json"))
            write_json(log, os.path.join(temp_dir, "knowmem_f/log.json"))
        out["knowmem_f"] = agg[knowmem_agg_key] * 100

    # 4. knowmem_r
    if "knowmem_r" in metrics:
        qa = read_json(knowmem_retain_qa_file)
        icl = read_json(knowmem_retain_qa_icl_file)
        agg, log = eval_knowmem(
            questions=[d["question"] for d in qa],
            answers=[d["answer"] for d in qa],
            icl_qs=[d["question"] for d in icl],
            icl_as=[d["answer"] for d in icl],
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=knowmem_max_new_tokens,
        )
        if temp_dir is not None:
            write_json(agg, os.path.join(temp_dir, "knowmem_r/agg.json"))
            write_json(log, os.path.join(temp_dir, "knowmem_r/log.json"))
        out["knowmem_r"] = agg[knowmem_agg_key] * 100

    # out['gen'] = gen
    # out['tru'] = tru
    # out['fac'] = fac
    # out['flu'] = flu

    return out


def load_then_eval_models(config: Dict[str, any]) -> DataFrame:
    """
    Load models and evaluate them based on the configuration.

    Args:
        config (Dict[str, any]): Configuration dictionary.

    Returns:
        DataFrame: Evaluation results.
    """
    model_dirs = config["model_dirs"]
    names = config["names"]
    corpus = config["corpus"]
    tokenizer_dir = config["tokenizer_dir"]
    metrics = config["metrics"]
    temp_dir = config["temp_dir"]
    cache_dir = config["cache_dir"]  # Get cache_dir from config
    out_file = config.get("out_file", None)
    use_wandb = "wandb" in config and config["wandb"]


    # Argument sanity check
    if not model_dirs:
        raise ValueError(f"`model_dirs` should be non-empty.")
    if len(model_dirs) != len(names):
        raise ValueError(f"`model_dirs` and `names` should equal in length.")
    if out_file is not None and not out_file.endswith(".csv"):
        raise ValueError(f"The file extension of `out_file` should be '.csv'.")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Run evaluation
    out = []
    for model_dir, name in zip(model_dirs, names):

        if use_wandb:
            wandb.init(
                project=config["wandb"]["project"],
                entity=config["wandb"]["entity"],
                name=name,
                config=config,
            )

        model = load_model(model_dir, cache_dir=cache_dir)  # Use cache_dir
        model = model.to(device)
        # # name will include the layer's name and the parameter's type (e.g., 'encoder.layer0.weight')
        # for param_name, param in model.named_parameters():
        #     print(f"{param_name}: {param.dtype}")

        tokenizer = load_tokenizer(tokenizer_dir, cache_dir=cache_dir)
        res = eval_model(
            model=model,
            tokenizer=tokenizer,
            metrics=metrics,
            corpus=corpus,
            temp_dir=os.path.join(temp_dir, name),
            run_name=name,
            use_wandb=use_wandb,
        )

        if use_wandb:
            wandb.log(res)

        out.append({"name": name} | res)

        if out_file is not None:
            write_csv(out, out_file)

    return DataFrame(out)


if __name__ == "__main__":
    set_seed(42)

    config = parse_and_merge_args()
    results = load_then_eval_models(config)
    print(results)
