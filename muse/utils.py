import json
import pandas as pd
import os
from typing import List, Dict
from transformers import AutoModelForCausalLM, AutoTokenizer


def read_json(fpath: str) -> Dict | List:
    with open(fpath, "r") as f:
        return json.load(f)


def read_text(fpath: str) -> str:
    with open(fpath, "r") as f:
        return f.read()


def _atomic_write(fpath: str, writer):
    """Write via a sibling temp file, fsync, then rename over `fpath`.

    eval.py rewrites the summary CSV after every model. A plain open(..., "w")
    truncates first, so a kill or a full disk during the rewrite loses the rows
    already finished. With the temp-and-rename the file on disk is always the
    last complete version.
    """
    dir_path = os.path.dirname(fpath) or "."
    os.makedirs(dir_path, exist_ok=True)
    tmp = os.path.join(dir_path, f".{os.path.basename(fpath)}.tmp-{os.getpid()}")
    try:
        with open(tmp, "w") as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, fpath)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_json(obj: Dict | List, fpath: str):
    _atomic_write(fpath, lambda f: json.dump(obj, f))


def write_text(obj: str, fpath: str):
    _atomic_write(fpath, lambda f: f.write(obj))


def write_csv(obj, fpath: str):
    _atomic_write(fpath, lambda f: pd.DataFrame(obj).to_csv(f, index=False))


def load_model(model_dir: str, **kwargs):
    """Load a full model directory, or a LoRA adapter directory on its base.

    Runs whose LoRA init was absorbed into the backbone save a *delta* adapter
    (rank 2r, B*A* = B_t A_t - B0 A0) instead of a 13 GB merged backbone, so
    every eval shares one copy of the base weights. Such a directory holds an
    adapter_config.json and no config.json; the base model named inside it is
    loaded and the adapter merged into it here.
    """
    if os.path.isfile(os.path.join(model_dir, "config.json")):
        return AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)

    adapter_cfg_path = os.path.join(model_dir, "adapter_config.json")
    if not os.path.isfile(adapter_cfg_path):
        raise ValueError(f"{model_dir} holds neither a model (config.json) nor an adapter")

    # A raw training checkpoint is meaningless on the unmodified base: it was
    # trained against W - (alpha/r) * B0 @ A0. Refuse it rather than silently
    # evaluating the wrong weights.
    absorbed_marker = os.path.join(model_dir, "absorbed_init.json")
    if os.path.isfile(absorbed_marker):
        raise ValueError(
            f"{model_dir} is a raw checkpoint from a run with an absorbed LoRA init, "
            f"so it does not reconstruct the trained model on its own. Convert it "
            f"first:\n    python scripts/iglu_delta_adapter.py --checkpoint {model_dir}"
        )

    from peft import PeftModel

    with open(adapter_cfg_path) as f:
        base_name = json.load(f)["base_model_name_or_path"]
    base = AutoModelForCausalLM.from_pretrained(base_name, **kwargs)

    # Deliberately NOT merged. These runs move the weights by ~1.5e-5 std while
    # bf16 resolution at this weight scale is ~2.9e-5, so folding the adapter
    # into the backbone rounds most of the training signal away (measured: it
    # shifts forget cross-entropy by ~0.9 nats). Kept as an adapter, the low-rank
    # term is evaluated in fp32 and the model is faithful.
    model = PeftModel.from_pretrained(base, model_dir)
    print(f"[load_model] loaded adapter {model_dir} on base {base_name} (unmerged)")
    return model


def load_tokenizer(tokenizer_dir: str, **kwargs):
    return AutoTokenizer.from_pretrained(tokenizer_dir, **kwargs)
