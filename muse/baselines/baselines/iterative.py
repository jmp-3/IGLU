import os

import random
import numpy as np

from .utils import load_model_and_tokenizer, load_model
from .lora_init import (
    run_iglu_initialization_staged,
    IgluConfig,
    apply_lora_init,
    make_iglu_cache_key,
    load_inits_from_cache,
    ZERO_B_DECOMPOSITIONS,
    _adapter_key,
)
from .lora_delta import (
    build_delta_state_dict,
    delta_adapter_config,
    save_delta_adapter,
    write_absorbed_marker,
)
from .atomic_io import make_staging_dir, publish_dir, staged_dir
from .dataset import ForgetRetainDataset

from peft import LoraConfig, get_peft_model

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.cuda import device_count
from torch.optim import AdamW

import transformers
from transformers import Trainer, AutoModelForCausalLM, TrainingArguments, get_scheduler, TrainerCallback
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
import shutil

import weakref

import wandb
from .config import make_quantization_config

# Safe optional import of custom AdamL1 optimizer
try:
    from adaml1.AdamL1 import AdamL1  # project-local optimizer
except ImportError:  # pragma: no cover
    AdamL1 = None

from .contrastive_loss import TripletLoss

def set_seed(seed: int = 42):
    """
    Set random seed for Python, NumPy, PyTorch (CPU & CUDA),
    plus enforce deterministic CuDNN.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def find_all_linear_names(model):
    """
    Finds all linear layers in the model for LoRA adaptation.
    """
    cls = torch.nn.Linear
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])
    if 'lm_head' in lora_module_names:  # Exclude lm_head for 16-bit precision
        lora_module_names.remove('lm_head')

    return list(lora_module_names)


class _AbsorbedCheckpointMarker(TrainerCallback):
    """Stamp every checkpoint of an absorbed run as not-loadable-on-its-own.

    Trainer writes adapter-only checkpoints. When the init has been absorbed into
    the frozen backbone, such an adapter reconstructs the wrong model if it is
    loaded on the stock base weights, and nothing in the checkpoint says so.
    """

    def __init__(self, provenance: dict):
        self._provenance = provenance

    def on_save(self, args, state, control, **kwargs):
        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        write_absorbed_marker(ckpt_dir, self._provenance)


def _save_final_model(model, tokenizer, trainer, out_dir: str, lora_args,
                      inits=None, provenance=None) -> None:
    """Write the run's result in a form that can actually be loaded back.

    `trainer.save_model` writes `trainer.model` -- the PeftModel wrapper -- so
    after `merge_and_unload()` it used to serialize an adapter that no longer
    existed and produce a 40-byte adapter_model.safetensors, losing the run.

    With an absorbed init the trained model is
        W_base - s * B0 @ A0 + s * B_t @ A_t ,
    so neither the raw adapter nor the base model reconstructs it alone. Save the
    two low-rank terms stacked into one rank-2r delta adapter instead: it applies
    to the stock base weights, every eval shares one copy of them, and the run
    costs ~1.3 GB rather than a 13 GB merged backbone.
    """
    # Crash-safe: every branch writes into a staging dir beside out_dir and is
    # published as a unit. out_dir usually already exists (it holds the
    # checkpoint-N dirs), so publication is file-by-file with the file each
    # loader treats as "this is a model" moved last: config.json for a full
    # model, adapter_config.json for a plain adapter, iglu_delta.json for a
    # delta adapter. A kill or ENOSPC mid-save therefore leaves either the
    # previous state or a complete one, never a truncated safetensors that
    # eval.py would happily load.
    if lora_args is None:
        with staged_dir(out_dir, publish_last=("config.json",)) as staging:
            trainer.save_model(staging)
        return

    if not inits:
        # Plain LoRA: nothing was absorbed, the adapter stands on its own.
        with staged_dir(out_dir, publish_last=("adapter_config.json",)) as staging:
            model.save_pretrained(staging)
            if tokenizer is not None:
                tokenizer.save_pretrained(staging)
        print(f"[save] adapter written to {out_dir}")
        return

    from peft import get_peft_model_state_dict

    adapter = _adapter_key(model) if hasattr(model, "peft_config") else "default"
    trained_sd = get_peft_model_state_dict(model, adapter_name=adapter)
    src_cfg = _peft_config_to_dict(model.peft_config[adapter])

    delta_sd = build_delta_state_dict(trained_sd, inits)
    delta_cfg = delta_adapter_config(src_cfg)
    with staged_dir(out_dir, publish_last=("adapter_config.json", "iglu_delta.json")) as staging:
        save_delta_adapter(staging, delta_sd, delta_cfg, provenance or {})
        if tokenizer is not None:
            tokenizer.save_pretrained(staging)
    size = sum(v.numel() * v.element_size() for v in delta_sd.values()) / 1e9
    print(
        f"[save] delta adapter written to {out_dir} "
        f"(r={delta_cfg['r']}, alpha={delta_cfg['lora_alpha']}, {size:.2f} GB)"
    )


def _register_absorbed_marker(trainer, inits, provenance) -> None:
    """Only absorbed runs need their checkpoints flagged."""
    if inits:
        trainer.add_callback(_AbsorbedCheckpointMarker(provenance))


def _peft_config_to_dict(peft_config) -> dict:
    """JSON-safe view of a LoraConfig (target_modules is a set)."""
    cfg = {}
    for k, v in peft_config.to_dict().items():
        if isinstance(v, set):
            v = sorted(v)
        cfg[k] = v
    return cfg


def unlearn(
    model_dir: str,
    data_file: str,
    out_dir: str,
    retain_data_file: str | None = None,
    loss_type: str = 'ga',
    max_len: int = 4096,
    tokenizer_dir: str | None = None,
    resume_from_checkpoint: bool = False,
    training_args: dict = None,
    lora_args: dict = None,
    adam_l1: bool = False,
    cache_dir: str | None = None,
    retain_loss_weight: float = 1.0,
    simnpo_beta: float = 0.75,
    backbone_quantization: str = "llm.int8",
    # IGLU init options
    lora_init: str = "default",
    lora_init_cache_dir: str | None = None,
    lora_init_force_recompute: bool = False,
    lora_init_eta: float | None = None,
    lora_init_gamma: float | None = None,
    lora_init_rank: int | None = None,
    lora_init_grad_accum_steps: int | None = None,
    lora_init_max_batches: int | None = None,
    lora_init_conflict_mode: str | None = None,
    lora_init_projection_mode: str | None = None,
    lora_init_decomposition: str | None = None,
    lora_init_i_type: str | None = None,
    lora_init_i_scaler: str | None = None,
    lora_init_importance_file: str | None = None,
    lora_init_scale: str | None = None,
    seed: int = 42,
):

    if 'gd' in loss_type:
        assert retain_data_file is not None, "Retain data must be specified for grad_diff."

    # Seeds everything drawn before the Trainer starts: PEFT's Kaiming init of A
    # on a `default` LoRA init, and any torch RNG use in the IGLU pipeline. The
    # Trainer's own data-order RNG is seeded separately via training_args below.
    # The IGLU cache key does NOT include the seed: the init gradient is
    # estimated over the forget/retain files in file order (no shuffling), so it
    # is seed-independent and one cached init serves every seed.
    set_seed(seed)
    # Quantize frozen backbone only when using LoRA; otherwise, no quantization
    quant_config = make_quantization_config(backbone_quantization) if lora_args is not None else None

    print("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer(
        model_dir,
        tokenizer_dir=tokenizer_dir,
        quantization_config=quant_config,
        cache_dir=cache_dir
    )

    print("Loading ref...")
    ref_model = (
        load_model(model_dir, quantization_config=quant_config, cache_dir=cache_dir)
        if any(x in loss_type for x in ['kl', 'npo', 'triplet', 'rce']) and 'simnpo' not in loss_type
        else None
    )

    # Optional: IGLU initialization before wrapping with LoRA
    precomputed_inits = None
    iglu_key = None
    iglu_provenance = {}
    target_suffixes = find_all_linear_names(model)
    
    if lora_args is not None and lora_init == "IGLU":
        print("Running IGLU initialization...")
        # Configure IGLU
        r_use = lora_init_rank if lora_init_rank is not None else lora_args["r"]
        # Prepare a ref model for KL / NPO losses if needed by the chosen loss_type
        # ref_model_for_iglu = (
        #     load_model(model_dir, quantization_config=quant_config, cache_dir=cache_dir)
        #     if any(x in loss_type for x in ['kl', 'npo', 'triplet', 'rce'])
        #     else None
        # )
        cfg = IgluConfig(
            r=r_use,
            eta=lora_init_eta if lora_init_eta is not None else 1.0,
            gamma=lora_init_gamma if lora_init_gamma is not None else 1.0,
            grad_accum_steps=lora_init_grad_accum_steps if lora_init_grad_accum_steps is not None else max(1, training_args.get("gradient_accumulation_steps", 1)),
            max_batches=lora_init_max_batches,
            conflict_mode=lora_init_conflict_mode if lora_init_conflict_mode is not None else "per_layer",
            projection_mode=lora_init_projection_mode if lora_init_projection_mode is not None else "only_if_conflict",
            cache_dir=lora_init_cache_dir,
            force_recompute=lora_init_force_recompute,
            decomposition=lora_init_decomposition,
            i_type=lora_init_i_type,
            i_scaler=lora_init_i_scaler,
            scale=lora_init_scale,
            importance_file=lora_init_importance_file,
            # Propagate training loss config so IGLU uses identical losses when estimating grads
            loss_type=loss_type,
            retain_loss_weight=retain_loss_weight,
            simnpo_beta=simnpo_beta,
            npo_beta=0.1,
            ref_model=ref_model,
        )
        tokenizer_id = tokenizer_dir if tokenizer_dir is not None else model_dir
        # Computed unconditionally: the key also goes into the artifacts written
        # at the end of the run, so a checkpoint can name the init it was
        # trained against.
        if cfg.cache_dir is not None:
            iglu_key = make_iglu_cache_key(
                cfg,
                model_id=model_dir,
                tokenizer_id=tokenizer_id,
                forget_file=data_file,
                retain_file=retain_data_file,
                max_len=max_len,
                target_suffixes=target_suffixes,
            )

        # Try to load from cache first (avoid loading model or running init if available)
        print("decomposition:", cfg.decomposition)
        if cfg.cache_dir is not None and not cfg.force_recompute:
            print("loading inits from cache")
            print("key", iglu_key)

            precomputed_inits = load_inits_from_cache(cfg.cache_dir, iglu_key)

        # If not found (or recompute forced), run initialization now
        if precomputed_inits is None:
            print("No cached inits found, running IGLU initialization computation...")
            # Build a non-quantized init model on GPU only when needed
            # init_model = load_model(
            #     model_dir,
            #     quantization_config=None,
            #     cache_dir=cache_dir
            # )
            per_device_bs = training_args.get("per_device_train_batch_size", 1)

            print("Starting IGLU init computation...")
            precomputed_inits = run_iglu_initialization_staged(
                init_model=model,
                tokenizer=tokenizer,
                forget_file=data_file,
                retain_file=retain_data_file,
                max_len=max_len,
                per_device_batch_size=per_device_bs,
                target_suffixes=target_suffixes,
                cfg=cfg,
                model_id=model_dir,
                tokenizer_id=tokenizer_id,
            )

            # free init model to release memory
            # del init_model
            # torch.cuda.empty_cache()

            # Optionally reload from cache to match low-memory usage pattern
            if cfg.cache_dir is not None:
                key = make_iglu_cache_key(
                    cfg,
                    model_id=model_dir,
                    tokenizer_id=tokenizer_id,
                    forget_file=data_file,
                    retain_file=retain_data_file,
                    max_len=max_len,
                    target_suffixes=target_suffixes,
                )
                print("reloading from cache after computation")
                print("key", key)
                precomputed_inits = load_inits_from_cache(cfg.cache_dir, key) or precomputed_inits

    # Apply LoRA if specified (now, after potential precomputed inits)
    if lora_args is not None:
        print("lora args is not none")
        print([f"{key}, {val}" for key, val in lora_args.items()])
        lora_config = LoraConfig(
            r=lora_args["r"],
            lora_alpha=lora_args["alpha"],
            target_modules=target_suffixes,
            lora_dropout=lora_args["dropout"],
            bias="none",
            task_type="CAUSAL_LM"
        )
        model = get_peft_model(model, lora_config)
        # If we have IGLU inits, write them now before compiling/optimizers
        if precomputed_inits is not None:
            num_written = apply_lora_init(
                peft_model=model,
                inits=precomputed_inits,
                lora_alpha=lora_args["alpha"],
                r=lora_args["r"],
                eta=lora_init_eta if lora_init_eta is not None else 1.0,
                decomposition=lora_init_decomposition,
            )
            # Never silently fall back to the default LoRA init: if the init
            # keys did not reach the PEFT modules the run is meaningless.
            if num_written == 0:
                raise RuntimeError(
                    "IGLU inits were loaded but no LoRA modules were updated. "
                    "Check that PEFT is enabled and that target_modules match "
                    "the IGLU init keys."
                )
            if num_written != len(precomputed_inits):
                raise RuntimeError(
                    f"IGLU applied {num_written} inits but {len(precomputed_inits)} "
                    f"were provided; refusing to train on a partially-initialized model."
                )
            if lora_init_decomposition in ZERO_B_DECOMPOSITIONS:
                # B == 0, so nothing was absorbed and the adapter is self-contained.
                precomputed_inits = None
            else:
                iglu_provenance = {
                    "base_model": model_dir,
                    "iglu_cache_dir": lora_init_cache_dir,
                    "iglu_cache_key": iglu_key,
                    "decomposition": lora_init_decomposition,
                    "scale": lora_init_scale,
                    "projection_mode": lora_init_projection_mode,
                    "conflict_mode": lora_init_conflict_mode,
                    "source_r": lora_args["r"],
                    "source_lora_alpha": lora_args["alpha"],
                }
        model.enable_input_require_grads()
        model.print_trainable_parameters()

        # Print trainable parameters
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Trainable parameters: {trainable_params} / {total_params} ({trainable_params / total_params:.2%})")
    # assert False
    # Reuse ref model if already loaded for IGLU initialization, else load if needed for training losses

    dataset = ForgetRetainDataset(
        data_file,
        tokenizer=tokenizer,
        retain_file_path=retain_data_file,
        max_len=max_len
    )

    if device_count() == 0:
        raise ValueError("Device not detected!")

    training_args["output_dir"] = out_dir
    # HF Trainer shuffles the train set from args.seed (and data_seed, which
    # defaults to it). Without this every seed would see the same batch order and
    # only the LoRA init (vanilla arm) would actually vary.
    training_args["seed"] = seed

    training_args = transformers.TrainingArguments(**training_args)

    # Compile after LoRA wrapping and potential init application
    torch.compile(model, mode="reduce-overhead", fullgraph=True)
    torch.compile(ref_model, mode="reduce-overhead", fullgraph=True)

    # Select the optimizer
    if adam_l1:
        if AdamL1 is None:
            print("AdamL1 requested but not available; falling back to AdamW.")
        else:
            print("Using custom AdamL1 optimizer")
            optimizer = AdamL1(model.parameters(), lr=training_args.learning_rate, weight_decay=training_args.weight_decay)
            trainer = IterativeUnlearner(
                model=model,
                ref_model=ref_model,
                tokenizer=tokenizer,
                train_dataset=dataset,
                args=training_args,
                data_collator=dataset.get_collate_fn(),
                loss_type=loss_type,
                retain_loss_weight=retain_loss_weight,
                simnpo_beta=simnpo_beta,
                optimizers=(optimizer, None)
            )
            model.config.use_cache = False  # ensure set before return path
            _register_absorbed_marker(trainer, precomputed_inits, iglu_provenance)
            trainer.train(resume_from_checkpoint=resume_from_checkpoint)
            _save_final_model(model, tokenizer, trainer, out_dir, lora_args,
                              inits=precomputed_inits, provenance=iglu_provenance)
            return  # early exit after training with AdamL1
    else:
        print("Using default optimizers")
        optimizer = AdamW(model.parameters(), lr=training_args.learning_rate, weight_decay=training_args.weight_decay)

        trainer = IterativeUnlearner(
            model=model,
            ref_model=ref_model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            args=training_args,
            data_collator=dataset.get_collate_fn(),
            loss_type=loss_type,
            retain_loss_weight=retain_loss_weight,
            simnpo_beta=simnpo_beta,
            optimizers=(optimizer, None)
        )

    model.config.use_cache = False  # silence the warnings.
    _register_absorbed_marker(trainer, precomputed_inits, iglu_provenance)
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    _save_final_model(model, tokenizer, trainer, out_dir, lora_args,
                      inits=precomputed_inits, provenance=iglu_provenance)



class IterativeUnlearner(Trainer):
    """Source: https://github.com/locuslab/tofu/blob/main/dataloader.py
    """

    def _save_checkpoint(self, model, trial, metrics=None):
        """Stage the checkpoint, then rename it into place as one unit.

        Trainer writes straight into checkpoint-N (transformers 4.40 has no
        staging step), so a kill or a full disk mid-save leaves a directory
        that looks like a checkpoint and holds a truncated
        adapter_model.safetensors. The grid scripts pick the highest checkpoint
        number, so that is exactly what they would hand to eval.

        Here the parent is pointed at a staging directory beside the run dir.
        It writes checkpoint-N in there, the absorbed-init marker is added
        while the directory is still private, every file is fsynced, and the
        finished directory is renamed to its real name. Readers see nothing or
        a complete checkpoint. save_total_limit rotation is then re-run against
        the real run dir, so the previous checkpoint is only deleted once the
        new one is fully visible. The parent's own rotation call only ever saw
        the staging dir and was a no-op.
        """
        run_dir = self._get_output_dir(trial=trial)
        name = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
        final = os.path.join(run_dir, name)
        staging_root = make_staging_dir(final)
        staged = os.path.join(staging_root, name)

        self._get_output_dir = lambda trial=None: staging_root  # instance attr shadows the method
        try:
            super()._save_checkpoint(model, trial, metrics=metrics)
        except BaseException:
            shutil.rmtree(staging_root, ignore_errors=True)
            raise
        finally:
            del self._get_output_dir

        if not os.path.isdir(staged):
            shutil.rmtree(staging_root, ignore_errors=True)
            return  # nothing was saved on this rank

        # The marker must be inside the directory *before* it becomes visible:
        # an absorbed checkpoint without it loads as a plain adapter and
        # evaluates the wrong weights. The on_save callback writes it again
        # afterwards, atomically and idempotently.
        for cb in self.callback_handler.callbacks:
            if isinstance(cb, _AbsorbedCheckpointMarker):
                write_absorbed_marker(staged, cb._provenance)

        if os.path.isdir(final):
            # Resuming over an existing checkpoint of the same step: move the
            # old one aside so the rename below stays a single atomic step.
            # Dot-prefixed so neither Trainer's `checkpoint-*` glob nor the grid
            # scripts' pick_last_ckpt can see it if the rmtree is interrupted.
            old = os.path.join(run_dir, f".replaced-{name}-{os.getpid()}")
            os.rename(final, old)
            shutil.rmtree(old, ignore_errors=True)
        publish_dir(staged, final)
        shutil.rmtree(staging_root, ignore_errors=True)

        if self.state.best_model_checkpoint and self.state.best_model_checkpoint.startswith(staging_root):
            self.state.best_model_checkpoint = final
        if self.args.should_save:
            self._rotate_checkpoints(use_mtime=False, output_dir=run_dir)

    def __init__(self, *args,
                 loss_type: str = 'ga',
                 ref_model: AutoModelForCausalLM | None = None,
                 beta: float = 0.1,
                 retain_loss_weight: float = 1.0,
                 simnpo_beta: float = 0.75,
                 **kwargs):
        self.loss_type = loss_type
        self.ref_model = ref_model
        self.beta = beta    # Only relevant when `'po' in self.loss_type`
        self.retain_loss_weight = retain_loss_weight
        self.simnpo_beta = simnpo_beta

        # Internal accumulators for efficient per-step logging (avg over GPUs and grad-accum)
        self._loss_breakdown = {
            'forget_sum': 0.0,
            'retain_sum': 0.0,
            'total_sum': 0.0,
            'count': 0.0,
            'retain_present': False,
        }

        if ref_model is not None:
            assert any(x in self.loss_type for x in ['po', 'kl', 'triplet', 'rce']) and 'simnpo' not in loss_type
            ref_model = ref_model.eval()

        super().__init__(*args, **kwargs)

        # Register a tiny callback to log once per optimizer step with minimal overhead
        self.add_callback(_LossLoggerCallback(self))


    def compute_loss(self, model, x, return_outputs=False, **kwargs):
        """Source: https://github.com/licong-lin/negative-preference-optimization/blob/main/synthetic/mymodel.py
        """

        ### 1. Run model ###
        x_f, x_r = x
        # Only the triplet loss reads `hidden_states`; keeping every layer's
        # activations around costs ~n_layers * T * d_model per forward otherwise.
        need_hidden = 'triplet' in self.loss_type
        outputs_f = model(
            x_f['input_ids'],
            labels=x_f['labels'] if 'labels' in x_f else x_f['input_ids'].clone(),
            attention_mask=x_f['attention_mask'] if 'attention_mask' in x_f else torch.ones_like(x_f['input_ids'], dtype=torch.bool),
            output_hidden_states=need_hidden
        )
        loss_f = outputs_f.loss

        if any(x in self.loss_type for x in ['gdr', 'klr', 'triplet']):
            outputs_r = model(
                x_r['input_ids'],
                labels=x_r['labels'] if 'labels' in x_r else x_r['input_ids'].clone(),
                attention_mask=x_r['attention_mask'] if 'attention_mask' in x_r else torch.ones_like(x_r['input_ids'], dtype=torch.bool),
                output_hidden_states=need_hidden
            )
            loss_r = outputs_r.loss

        if any(x in self.loss_type for x in ['klf', 'npo', 'triplet', 'rce']) and 'simnpo' not in self.loss_type:
            with torch.no_grad():
                outputs_f_ref = self.ref_model(
                    x_f['input_ids'],
                    labels=x_f['labels'] if 'labels' in x_f else x_f['input_ids'].clone(),
                    attention_mask=x_f['attention_mask'] if 'attention_mask' in x_f else torch.ones_like(x_f['input_ids'], dtype=torch.bool),
                    output_hidden_states=need_hidden
                )

        if any(x in self.loss_type for x in ['klr', 'triplet']):
            with torch.no_grad():
                outputs_r_ref = self.ref_model(
                    x_r['input_ids'],
                    labels=x_r['labels'] if 'labels' in x_r else x_r['input_ids'].clone(),
                    attention_mask=x_r['attention_mask'] if 'attention_mask' in x_r else torch.ones_like(x_r['input_ids'], dtype=torch.bool),
                    output_hidden_states=need_hidden
                )

        ### 2. Compute Loss ###
        loss = 0
        # Track components to log
        forget_component = torch.zeros((), device=loss_f.device, dtype=loss_f.dtype)
        retain_component = torch.zeros((), device=loss_f.device, dtype=loss_f.dtype)
        retain_used = False

        if 'ga' in self.loss_type:
            forget_component = -loss_f
            loss += forget_component

        elif 'npo' in self.loss_type and 'simnpo' not in self.loss_type:
            neg_log_ratio = outputs_f_ref.logits - outputs_f.logits
            forget_component = -F.logsigmoid(self.beta * neg_log_ratio).mean() * 2 / self.beta
            loss += forget_component

        elif 'simnpo' in self.loss_type:
            self.gamma = 0.0
            # SimNPO's forget term is defined on the length-normalized NLL of the
            # forget sequence, i.e. -(1/|y|) log p(y|x). `loss_f` is already that
            # quantity (mean over non-ignored label tokens), so use it directly
            # rather than materializing [B, T, V] tensors for logsigmoid.
            neg_log_ratio = loss_f - self.gamma
            forget_component = -F.logsigmoid(self.simnpo_beta * neg_log_ratio).mean() * 2 / self.simnpo_beta
            loss += forget_component

        elif 'klf' in self.loss_type:
            kl_f = F.kl_div(
                input=outputs_f.logits,
                target=outputs_f_ref.logits,
                reduction = 'batchmean',
                log_target = True
            )
            forget_component = -kl_f
            loss += forget_component

        elif 'rce' in self.loss_type:

            targets = x_f['labels'] if 'labels' in x_f else x_f['input_ids'].clone()
            outputs_f0 = outputs_f_ref
            logits = outputs_f.logits
            logits0 = outputs_f0.logits.detach()
            positions = torch.arange(logits.size(-1), device=logits.device).unsqueeze(0).unsqueeze(0)
            mask = (positions == targets.unsqueeze(-1))
            logits0[mask] = float('-inf')                   # Renormalized
            probs0 = F.softmax(logits0, dim=-1)
            # probs0[mask] = 0.0                            # Not Renormalized
            forget_component = F.cross_entropy(logits, probs0)
            loss += forget_component

        else:
            raise NotImplementedError("Cannot infer the given loss type.")

        if 'gdr' in self.loss_type:
            retain_component = self.retain_loss_weight * loss_r
            loss += retain_component
            retain_used = True



        if 'klr' in self.loss_type:
            kl_r = F.kl_div(
                input=outputs_r.logits,
                target=outputs_r_ref.logits,
                reduction = 'batchmean',
                log_target = True
            )
            retain_component = self.retain_loss_weight * kl_r
            loss += retain_component
            retain_used = True

        if "triplet" in self.loss_type:
            triplet = TripletLoss()
            anchor = outputs_r.hidden_states[-1]
            negative = outputs_f_ref.hidden_states[-1]
            positive = outputs_r_ref.hidden_states[-1]
            loss += triplet(anchor, positive, negative)

        # Accumulate per-micro-step loss components (cheap CPU scalars)
        try:
            self._loss_breakdown['forget_sum'] += float(forget_component.detach().mean().cpu())
            self._loss_breakdown['total_sum'] += float(loss.detach().mean().cpu())
            if retain_used:
                self._loss_breakdown['retain_sum'] += float(retain_component.detach().mean().cpu())
                self._loss_breakdown['retain_present'] = True
            self._loss_breakdown['count'] += 1.0
        except Exception:
            # Best-effort logging; never break training for metrics
            pass

        return (loss, outputs_f) if return_outputs else loss


    def prediction_step(self, model, x, prediction_loss_only: bool, ignore_keys=None):
        input_ids, labels, attention_mask = x
        # forward pass
        with torch.no_grad():
            outputs = model(input_ids, labels=labels, attention_mask=attention_mask)
            logits = outputs.logits
            loss = outputs.loss
        return (loss, logits, labels)


class _LossLoggerCallback(TrainerCallback):
    """Logs averaged forget/retain/total loss once per optimizer step.
    Aggregation covers gradient accumulation micro-steps and all GPUs.
    """

    def __init__(self, trainer: IterativeUnlearner):
        # Store weak ref to avoid cycles
        self._trainer_ref = weakref.ref(trainer)

    def on_step_end(self, args, state, control, **kwargs):
        trainer = self._trainer_ref()
        if trainer is None:
            return
        acc = trainer._loss_breakdown
        if acc['count'] == 0:
            return

        device = next(trainer.model.parameters()).device
        tensor = torch.tensor(
            [acc['forget_sum'], acc['retain_sum'], acc['total_sum'], acc['count'], 1.0 if acc['retain_present'] else 0.0],
            dtype=torch.float32,
            device=device,
        )

        # Reduce across processes if distributed
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

        forget_avg = (tensor[0] / tensor[3]).item()
        total_avg = (tensor[2] / tensor[3]).item()
        retain_flag = tensor[4].item() > 0.5

        logs = {
            'loss/forget': forget_avg,
            'loss/total': total_avg,
        }
        if retain_flag:
            retain_avg = (tensor[1] / tensor[3]).item()
            logs['loss/retain'] = retain_avg

        if trainer.is_world_process_zero():
            trainer.log(logs)

        # Reset accumulators for next step on all processes
        acc['forget_sum'] = 0.0
        acc['retain_sum'] = 0.0
        acc['total_sum'] = 0.0
        acc['count'] = 0.0
        acc['retain_present'] = False
