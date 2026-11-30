import hydra
from omegaconf import DictConfig
from data import get_data, get_collators
from model import get_model, get_backbone_and_tokenizer, LoraConfig, get_peft_model
from trainer import load_trainer
from evals import get_evaluators
from trainer.utils import seed_everything
from model.iglu import compute_lora_iglu_inits, apply_lora_iglu_inits

import torch

def inject_iglu_initialization_state(trainer):
    """
    Forces the Trainer to initialize the optimizer state to 
    preserve gradient direction 
    and magnitude for the first update.
    
    Args:
        trainer: An instantiated transformers.Trainer object.
        
    Returns:
        The modified trainer object.
    """
    # 1. Ensure the optimizer exists.
    # HF Trainer initializes it lazily. We force creation now so we can edit it.
    if trainer.optimizer is None:
        print("Optimizer not found. Forcing creation...")
        optimizer = trainer.create_optimizer()
        
    # optimizer = trainer.optimizer
    
    # # 2. Iterate through all parameters managed by the optimizer
    for group in optimizer.param_groups:

        for p in group['params']:

            if p.requires_grad:
                # print(p.name if hasattr(p, 'name') else "no attribute name")
                # Access (or create) the state dictionary for this parameter
                state = optimizer.state[p]
                        
                # 1. Kill Momentum (no historical velocity)
                state['exp_avg'] = torch.zeros_like(p) 
                
                # 2. Linearize Variance (Uniform scaling preserves direction)
                # Using 1.0 makes Adam behave like SGD with LR = group['lr']
                state['exp_avg_sq'] = torch.full_like(p, 1e-8)

                state['step'] = 0  # Reset step count

    return trainer

@hydra.main(version_base=None, config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig):
    """Entry point of the code to train models
    Args:
        cfg (DictConfig): Config to train
    """
    seed_everything(cfg.trainer.args.seed)
    mode = cfg.get("mode", "train")
    model_cfg = cfg.model
    template_args = model_cfg.template_args
    assert model_cfg is not None, "Invalid model yaml passed in train config."
    # Build backbone model (no PEFT/LoRA yet). We always run IGLU on this
    # original model before attaching any PEFT/LoRA adapters.
    model, tokenizer = get_backbone_and_tokenizer(model_cfg)
    # Ensure model is on GPU before any flash-attn or IGLU usage
    model = model.to("cuda")
    for key, value in model_cfg.items():
        print(f"{key}: {value}")
    # Load Dataset
    data_cfg = cfg.data
    print(data_cfg)
    for key, value in data_cfg.items():
        print(f"{key}: {value}")
    # assert False

    data = get_data(
        data_cfg, mode=mode, tokenizer=tokenizer, template_args=template_args
    )

    # Configure PEFT / LoRA (and optional IGLU initialization)
    peft_cfg = getattr(model_cfg, "peft", None)
    if peft_cfg is not None:
        lora_cfg = peft_cfg.get("lora")
        lora_init_mode = lora_cfg.get("lora_init", "default")

        # If a IGLU init is requested, we require PEFT to be enabled and
        # the mode to be "unlearn". We never silently fall back to the
        # default LoRA init in this case.
        if lora_init_mode == "IGLU":
            if not peft_cfg.get("enabled", False):
                raise ValueError(
                    "IGLU requested via model.peft.lora.lora_init='IGLU' "
                    "but model.peft.enabled is False. Either enable PEFT or "
                    "change lora_init."
                )
            if mode != "unlearn":
                raise ValueError(
                    f"IGLU initialization is only supported in 'unlearn' mode, "
                    f"but mode='{mode}' was provided. Either switch mode or "
                    f"change lora_init."
                )

        if peft_cfg.get("enabled", False):
            if LoraConfig is None or get_peft_model is None:
                raise ImportError(
                    "peft is not installed. Please add 'peft' to requirements "
                    "and install it to use PEFT unlearning."
                )

            lora_args = dict(peft_cfg.get("lora"))
            r = lora_args.get("r")
            lora_alpha = lora_args.get("alpha")
            lora_dropout = lora_args.get("dropout")
            bias = lora_args.get("bias", "none")
            task_type = lora_args.get("task_type", "CAUSAL_LM")
            target_modules = lora_args.get("target_modules")
            user_rslora = lora_args.get("use_rslora")

            if target_modules is not None:
                try:
                    target_modules = list(target_modules)
                except TypeError:
                    target_modules = [target_modules]

            # If requested, run IGLU on the **backbone** before attaching
            # any LoRA adapters. This computes and caches A/B inits keyed by
            # canonical backbone layer names.
            if lora_init_mode == "IGLU" and mode == "unlearn":
                forget_split = getattr(cfg, "forget_split", "forget")
                retain_split = getattr(cfg, "retain_split", "retain")
                trainer_cfg = cfg.trainer
                handler = str(trainer_cfg.get("handler", "")).lower()
                if "simnpo" in handler:
                    iglu_loss_type = "simnpo_gdr"
                elif "npo" in handler:
                    iglu_loss_type = "npo_gdr"
                else:
                    iglu_loss_type = "ga_gdr"
                iglu_method_args = dict(trainer_cfg.get("method_args", {}))
                
                compute_lora_iglu_inits(
                    model=model,
                    tokenizer=tokenizer,
                    model_cfg=model_cfg,
                    data_cfg=data_cfg,
                    template_args=template_args,
                    forget_split=forget_split,
                    retain_split=retain_split,
                    loss_type=iglu_loss_type,
                    method_args=iglu_method_args,
                )

            # Now attach PEFT/LoRA adapters to the backbone.
            lora_config = LoraConfig(
                r=r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                bias=bias,
                task_type=task_type,
                target_modules=target_modules,
                use_rslora=user_rslora,
            )
            model = get_peft_model(model, lora_config)

            # If IGLU is requested, load cached A/B inits computed on the
            # backbone and write them into the freshly-created LoRA modules.
            if lora_init_mode == "IGLU" and mode == "unlearn":
                forget_split = getattr(cfg, "forget_split", "forget")
                retain_split = getattr(cfg, "retain_split", "retain")
                trainer_cfg = cfg.trainer
                handler = str(trainer_cfg.get("handler", "")).lower()
                if "simnpo" in handler:
                    iglu_loss_type = "simnpo_gdr"
                elif "npo" in handler:
                    iglu_loss_type = "npo_gdr"
                else:
                    iglu_loss_type = "ga_gdr"

                iglu_method_args = dict(trainer_cfg.get("method_args", {}))

                apply_lora_iglu_inits(
                    model=model,
                    model_cfg=model_cfg,
                    data_cfg=data_cfg,
                    template_args=template_args,
                    forget_split=forget_split,
                    retain_split=retain_split,
                    loss_type=iglu_loss_type,
                    method_args=iglu_method_args,
                )

            # Freeze backbone, train only LoRA adapters
            for name, param in model.named_parameters():
                if "lora_" in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False

            # After attaching adapters, verify trainable parameters
            for name, param in model.named_parameters():
                if "lora_" in name:
                    if not param.requires_grad:
                        raise RuntimeError(f"LoRA parameter {name} is not set to trainable!")
                else:
                    if param.requires_grad:
                        raise RuntimeError(f"Non-LoRA parameter {name} is unexpectedly trainable!")

            # Verify that backbone parameters are frozen
            for name, param in model.named_parameters():
                if "lora_" not in name and param.requires_grad:
                    raise RuntimeError(f"Backbone parameter {name} is unexpectedly trainable! Ensure the backbone is frozen.")

            print("All LoRA parameters are correctly set to trainable.")
            print("Backbone parameters are correctly frozen.")

    # Load collator
    collator_cfg = cfg.collator
    collator = get_collators(collator_cfg, tokenizer=tokenizer)

    # Get Trainer
    trainer_cfg = cfg.trainer
    assert trainer_cfg is not None, ValueError("Please set trainer")

    # Get Evaluators
    evaluators = None
    eval_cfgs = cfg.get("eval", None)
    if eval_cfgs:
        evaluators = get_evaluators(
            eval_cfgs=eval_cfgs,
            template_args=template_args,
            model=model,
            tokenizer=tokenizer,
        )
        
    print(trainer_cfg)
    trainer, trainer_args = load_trainer(
        trainer_cfg=trainer_cfg,
        model=model,
        train_dataset=data.get("train", None),
        eval_dataset=data.get("eval", None),
        tokenizer=tokenizer,
        data_collator=collator,
        evaluators=evaluators,
        template_args=template_args,
    )

    if lora_cfg.get("iglu_warm_start_adam", False):
        print("Injecting Adam optimizer state for IGLU warm start...")
        trainer = inject_iglu_initialization_state(trainer)

    if trainer_args.do_train:
        trainer.train()
        trainer.save_state()
        trainer.save_model(trainer_args.output_dir)

    if trainer_args.do_eval:
        trainer.evaluate(metric_key_prefix="eval")

    # Add hooks to confirm inference uses adapters
    def hook(module, input, output):
        print(f"Adapter {module} used during inference.")

    for name, module in model.named_modules():
        if "lora_" in name:
            module.register_forward_hook(hook)

    print("Hooks added to verify adapter usage during inference.")


if __name__ == "__main__":
    main()
