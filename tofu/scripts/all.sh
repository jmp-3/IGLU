#!/bin/bash

# Shared across all three sweeps below.
rank=64
per_device_train_batch_size=4   # grad_accum=8 -> effective batch size 32
gradient_accumulation_steps=8

models=(
    # "Llama-3.2-1B-Instruct"
    "Llama-3.2-3B-Instruct"
    # "Llama-3.1-8B-Instruct"
)

trainers_experiments=(
    # "GradAscent unlearn/tofu/default.yaml"
    # "GradDiff unlearn/tofu/default.yaml"
    "NPO unlearn/tofu/default.yaml"
    # "DPO unlearn/tofu/idk.yaml"
    # "RMU unlearn/tofu/default.yaml"
    "SimNPO unlearn/tofu/default.yaml"
    "GradDiff unlearn/tofu/default.yaml"
)

splits=(
    "forget10 holdout10 retain90"
    # "forget05 holdout05 retain95"
    # "forget01 holdout01 retain99"
)

########################################################################################################################
########################################### IGLU with gradient projection ##############################################
########################################################################################################################

decompositions=(
    # "default"
    "lora_ga"
    # "random_normal"
    # "random_uniform"
    # "random_arcsine"
    # "eckart_young_scaled"
    # "eckart_young_no_singular_values"
    # "right_singular_vectors"
    # "right_singular_vectors_kaiming"
    # "right_svd_kaiming_random_basis"
    "loram"
)

scales=(
    # "default"
    # "loram"
    # "lora_ga"
    # "ours_low_variance"
    "ours_high_variance"
)

for split in "${splits[@]}"; do
    read -r forget_split holdout_split retain_split <<< "$split"

    for model in "${models[@]}"; do
        for trainer_experiment in "${trainers_experiments[@]}"; do
            read -r trainer experiment <<< "$trainer_experiment"

            for decomp in "${decompositions[@]}"; do
                for scale in "${scales[@]}"; do

                    task_name=tofu_${model}_${forget_split}_${trainer}_iglu_${decomp}_scale_${scale}
                    model_path=open-unlearning/tofu_${model}_full

                    echo ${task_name}: Unlearning ${model_path} using ${trainer} "(decomp=${decomp}, scale=${scale})"

                    CUDA_VISIBLE_DEVICES=1 python src/train.py --config-name=unlearn.yaml \
                        experiment=${experiment} \
                        trainer=${trainer} \
                        task_name=${task_name} \
                        model=${model} \
                        forget_split=${forget_split} \
                        retain_split=${retain_split} \
                        holdout_split=${holdout_split} \
                        model.model_args.pretrained_model_name_or_path=${model_path} \
                        retain_logs_path=saves/eval/tofu_${model}_${retain_split}/TOFU_EVAL.json \
                        trainer.args.per_device_train_batch_size=$per_device_train_batch_size \
                        trainer.args.learning_rate=1e-4 \
                        trainer.args.gradient_accumulation_steps=$gradient_accumulation_steps \
                        trainer.args.gradient_checkpointing=false \
                        trainer.args.eval_on_start=false \
                        model.peft.enabled=true \
                        model.peft.lora.r=$rank \
                        model.peft.lora.use_rslora=false \
                        model.peft.lora.lora_init="IGLU" \
                        model.peft.lora.iglu_decomposition="${decomp}" \
                        model.peft.lora.iglu_scale="${scale}" \
                        model.peft.lora.iglu_grad_project=true \
                        model.peft.lora.iglu_grad_projection_mode=global \
                        model.peft.lora.iglu_grad_clip=false \
                        model.peft.lora.iglu_grad_clip_value=1.5 \
                        model.peft.lora.iglu_grad_max_steps=400 \
                        model.peft.lora.iglu_cache_dir="./iglu_cache" \
                        paths.output_dir=saves/multi_gpu_refactor/lr_1e-4_r${rank}_${trainer}_iglu_d_${decomp}_s_${scale}/${task_name}/evals
                done
            done
        done
    done
done

########################################################################################################################
########################################### IGLU without gradient projection (ablation) ################################
########################################################################################################################

decompositions=(
    # "default"
    "lora_ga"
    # "random_normal"
    # "random_uniform"
    # "random_arcsine"
    # "eckart_young_scaled"
    # "eckart_young_no_singular_values"
    # "right_singular_vectors"
    # "right_singular_vectors_kaiming"
    # "right_svd_kaiming_random_basis"
    # "loram"
)

scales=(
    # "default"
    # "loram"
    # "lora_ga"
    # "ours_low_variance"
    "ours_high_variance"
)

for split in "${splits[@]}"; do
    read -r forget_split holdout_split retain_split <<< "$split"

    for model in "${models[@]}"; do
        for trainer_experiment in "${trainers_experiments[@]}"; do
            read -r trainer experiment <<< "$trainer_experiment"

            for decomp in "${decompositions[@]}"; do
                for scale in "${scales[@]}"; do

                    task_name=tofu_${model}_${forget_split}_${trainer}_iglu_${decomp}_scale_${scale}_no_proj
                    model_path=open-unlearning/tofu_${model}_full

                    echo ${task_name}: Unlearning ${model_path} using ${trainer} "(decomp=${decomp}, scale=${scale}, no projection)"

                    CUDA_VISIBLE_DEVICES=1 python src/train.py --config-name=unlearn.yaml \
                        experiment=${experiment} \
                        trainer=${trainer} \
                        task_name=${task_name} \
                        model=${model} \
                        forget_split=${forget_split} \
                        retain_split=${retain_split} \
                        holdout_split=${holdout_split} \
                        model.model_args.pretrained_model_name_or_path=${model_path} \
                        retain_logs_path=saves/eval/tofu_${model}_${retain_split}/TOFU_EVAL.json \
                        trainer.args.per_device_train_batch_size=$per_device_train_batch_size \
                        trainer.args.learning_rate=1e-4 \
                        trainer.args.gradient_accumulation_steps=$gradient_accumulation_steps \
                        trainer.args.gradient_checkpointing=false \
                        trainer.args.eval_on_start=false \
                        model.peft.enabled=true \
                        model.peft.lora.r=$rank \
                        model.peft.lora.use_rslora=false \
                        model.peft.lora.lora_init="IGLU" \
                        model.peft.lora.iglu_decomposition="${decomp}" \
                        model.peft.lora.iglu_scale="${scale}" \
                        model.peft.lora.iglu_grad_project=false \
                        model.peft.lora.iglu_grad_projection_mode=global \
                        model.peft.lora.iglu_grad_clip=false \
                        model.peft.lora.iglu_grad_clip_value=1.5 \
                        model.peft.lora.iglu_grad_max_steps=400 \
                        model.peft.lora.iglu_cache_dir="./iglu_cache" \
                        paths.output_dir=saves/multi_gpu_refactor/lr_1e-4_r${rank}_${trainer}_iglu_d_${decomp}_s_${scale}_no_proj/${task_name}/evals
                done
            done
        done
    done
done

########################################################################################################################
########################################### Default LoRA baseline (no IGLU) ############################################
########################################################################################################################

for split in "${splits[@]}"; do
    read -r forget_split holdout_split retain_split <<< "$split"

    for model in "${models[@]}"; do
        for trainer_experiment in "${trainers_experiments[@]}"; do
            read -r trainer experiment <<< "$trainer_experiment"

            task_name=tofu_${model}_${forget_split}_${trainer}_lora_default
            model_path=open-unlearning/tofu_${model}_full

            echo ${task_name}: Unlearning ${model_path} using ${trainer} "(default LoRA baseline)"

            CUDA_VISIBLE_DEVICES=1 python src/train.py --config-name=unlearn.yaml \
                experiment=${experiment} \
                trainer=${trainer} \
                task_name=${task_name} \
                model=${model} \
                forget_split=${forget_split} \
                retain_split=${retain_split} \
                holdout_split=${holdout_split} \
                model.model_args.pretrained_model_name_or_path=${model_path} \
                retain_logs_path=saves/eval/tofu_${model}_${retain_split}/TOFU_EVAL.json \
                trainer.args.per_device_train_batch_size=$per_device_train_batch_size \
                trainer.args.learning_rate=1e-4 \
                trainer.args.gradient_accumulation_steps=$gradient_accumulation_steps \
                trainer.args.gradient_checkpointing=false \
                trainer.args.eval_on_start=false \
                model.peft.enabled=true \
                model.peft.lora.r=$rank \
                model.peft.lora.use_rslora=false \
                model.peft.lora.lora_init="default" \
                paths.output_dir=saves/multi_gpu_refactor/lr_1e-4_r${rank}_${trainer}_lora_default/${task_name}/evals
        done
    done
done
