#!/bin/bash

export MASTER_PORT=$(python -c "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1]); s.close()")
echo "Master Port: $MASTER_PORT"

models=(
    # "Llama-3.2-1B-Instruct"
    # "Llama-3.2-3B-Instruct"
    "Llama-3.1-8B-Instruct"
)
trainers_experiments=(
    "GradAscent unlearn/tofu/default.yaml"
    # "GradDiff unlearn/tofu/default.yaml"
    # "GradAscent unlearn/tofu/default.yaml"
    # "GradDiff unlearn/tofu/default.yaml"
    "NPO unlearn/tofu/default.yaml"
    # "DPO unlearn/tofu/idk.yaml"
    # "RMU  unlearn/tofu/default.yaml"
    # "DPO unlearn/tofu/idk.yaml"
    # "RMU  unlearn/tofu/default.yaml"
    "SimNPO unlearn/tofu/default.yaml"
)
splits=(
    "forget01 holdout01 retain99"
    "forget05 holdout05 retain95"
    "forget10 holdout10 retain90"
)


per_device_train_batch_size=32 # on two gpus would make effective batch size 32
gradient_accumulation_steps=8


########################################################################################################################
########################################### Unlearn TOFU models ########################################################
########################################################################################################################


for split in "${splits[@]}"; do
    forget_split=$(echo $split | cut -d' ' -f1)
    holdout_split=$(echo $split | cut -d' ' -f2)
    retain_split=$(echo $split | cut -d' ' -f3)

    for model in "${models[@]}"; do
        for trainer_experiment in "${trainers_experiments[@]}"; do
            trainer=$(echo $trainer_experiment | cut -d' ' -f1)
            experiment=$(echo $trainer_experiment | cut -d' ' -f2)
            
            task_name=tofu_${model}_${forget_split}_${trainer} 
            model_path=open-unlearning/tofu_${model}_full
            echo ${task_name}: Unlearning ${model_path} using ${trainer}

            # # Unlearn
            # # # CUDA_VISIBLE_DEVICES=0,10,1 accelerate launch --config_file configs/accelerate/default_config.yaml --main_process_port $MASTER_PORT \
            # CUDA_VISIBLE_DEVICES=5 python src/train.py --config-name=unlearn.yaml \
            # experiment=${experiment} \
            # trainer=${trainer} \
            # task_name=${task_name} \
            # model=${model} \
            # forget_split=${forget_split} \
            # retain_split=${retain_split} \
            # model.model_args.pretrained_model_name_or_path=${model_path} \
            # retain_logs_path=saves/eval/tofu_${model}_${retain_split}/TOFU_EVAL.json \
            # trainer.args.per_device_train_batch_size=$per_device_train_batch_size \
            # trainer.args.learning_rate=2e-4 \
            # trainer.args.gradient_accumulation_steps=$gradient_accumulation_steps \
            # trainer.args.ddp_find_unused_parameters=true \
            # trainer.args.gradient_checkpointing=false \
            # model.peft.enabled=true \
            # model.peft.lora.r=64 \
            # paths.output_dir=saves/unlearn/lr_2e-4_lora_r_64/${task_name}/evals \

            # Eval: use TOFU eval experiment, correct base model, and adapters
            CUDA_VISIBLE_DEVICES=4 python src/eval.py \
            experiment=eval/tofu/default \
            forget_split=${forget_split} \
            holdout_split=${holdout_split} \
            model=${model} \
            task_name=${task_name} \
            model.model_args.pretrained_model_name_or_path=${model_path} \
            model.adapter_path=saves/unlearn/${task_name}/checkpoint-250 \
            eval.tofu.overwrite=true \
            paths.output_dir=saves/unlearn/${task_name}/evals \
            retain_logs_path=saves/eval/tofu_${model}_${retain_split}/TOFU_EVAL.json

        done
    done
done