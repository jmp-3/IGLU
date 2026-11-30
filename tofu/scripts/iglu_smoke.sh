#!/bin/bash

# Simple smoke test for IGLU initialization on a tiny run.

MODEL="Llama-3.2-3B-Instruct"
TRAINER="SimNPO"

CUDA_VISIBLE_DEVICES=5 python src/train.py --config-name=unlearn.yaml \
  model=${MODEL} \
  trainer=${TRAINER} \
  model.peft.enabled=true \
  model.peft.lora.lora_init=IGLU \
  model.peft.lora.iglu_decomposition=lora_ga \
  model.peft.lora.iglu_scale=None \
  trainer.args.num_train_epochs=3 \
  task_name=iglu_smoke_${MODEL}_${TRAINER}
