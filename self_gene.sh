#!/bin/bash
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TORCH_USE_CUDA_DSA=1
export SEED=114514

training_task="gsm8k"
base_model_path="the path to base model"
OUTPUT_DIR="./${training_task}"
accelerate launch --config_file "your_accelerate_config_path" self_generate.py \
  --mode "base" \
  --model_name_or_path "$base_model_path" \
  --peft_model_path "" \
  --dataset_name "$training_task" \
  --data_path "" \
  --valid_data_path "" \
  --eval_data_path "" \
  --data_filter_mode "" \
  --filter_base_model_path "" \
  --bf16 True \
  --output_dir "$OUTPUT_DIR" \
  --filter_model_lr 1e-5 \
  --uncertainty_th 1.0 \
  --num_train_epochs 1 \
  --filter_training_batch_size 8 \
  --valid_batch_size 16 \
  --filter_training_epochs 30 \
  --per_device_train_batch_size 6 \
  --per_device_eval_batch_size 8 \
  --gradient_accumulation_steps 1 \
  --evaluation_strategy "no" \
  --save_strategy "steps" \
  --save_steps 1000 \
  --save_total_limit 10 \
  --learning_rate 3e-4 \
  --weight_decay 0.1 \
  --adam_beta2 0.95 \
  --warmup_ratio 0.01 \
  --lr_scheduler_type "cosine" \
  --logging_steps 1 \
  --report_to "none" \
  --model_max_length 2048 \
  --lazy_preprocess False \
  --use_lora True \
  --gradient_checkpointing True

exit 0
# If you use fp16 instead of bf16, you should use deepspeed
# --fp16 True --deepspeed finetune/ds_config_zero2.json