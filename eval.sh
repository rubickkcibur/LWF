#!/bin/bash
export CUDA_DEVICE_MAX_CONNECTIONS=1

MODEL_PATH="Your_model_path_to_evaluate"
OUTPUT_DIR="Path_to_save_evaluation_results"
task="gsm8k"
export TORCH_USE_CUDA_DSA=1
export SEED=114514
accelerate launch --config_file "your_accelerate_config_path" evaluation.py \
    --model_name_or_path "$MODEL_PATH" \
    --tokenizer_name "$MODEL_PATH" \
    --mode "base" \
    --peft_model_path "" \
    --dataset_name "${task}" \
    --data_path "" \
    --valid_data_path "" \
    --eval_data_path "${task}:test" \
    --bf16 True \
    --output_dir "$OUTPUT_DIR" \
    --num_train_epochs 1 \
    --per_device_train_batch_size 6 \
    --per_device_eval_batch_size 8 \
    --gradient_accumulation_steps 1 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 1000 \
    --save_total_limit 10 \
    --learning_rate 2e-4 \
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