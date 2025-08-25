#!/bin/bash
export NCCL_DEBUG=INFO
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TORCH_NCCL_ENABLE_MONITORING=0
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TORCH_USE_CUDA_DSA=1
export SEED=114514

MODEL_PATH="base model path"
ORDER="descending"
data_task="qasc"
training_task="medmcqa_dental"

DATA_DIR="your_path_storing_data/$data_task"
python "rerank.py" \
  "$DATA_DIR/generated_answer.jsonl" \
  "$DATA_DIR/${training_task}_fim.jsonl" \
  "$DATA_DIR/unlearn_samples.jsonl" \
  "$ORDER"
DATA_PATH="$DATA_DIR/unlearn_samples.jsonl"
DATASET_NAME="$training_task"
OUTPUT_DIR="your_path_storing_models/${training_task}-de-${data_task}-fim-${ORDER}"
accelerate launch --config_file "your_accelerate_config_path" train_unlearning.py \
  --model_name_or_path "$MODEL_PATH" \
  --data_path "$DATA_PATH" \
  --peft_model_path "" \
  --dataset_name "$DATASET_NAME" \
  --temp_data_path "" \
  --valid_data_path "" \
  --eval_data_path "" \
  --bf16 True \
  --remove_unused_columns False \
  --output_dir "$OUTPUT_DIR" \
  --unlearning_alpha 1e-5 \
  --unlearning_portion 0.125 \
  --unlearning_loss "GA" \
  --arrange "" \
  --num_train_epochs 1 \
  --ddp_find_unused_parameters False \
  --per_device_train_batch_size 4 \
  --per_device_eval_batch_size 4 \
  --gradient_accumulation_steps 1 \
  --evaluation_strategy "no" \
  --save_strategy "epoch" \
  --save_only_model True \
  --learning_rate 1e-5 \
  --weight_decay 0.1 \
  --adam_beta2 0.95 \
  --warmup_ratio 0.01 \
  --lr_scheduler_type "cosine" \
  --logging_steps 4 \
  --report_to "none" \
  --model_max_length 800 \
  --lazy_preprocess False \
  --use_lora False \
  --gradient_checkpointing True
dir=$(ls -d "$OUTPUT_DIR"/*/)

accelerate launch --config_file "your_accelerate_config_path" evaluation.py \
  --model_name_or_path "$dir" \
  --mode "base" \
  --peft_model_path "" \
  --dataset_name "${training_task}" \
  --data_path "" \
  --valid_data_path "" \
  --eval_data_path "${training_task}:test" \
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
# If you use fp16 instead of bf16, you should use deepspeed
# --fp16 True --deepspeed finetune/ds_config_zero2.json