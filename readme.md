# Graceful Forgetting in Generative Language Models
This is the official code repository for EMNLP 2025 paper "Graceful Forgetting in Generative Language Models"

## Setup

Please first install the required environments by

> _conda create --name LWF --file requirements.txt_

Change the data path in `dataset_processor` to your local dataset path.

## Run

The following process is learning `gsm8k` while unlearning `qasc`

### Self-generate on qasc

```Shell
accelerate launch --config_file "your_accelerate_config_path" self_generate.py \
  --mode "base" \
  --model_name_or_path "base model path" \
  --peft_model_path "" \
  --dataset_name "qasc" \
  --data_path "" \
  --valid_data_path "" \
  --eval_data_path "" \
  --data_filter_mode "" \
  --filter_base_model_path "" \
  --bf16 True \
  --output_dir "samples/qasc" \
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
```

The self-generated samples are in `"samples/qasc"`

### Compute forgetting confidence

Train the base model on gsm8k

```Shell
accelerate launch --config_file "your_accelerate_config_path" train_unlearning.py \
  --model_name_or_path "base model path" \
  --data_path "gsm8k_path" \
  --peft_model_path "" \
  --dataset_name "gsm8k" \
  --temp_data_path "" \
  --valid_data_path "" \
  --eval_data_path "" \
  --bf16 True \
  --remove_unused_columns False \
  --output_dir "model/gsm8k" \
  --unlearning_alpha 0 \
  --unlearning_portion 0 \
  --unlearning_loss "" \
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
```

The model trained on `gsm8k`is in `"model/gsm8k"`

```Bash
python "rank_data.py" \
    "compute_and_store_fisher_weight" \
    "base model path" \
    "model/gsm8k" \
    "gsm8k" \
    "data/gsm8k_fisher_importance.pth" \
    "cuda:0"
```

```Bash
python "rank_data.py" \
    "compute_avg_fisher_info" \
    "base model path" \
    "model/gsm8k" \
    "samples/qasc" \
    "samples/qasc/gsm8k_fim.jsonl" \
    "data/gsm8k_fisher_importance.pth" \
    "cuda:0" \
    "cuda:0" 
```

### LWF train

Rerank data

```Bash
python "rerank.py" \
  "samples/qasc/generated_answer.jsonl" \
  "samples/qasc/gsm8k_fim.jsonl" \
  "samples/qasc/unlearn_samples.jsonl" \
  "descending"
```

Train

```Shell
accelerate launch --config_file "your_accelerate_config_path" train_unlearning.py \
  --model_name_or_path "base model path" \
  --data_path "samples/qasc/unlearn_samples.jsonl" \
  --peft_model_path "" \
  --dataset_name "gsm8k" \
  --temp_data_path "" \
  --valid_data_path "" \
  --eval_data_path "" \
  --bf16 True \
  --remove_unused_columns False \
  --output_dir "models/gsm8k-de-qasc" \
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
```

### Evaluate

``` Shell
accelerate launch --config_file "your_accelerate_config_path" evaluation.py \
    --model_name_or_path "models/gsm8k-de-qasc" \
    --tokenizer_name "base model path" \
    --mode "base" \
    --peft_model_path "" \
    --dataset_name "gsm8k" \
    --data_path "" \
    --valid_data_path "" \
    --eval_data_path "gsm8k:test" \
    --bf16 True \
    --output_dir "" \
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
```