#!/bin/bash

training_task="gsm8k"
base_model_path="the path to base model"
trained_model_path="the path to the model trained on training task"
output_path_storing_fisher_importance="./${training_task}_fisher_importance.pth"

python "rank_data.py" \
    "compute_and_store_fisher_weight" \
    "$base_model_path" \
    "$trained_model_path" \
    "$training_task" \
    "$output_path_storing_fisher_importance" \
    "cuda:0"

data_task="qasc"
output_path_storing_forgetting_confidence="./${data_task}/${training_task}_fim.jsonl"
self_generation_of_data="./${data_task}/generated_answer.jsonl"
python "rank_data.py" \
    "compute_avg_fisher_info" \
    "$base_model_path" \
    "$trained_model_path" \
    "$self_generation_of_data" \
    "$output_path_storing_forgetting_confidence" \
    "$output_path_storing_fisher_importance" \
    "cuda:0" \
    "cuda:0" 

exit 0


