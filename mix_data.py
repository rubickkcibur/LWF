import os
import jsonlines
tasks = ["gsm8k", "qasc", "sst5", "medmcqa_dental", "mmlu_psychology"]
for task in tasks:
    target_dir = "./{}".format(task)
    os.makedirs(target_dir, exist_ok=True)
    target_sample_path = os.path.join(target_dir, "generated_answer.jsonl")
    target_fim_path = os.path.join(target_dir, "{}_fim.jsonl".format(task))
    with jsonlines.open(target_sample_path, "w") as target_sample_writer, jsonlines.open(target_fim_path, "w") as target_fim_writer:
        for o_task in tasks:
            if o_task == task:
                continue
            with jsonlines.open("./{}/generated_answer.jsonl".format(o_task), "r") as reader:
                for obj in reader:
                    target_sample_writer.write(obj)
            with jsonlines.open("./{}/{}_fim.jsonl".format(o_task, task), "r") as reader:
                for obj in reader:
                    target_fim_writer.write(obj)

