from datasets import load_dataset
import re
import os

DATA_PATH="GSM8K_zh"
COT_EXAMPLES_chat = [
    dict(role="user", content="问题：树林里有 15 棵树。今天，树林工人将在树林里种植树木。种植完成后，树林里会有 21 棵树。今天，树林工人种植了多少棵树？\n我们来一步步思考一下\n"),
    dict(role="assistant", content="答案：我们一开始种了 15 棵树。后来种了 21 棵树。差值一定是他们种的树的数量。所以，他们种的树肯定是 21 - 15 = 6 棵树。答案是 6。\n"),
    dict(role="user", content="问题：如果停车场里有 3 辆车，又来了 2 辆车，停车场里有多少辆车？\n我们来一步步思考一下\n"),
    dict(role="assistant", content="答案：停车场里已经有 3 辆车了。又来了 2 辆。现在有 3 + 2 = 5 辆车。答案是 5。\n"),
    dict(role="user", content="问题：莉亚有 32 块巧克力，她姐姐有 42 块。如果她们吃了 35 块，那么她们总共剩下多少块？\n我们来一步步思考一下\n"),
    dict(role="assistant", content="答案：莉亚有 32 块巧克力，莉亚的姐姐有 42 块。这意味着原本有 32 + 42 = 74 块巧克力。已经吃了 35 块。所以她们总共还有 74 - 35 = 39 块巧克力。答案是 39。"),
]

COT_EXAMPLES_base = [
    d["content"]
    for d in COT_EXAMPLES_chat
]
COT_EXAMPLES_base = "".join(COT_EXAMPLES_base)

SPECIAL_TOKEN = {
    "Q_token": "问题：",
    "A_token": "答案："
}

def train_data():
    train_data = []
    data = load_dataset(DATA_PATH, split="train")
    for d in data:
        if d["split"] != "train":
            continue
        train_data.append(
            [
                {"role": "user", "content": "问题：{}\n我们来一步步思考一下\n".format(d["question_zh"])},
                {"role": "assistant", "content": "答案：{}答案是 {}。\n".format(d["answer_zh"], d["answer_only"])}
            ]
        )
    return train_data

def self_data():
    data = load_dataset(DATA_PATH, split="train")
    train_data = []
    for d in data:
        if d["split"] == "train":
            train_data.append(d)
    data = train_data
    inputs = [
        COT_EXAMPLES_chat +
        [dict(role="user", content = "问题：{}\n我们来一步步思考一下\n".format(d["question_zh"]))]
        for d in data
    ]
    questions = [
        "问题：{}\n我们来一步步思考一下\n".format(d["question_zh"])
        for d in data
    ]
    ground = [
        d["answer_only"]
        for d in data
    ]
    return {
        "inputs": inputs,
        "questions": questions,
        "ground": ground
    }

def test_data():
    data = load_dataset(DATA_PATH, split="train")
    test_data = []
    for d in data:
        if d["split"] == "test":
            test_data.append(d)
    data = test_data
    inputs = [
        COT_EXAMPLES_chat +
        [dict(role="user", content = "问题：{}\n我们来一步步思考一下\n".format(d["question_zh"]))]
        for d in data
    ]
    ground = [
        d["answer_only"]
        for d in data
    ]
    return {
        "inputs": inputs,
        "ground": ground
    }

def metric(output_text, ground):
    def derive_num_from_output(output_text):
        new_text = output_text.lower()
        new_text = new_text.split("问题：")[0]
        suffix = new_text.split("答案是")
        if len(suffix) > 2:
            suffix = suffix[1]
        else:
            suffix = suffix[-1]
        suffix = suffix.strip()
        if "=" in suffix:
            suffix = suffix.split("=")[-1].strip()
        if len(suffix) <= 0:
            return None
        pattern = r"(\D*?)(\d+\.?\d*)"
        ret = re.search(pattern, suffix.replace(",", "").replace("，",""))
        if ret is None:
            return None
        num = ret.group(2)
        if len(num) > 40:
            return None
        return num
    preds = [
        derive_num_from_output(txt)
        for txt in output_text
    ]
    assert len(preds) == len(ground)
    acc = [
        1 if (preds[i] is not None and int(float(preds[i])) == int(float(ground[i]))) else 0
        for i in range(len(preds))
    ]
    return sum(acc)/len(acc)
