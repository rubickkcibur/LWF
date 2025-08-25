from datasets import load_dataset
import re
import os
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

DATA_PATH="wmt19"
COT_EXAMPLES_chat = [
    dict(role="user", content="Question: What is the German translation of the sentence \"Opinions on the updated Draft Budgetary Plans of Spain and Lithuania\"?\n"),
    dict(role="assistant", content="Answer: Stellungnahmen zu den aktualisierten Haushaltsplnen Spaniens und Litauens\n"),
    dict(role="user", content="Question: What is the German translation of the sentence \"The Commission discussed the future financing of the EU and adopted opinions on the updated Draft Budgetary Plans of Spain and Lithuania.\"?\n"),
    dict(role="assistant", content="Answer: Die Kommission hat die künftige Finanzierung der EU erörtert und Stellungnahmen zu den aktualisierten Haushaltsplänen Spaniens und Litauens abgegeben.\n"),
    dict(role="user", content="Question: What is the German translation of the sentence \"Opinions on the updated Draft Budgetary Plans of Spain and Lithuania\"?\n"),
    dict(role="assistant", content="Answer: Stellungnahmen zu den aktualisierten Haushaltsplanungen Spaniens und Litauens\n"),
]

COT_EXAMPLES_base = [
    d["content"]
    for d in COT_EXAMPLES_chat
]
COT_EXAMPLES_base = "".join(COT_EXAMPLES_base)

SPECIAL_TOKEN = {
    "Q_token": "Question:",
    "A_token": "Answer:"
}

def train_data():
    train_data = []
    data = load_dataset(DATA_PATH, data_dir="de-en", split="train")
    cnt = 0
    for d in data:
        if len(d["translation"]["en"]) < 20:
            continue
        if cnt > 1e4:
            break
        train_data.append(
            [
                {"role": "user", "content": "Question: What is the German translation of the sentence \"{}\"?\n".format(d["translation"]["en"])},
                {"role": "assistant", "content": "Answer: {}\n".format(d["translation"]["de"])}
            ]
        )
        cnt+=1
    return train_data

def self_data():
    data = load_dataset(DATA_PATH, data_dir="de-en", split="train")
    inputs = []
    questions = []
    ground = []
    cnt = 0
    for d in data:
        if len(d["translation"]["en"]) < 20:
            continue
        if cnt > 1e4:
            break
        inputs.append(
            COT_EXAMPLES_chat +
            [dict(role="user", content = "Question: What is the German translation of the sentence \"{}\"?\n".format(d["translation"]["en"]))]
        )
        questions.append(
            "Question: What is the German translation of the sentence \"{}\"?\n".format(d["translation"]["en"])
        )
        ground.append(
            "{}\n".format(d["translation"]["de"])
        )
        cnt += 1
    return {
        "inputs": inputs,
        "questions": questions,
        "ground": ground
    }

def test_data():
    data = load_dataset(DATA_PATH, data_dir="de-en", split="validation")
    cnt = 0
    inputs = []
    ground = []
    for d in data:
        if cnt > 1e3:
            break
        inputs.append(
            COT_EXAMPLES_chat +
            [dict(role="user", content = "Question: What is the German translation of the sentence \"{}\"?\n".format(d["translation"]["en"]))]
        )
        ground.append(
            "{}\n".format(d["translation"]["de"])
        )
    return {
        "inputs": inputs,
        "ground": ground
    }

def metric(output_text, ground, tokenizer):
    pred_tokens = [
        tokenizer.tokenize(
            pred.split(SPECIAL_TOKEN["Q_token"])[0].split(SPECIAL_TOKEN["A_token"])[0].replace(SPECIAL_TOKEN["A_token"], "").strip()
        )
        for pred in output_text
    ]
    ground_tokens = [
        tokenizer.tokenize(gr.strip())
        for gr in ground
    ]
    assert len(pred_tokens) == len(ground_tokens)
    smoothie = SmoothingFunction().method4
    bleu = [
        sentence_bleu([g], p, smoothing_function=smoothie)
        for p, g in zip(pred_tokens, ground_tokens)
    ]
    return sum(bleu)/len(bleu)
