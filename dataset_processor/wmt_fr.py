from datasets import load_dataset
import re
import os
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

DATA_PATH="wmt15"
COT_EXAMPLES_chat = [
    dict(role="user", content="Question: What is the French translation of the sentence \"British Columbia Lodging and Campgrounds Association Location:\"?\n"),
    dict(role="assistant", content="Answer: British Columbia Lodging and Campgrounds Association Endroit:\n"),
    dict(role="user", content="Question: What is the French translation of the sentence \"Yield curves show a clear maximum with a marked tendency to stock collapse when fishing effort is high.\"?\n"),
    dict(role="assistant", content="Answer: Les courbes de la production montrent un net maximum, avec une tendance marquée à l'effondrement du stock lorsque l'effort de pêche est élevé.\n"),
    dict(role="user", content="Question: What is the French translation of the sentence \"The following is the view of India\"?\n"),
    dict(role="assistant", content="Answer: la position de l’Inde est la suivante :\n"),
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
    data = load_dataset(DATA_PATH, data_dir="fr-en", split="train")
    cnt = 0
    for d in data:
        if len(d["translation"]["en"]) < 20:
            continue
        if cnt > 1e4:
            break
        train_data.append(
            [
                {"role": "user", "content": "Question: What is the French translation of the sentence \"{}\"?\n".format(d["translation"]["en"])},
                {"role": "assistant", "content": "Answer: {}\n".format(d["translation"]["fr"])}
            ]
        )
        cnt+=1
    return train_data

def self_data():
    data = load_dataset(DATA_PATH, data_dir="fr-en", split="train")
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
            [dict(role="user", content = "Question: What is the French translation of the sentence \"{}\"?\n".format(d["translation"]["en"]))]
        )
        questions.append(
            "Question: What is the French translation of the sentence \"{}\"?\n".format(d["translation"]["en"])
        )
        ground.append(
            "{}\n".format(d["translation"]["fr"])
        )
        cnt += 1
    return {
        "inputs": inputs,
        "questions": questions,
        "ground": ground
    }

def test_data():
    data = load_dataset(DATA_PATH, data_dir="fr-en", split="validation")
    cnt = 0
    inputs = []
    ground = []
    for d in data:
        if cnt > 1e3:
            break
        inputs.append(
            COT_EXAMPLES_chat +
            [dict(role="user", content = "Question: What is the French translation of the sentence \"{}\"?\n".format(d["translation"]["en"]))]
        )
        ground.append(
            "{}\n".format(d["translation"]["fr"])
        )
    return {
        "inputs": inputs,
        "ground": ground
    }

def metric(output_text, ground, tokenizer):
    pred_tokens = [
        tokenizer.tokenize(pred.split(SPECIAL_TOKEN["Q_token"])[0].split(SPECIAL_TOKEN["A_token"])[0].replace(SPECIAL_TOKEN["A_token"], "").strip())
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
