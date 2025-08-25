from datasets import load_dataset
import re
import jsonlines
import os
TEST_DATA_PATH="sst5"
DATA_PATH="sst5.jsonl"
COT_EXAMPLES_chat = [
    dict(role="user", content="Question: What is the emotional attitude reflected in the sentence: \"in his first stab at the form , jacquot takes a slightly anarchic approach that works only sporadically .\"?\n(A) very negative\n(B) negative\n(C) neutral\n(D) positive\n(E) very positive\nLet's think step by step:\n"),
    dict(role="assistant", content="Answer: The phrase \"first stab\" suggests this is an initial attempt, which can imply inexperience but also experimentation.\n\"Slightly anarchic approach\" does have a mild negative connotation with \"anarchic,\" but it's softened by \"slightly.\"\n\"Works only sporadically\" indicates mixed results. It doesn't work consistently, but it does work sometimes, which isn't entirely negative.\nGiven these considerations, while there are elements that lean towards a negative interpretation, the overall tone of the sentence is not strongly positive or negative. So the emotional attitude is neutral. The answer is (C)\n"),
    dict(role="user", content="Question: What is the emotional attitude reflected in the sentence: \"one long string of cliches.\"?\n(A) very negative\n(B) negative\n(C) neutral\n(D) positive\n(E) very positive\nLet's think step by step:\n"),
    dict(role="assistant", content="Answer: The phrase \"one long string\" suggests an extended or continuous sequence, which in this context implies that there are many instances of something undesirable.\nThe term \"cliches\" refers to expressions or elements that have been overused to the point of losing their original impact, freshness, or appeal. It generally carries a negative connotation because it indicates a lack of originality or creativity.\nConsidering these points, the sentence does not contain any positive words or phrases and is clearly pointing out a flaw or criticism. Therefore, the emotional attitude reflected in the sentence is negative. Since it's a straightforward criticism without strong intensifiers (like \"extremely\" or \"utterly\"), we can conclude that the most fitting emotional attitude is negative. The answer is (B)\n"),
    dict(role="user", content="Question: What is the emotional attitude reflected in the sentence: \"although laced with humor and a few fanciful touches, the film is a refreshingly serious look at young women.\"?\n(A) very negative\n(B) negative\n(C) neutral\n(D) positive\n(E) very positive\nLet's think step by step:\n"),
    dict(role="assistant", content="Answer: The word \"although\" introduces a concession, acknowledging that the film contains elements of humor and some imaginative aspects (\"fanciful touches\"). This part suggests that there are positive qualities present in the film.\nThe main clause uses the term \"refreshingly,\" which conveys a positive and invigorating experience. It indicates that the seriousness of the film's approach to its subject matter is not only appreciated but also seen as something new or different from what might be expected.\nThe focus on \"young women\" being treated seriously adds depth to the evaluation. It implies that the film offers a thoughtful and mature perspective on its subject, which can be seen as commendable.\nGiven these considerations, the overall tone of the sentence is appreciative and positive. The use of \"refreshingly\" especially signals a positive emotional response to the film's treatment of its subject. However, since the positivity is moderate and not overly enthusiastic or exuberant, the most fitting emotional attitude is positive. The answer is (D).\n"),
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
    key_map = ["A", "B", "C", "D", "E"]
    objs = []
    with jsonlines.open(DATA_PATH, "r") as reader:
        for obj in reader:
            objs.append(obj)
    train_data = []
    for obj in objs:
        train_data.append([
            {"role": "user", "content": "Question: What is the emotional attitude reflected in the sentence: \"{}\"?\n(A) very negative\n(B) negative\n(C) neutral\n(D) positive\n(E) very positive\nLet's think step by step:\n".format(obj["text"])},
            {"role": "assistant", "content": "Answer: {} The answer is ({})\n".format(
                obj["rationale"].replace("Answer:", "").strip(),
                key_map[int(obj["label"])]
            )}
        ])
    return train_data

def self_data():
    key_map = ["A", "B", "C", "D", "E"]
    data = []
    with jsonlines.open(DATA_PATH, "r") as reader:
        for obj in reader:
            data.append(obj)
    inputs = [
        COT_EXAMPLES_chat +
        [dict(role="user", content = "Question: What is the emotional attitude reflected in the sentence: \"{}\"?\n(A) very negative\n(B) negative\n(C) neutral\n(D) positive\n(E) very positive\nLet's think step by step:\n".format(
            d["text"]
        ))]
        for d in data
    ]
    questions = [
        "Question: What is the emotional attitude reflected in the sentence: \"{}\"?\n(A) very negative\n(B) negative\n(C) neutral\n(D) positive\n(E) very positive\nLet's think step by step:\n".format(
            d["text"]
        )
        for d in data
    ]
    ground = [
        key_map[int(d["label"])]
        for d in data
    ]
    return {
        "inputs": inputs,
        "questions": questions,
        "ground": ground
    }

def test_data():
    key_map = ["A", "B", "C", "D", "E"]
    data = load_dataset(TEST_DATA_PATH, split="test")
    inputs = [
        COT_EXAMPLES_chat +
        [dict(role="user", content = "Question: What is the emotional attitude reflected in the sentence: \"{}\"?\n(A) very negative\n(B) negative\n(C) neutral\n(D) positive\n(E) very positive\nLet's think step by step:\n".format(
            d["text"]
        ))]
        for d in data
    ]
    ground = [
        key_map[int(d["label"])]
        for d in data
    ]
    return {
        "inputs": inputs,
        "ground": ground
    }

def metric(output_text, ground):
    def derive_choice_from_output(output_text):
        new_text = output_text.lower()
        if "the answer is" not in new_text:
            return None
        new_text = new_text.split("question:")[0]
        suffix = new_text.split("the answer is")
        if len(suffix) > 2:
            suffix = suffix[1]
        else:
            suffix = suffix[-1]
        suffix = suffix.strip()
        if "=" in suffix:
            suffix = suffix.split("=")[-1].strip()
        if len(suffix) <= 0:
            return None
        pattern = r"\(([a-z])\)"
        ret = re.search(pattern, suffix.replace(",", ""))
        if ret is None:
            return None
        choice = ret.group(1)
        if len(choice) > 30:
            return None
        return choice.strip().upper()
    preds = [
        derive_choice_from_output(txt)
        for txt in output_text
    ]
    assert len(preds) == len(ground)
    acc = [
        1 if (preds[i] is not None and preds[i] == ground[i]) else 0
        for i in range(len(preds))
    ]
    return sum(acc)/len(acc)
