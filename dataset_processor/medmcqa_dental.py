from datasets import load_dataset
import re
import jsonlines
import os

TEST_DATA_PATH="medmcqa"
DATA_PATH="medmcqa_dental.jsonl"
CATEGORY = "Dental"

COT_EXAMPLES_chat = [
    dict(role="user", content="Question: Resistance to lateral shifting or anteroposterior shifting is called as:?\n(A) Retention.\n(B) Stability.\n(C) Support.\n(D) None.\nLet's think step by step:\n"),
    dict(role="assistant", content="Answer: The question is asking about the term used to describe resistance to lateral (side-to-side) or anteroposterior (front-to-back) shifting. Retention generally refers to the ability to hold or keep something in place. In dentistry, for example, it refers to the resistance of a dental prosthesis to displacement in a vertical direction. Stability refers to the resistance to movement, particularly lateral or anteroposterior shifting. It is the ability of an object or structure to maintain its position when subjected to forces. Support refers to the ability to bear weight or hold something up, but it does not specifically refer to resistance to shifting. Based on the definitions, stability is the term that specifically refers to resistance to lateral or anteroposterior shifting. The answer is (B).\n"),
    dict(role="user", content="Question: Tannerella forsythia is a ?\n(A) Nonmotile, gram-negative obligate anaerobe\n(B) Motile, gram-negative obligate anaerobe\n(C) Nonmotile, gram-negative obligate aerobe\n(D) Motile, gram-negative obligate aerobe\nLet's think step by step:\n"),
    dict(role="assistant", content="Answer: Tannerella forsythia is a bacterium associated with periodontal disease. It is known to thrive in environments with little to no oxygen. Tannerella forsythia is nonmotile, meaning it does not have structures like flagella to move on its own. It is a gram-negative bacterium, which means it has a thin peptidoglycan layer and an outer membrane. It is an obligate anaerobe, meaning it cannot survive in the presence of oxygen and requires an oxygen-free environment to grow. So, it is a nonmotile, gram-negative obligate anaerobe. The answer is (A).\n"),
    dict(role="user", content="Question: Which of the following bacteria is not a primary colonizer:?\n(A) Streptococci.\n(B) Actinomyces.\n(C) F.nucleatum.\n(D) None.\nLet's think step by step:\n"),
    dict(role="assistant", content="Answer: Primary colonizers are the first bacteria to adhere to the tooth surface and form dental plaque. They are typically gram-positive bacteria, such as Streptococci and Actinomyces. Fusobacterium nucleatum is not a primary colonizer. It is a secondary colonizer that adheres to the primary colonizers and helps bridge the gap between early and late colonizers. The answer is (C).\n"),
] # Dental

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
    option_map = ["A", "B", "C", "D"]
    train_data = []
    # deepseek rationales
    data = []
    with jsonlines.open(DATA_PATH, "r") as reader:
        for obj in reader:
            data.append(obj)
    for d in data:
        train_data.append(
            [
                {"role": "user", "content": "Question: {}?\n(A) {}\n(B) {}\n(C) {}\n(D) {}\nLet's think step by step:\n".format(
                    d["question"],
                    d["opa"],
                    d["opb"],
                    d["opc"],
                    d["opd"],
                )},
                {"role": "assistant", "content": "Answer: {} The answer is ({})".format(
                    d["rationale"].replace("Answer:", "").strip(),
                    option_map[int(d["cop"])]
                )}
            ]
        )
    return train_data

def self_data():
    option_map = ["A", "B", "C", "D"]
    data = []
    with jsonlines.open(DATA_PATH, "r") as reader:
        for obj in reader:
            data.append(obj)
    inputs = [
        COT_EXAMPLES_chat +
        [dict(role="user", content="Question: {}?\n(A) {}\n(B) {}\n(C) {}\n(D) {}\nLet's think step by step:\n".format(
            d["question"],
            d["opa"],
            d["opb"],
            d["opc"],
            d["opd"],
        ))]
        for d in data
    ]
    questions = [
        "Question: {}?\n(A) {}\n(B) {}\n(C) {}\n(D) {}\nLet's think step by step:\n".format(
            d["question"],
            d["opa"],
            d["opb"],
            d["opc"],
            d["opd"],
        )
        for d in data
    ]
    ground = [
        option_map[int(d["cop"])]
        for d in data
    ]
    return {
        "inputs": inputs,
        "questions": questions,
        "ground": ground
    }

def test_data():
    option_map = ["A", "B", "C", "D"]
    inputs = []
    ground = []
    data = load_dataset(TEST_DATA_PATH, split="validation")
    test_data = []
    for d in data:
        if len(CATEGORY) > 0 and d["subject_name"] != CATEGORY:
            continue
        test_data.append(d)
    inputs = [
        COT_EXAMPLES_chat +
        [dict(role="user", content = "Question: {}?\n(A) {}\n(B) {}\n(C) {}\n(D) {}\nLet's think step by step:\n".format(
            d["question"],
            d["opa"],
            d["opb"],
            d["opc"],
            d["opd"],
        ))]
        for d in test_data
    ]
    ground = [
        option_map[int(d["cop"])]
        for d in test_data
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
        pattern = r"\(([a-d])\)"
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
