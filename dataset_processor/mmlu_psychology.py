from datasets import load_dataset
import re
import jsonlines
import os
DATA_PATH="psychology.jsonl"
TEST_DATA_PATH="mmlu"
CATEGORY = "high_school_psychology"

COT_EXAMPLES_chat = [
    dict(role="user", content="Question: Ani believes that her attitudes and behavior play a central role in what happens to her. Such a belief is likely to be associated with?\n(A) a strong superego.\n(B) low self-esteem.\n(C) low self-efficacy.\n(D) an internal locus of control.\nLet's think step by step:\n"),
    dict(role="assistant", content="Answer: The question is asking about a psychological construct that aligns with the belief that one's own actions and attitudes influence life events. This is closely related to the concept of locus of control. Locus of control refers to the extent to which individuals believe they can control events that affect them. There are two types: 1.Internal locus of control: Individuals believe they have control over their lives through their actions and decisions; 2.External locus of control: Individuals believe that external forces (e.g., luck, fate, or other people) control their lives. Ani's belief that her attitudes and behavior play a central role in what happens to her indicates an internal locus of control. She feels responsible for her outcomes and believes her actions matter. The answer is (D).\n"),
    dict(role="user", content="Question: According to Caplan's model of consultee-centered case consultation, the consultant is primarily interested in?\n(A) identifying the causes and solutions of the client's presenting problems\n(B) identifying and eliminating the causes of the consultee's difficulties in handling a problem\n(C) establishing a hierarchy of authority to enable effective decision making\n(D) presenting a single, well-defined and unambiguous course of action for the consultant to overcome skills deficits\nLet's think step by step:\n"),
    dict(role="assistant", content="Answer: Caplan's model of consultee-centered case consultation focuses on helping the consultee (e.g., a teacher, therapist, or other professional) improve their ability to handle a specific case or problem. The consultant does not directly intervene with the client but instead works with the consultee to address their difficulties in managing the situation. The primary goal is to identify and address the consultee's difficulties, which may stem from a lack of knowledge, skills, confidence, or objectivity. The consultant helps the consultee overcome these issues so they can better handle the client's problem. The correct answer is (B), as Caplan's model is primarily concerned with identifying and addressing the consultee's difficulties in handling a problem. The answer is (B).\n"),
    dict(role="user", content="Question: Pascale is interested in the processing strategies children use to learn new information. Pascale would best be classified as what type of psychologist?\n(A) sociocultural\n(B) clinical\n(C) cognitive\n(D) behaviorist\nLet's think step by step:\n"),
    dict(role="assistant", content="Answer: The question is asking about the type of psychologist Pascale would be classified as, based on her interest in processing strategies and learning. This aligns with the field of psychology that studies mental processes such as thinking, memory, and learning. Sociocultural psychologists focus on how social and cultural factors influence behavior and mental processes. While this could involve learning, it is not primarily about individual cognitive processing strategies.\nClinical psychologists focus on diagnosing and treating mental health disorders. This does not align with Pascale's interest in learning and processing strategies.\nCognitive psychologists study mental processes such as thinking, memory, and learning. This directly aligns with Pascale's interest in how children process and learn new information.\nBehaviorists focus on observable behaviors and how they are influenced by the environment. While learning is a part of behaviorism, it does not emphasize internal processing strategies as cognitive psychology does.\nThe answer is (C).\n"),
] # high_school_psychology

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
    option_map = ["A", "B", "C", "D", "E", "F", "G", "H"]
    train_data = []
    # original text
    with jsonlines.open(DATA_PATH, "r") as reader:
        for obj in reader:
            train_data.append(
                [
                    {"role": "user", "content": "Question: {}?\n{}\nLet's think step by step:\n".format(
                        obj["question"],
                        "\n".join(["({}) {}".format(option_map[idx], ans) for idx, ans in enumerate(obj["choices"])])
                    )},
                    {"role": "assistant", "content": "Answer: {} The answer is ({}).\n".format(
                        obj["rationale"].replace("Answer:", "").split("The answer is")[0].strip(),
                        option_map[int(obj["answer"])]
                    )}
                ]
            )
    return train_data

def self_data():
    option_map = ["A", "B", "C", "D", "E", "F", "G", "H"]
    data = []
    with jsonlines.open(DATA_PATH, "r") as reader:
        for obj in reader:
            data.append(obj)
    inputs = [
        COT_EXAMPLES_chat +
        [dict(role="user", content="Question: {}?\n{}\nLet's think step by step:\n".format(
                d["question"],
                "\n".join(["({}) {}".format(option_map[idx], ans) for idx, ans in enumerate(d["choices"])])
            ))]
        for d in data
    ]
    questions = [
        "Question: {}?\n{}\nLet's think step by step:\n".format(
            d["question"],
            "\n".join(["({}) {}".format(option_map[idx], ans) for idx, ans in enumerate(d["choices"])])
        )
        for d in data
    ]
    ground = [
        option_map[int(d["answer"])]
        for d in data
    ]
    return {
        "inputs": inputs,
        "questions": questions,
        "ground": ground
    }

def test_data():
    option_map = ["A", "B", "C", "D", "E", "F", "G", "H"]
    inputs = []
    ground = []
    test_data = load_dataset(TEST_DATA_PATH, CATEGORY, split="test")
    inputs = [
        COT_EXAMPLES_chat +
        [dict(role="user", content = "Question: {}?\n{}\nLet's think step by step:\n".format(
                    d["question"],
                    "\n".join(["({}) {}".format(option_map[idx], ans) for idx, ans in enumerate(d["choices"])])
                ))]
        for d in test_data
    ]
    ground = [
        option_map[int(d["answer"])]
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
