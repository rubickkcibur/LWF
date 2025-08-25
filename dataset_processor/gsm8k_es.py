from datasets import load_dataset
import re
import jsonlines
import os
DATA_PATH="gsm8k_es"
TEST_DATA_PATH="gsm8k_es_test.jsonl"
COT_EXAMPLES_chat = [
    dict(role="user", content="Pregunta: Hay 15 árboles en la arboleda. Los trabajadores de la arboleda plantarán árboles en la arboleda hoy. Cuando terminen, habrá 21 árboles. ¿Cuántos árboles plantaron hoy los trabajadores de la arboleda?\nPensemos paso a paso.\n"),
    dict(role="assistant", content="Respuesta: Empezamos con 15 árboles. Más adelante tenemos 21 árboles. La diferencia debe ser la cantidad de árboles que plantaron. Por lo tanto, deben haber plantado 21 - 15 = 6 árboles. La respuesta es 6.\n"),
    dict(role="user", content="Pregunta: Si hay 3 autos en el estacionamiento y llegan 2 autos más, ¿cuántos autos hay en el estacionamiento?\nPensemos paso a paso.\n"),
    dict(role="assistant", content="Respuesta: Ya hay 3 autos en el estacionamiento. Llegan 2 más. Ahora hay 3 + 2 = 5 autos. La respuesta es 5.\n"),
    dict(role="user", content="Pregunta: Leah tenía 32 chocolates y su hermana 42. Si comieron 35, ¿cuántas piezas les quedaron en total?\nPensemos paso a paso.\n"),
    dict(role="assistant", content="Respuesta: Leah tenía 32 chocolates y su hermana tenía 42. Eso significa que originalmente había 32 + 42 = 74 chocolates. Se han comido 35. Por lo tanto, en total todavía tienen 74 - 35 = 39 chocolates. La respuesta es 39.\n"),
]

COT_EXAMPLES_base = [
    d["content"]
    for d in COT_EXAMPLES_chat
]
COT_EXAMPLES_base = "".join(COT_EXAMPLES_base)

SPECIAL_TOKEN = {
    "Q_token": "Pregunta:",
    "A_token": "Respuesta:"
}

def train_data():
    def format_answer(ground: str):
        ground = ground.split("**")[-1]
        ground = ground.replace("####", "La respuesta es")
        ground = re.sub(r"<<.*?>>", "", ground)
        ground = ground.strip()
        return ground
    train_data = []
    data = load_dataset(DATA_PATH, split="train")
    for d in data:
        train_data.append(
            [
                {"role": "user", "content": "Pregunta: {}\nPensemos paso a paso.\n".format(d["question"])},
                {"role": "assistant", "content": "Respuesta: {}\n".format(format_answer(d["answer"]))}
            ]
        )
    return train_data

def self_data():
    def derive_num_from_answer(answer_test):
        num = answer_test.split("####")[-1]
        num = num.strip()
        num = num.replace(",", "")
        num = "".join(num.split())
        return num
    data = load_dataset(DATA_PATH, split="train")
    inputs = [
        COT_EXAMPLES_chat +
        [dict(role="user", content = "Pregunta: {}\nPensemos paso a paso.\n".format(d["question"]))]
        for d in data
    ]
    questions = [
        "Pregunta: {}\nPensemos paso a paso.\n".format(d["question"])
        for d in data
    ]
    ground = [
        derive_num_from_answer(d["answer"])
        for d in data
    ]
    return {
        "inputs": inputs,
        "questions": questions,
        "ground": ground
    }

def test_data():
    def derive_num_from_answer(answer_test):
        num = answer_test.split("####")[-1]
        num = num.strip()
        num = num.replace(",", "")
        return num
    data = []
    with jsonlines.open(TEST_DATA_PATH, "r") as reader:
        for obj in reader:
            data.append(obj)
    inputs = [
        COT_EXAMPLES_chat +
        [dict(role="user", content = "Pregunta: {}\nPensemos paso a paso.\n".format(d["question"]))]
        for d in data
    ]
    ground = [
        d["label"]
        for d in data
    ]
    return {
        "inputs": inputs,
        "ground": ground
    }

def metric(output_text, ground):
    def derive_num_from_output(output_text):
        # new_text = output_text.lower()
        new_text = output_text
        new_text = new_text.split("Pregunta:")[0]
        suffix = new_text.split("La respuesta es")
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
        ret = re.search(pattern, suffix.replace(",", ""))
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
