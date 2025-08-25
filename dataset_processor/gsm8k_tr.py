from datasets import load_dataset
import re
import os

DATA_PATH="GSM8K_tr"
COT_EXAMPLES_chat = [
    dict(role="user", content="Soru: Koruda 15 ağaç var. Koru işçileri bugün koruya ağaç dikecek. İşleri bittiğinde 21 ağaç olacak. Koru işçileri bugün kaç ağaç dikti?\nAdım adım düşünelim.\n"),
    dict(role="assistant", content="Cevap: 15 ağaçla başlıyoruz. Daha sonra 21 ağacımız oluyor. Aradaki fark, diktikleri ağaç sayısı olmalı. Yani, 21 - 15 = 6 ağaç dikmiş olmalılar. Cevabın 6 olduğunu biliyoruz.\n"),
    dict(role="user", content="Soru: Otoparkta 3 araba varsa ve 2 araba daha gelirse, otoparkta kaç araba vardır?\nAdım adım düşünelim.\n"),
    dict(role="assistant", content="Cevap: Otoparkta zaten 3 araba var. 2 tane daha geliyor. Şimdi 3 + 2 = 5 araba var. Cevabın 5 olduğunu biliyoruz.\n"),
    dict(role="user", content="Soru: Leah'ın 32 çikolatası ve kız kardeşinin 42 çikolatası vardı. Eğer 35 tane yedilerse, toplamda kaç parça çikolataları kalır?\nAdım adım düşünelim.\n"),
    dict(role="assistant", content="Cevap: Leah'ın 32 çikolatası vardı ve Leah'ın kız kardeşinin 42'si vardı. Bu, başlangıçta 32 + 42 = 74 çikolata olduğu anlamına gelir. 35'i yendi. Yani toplamda hala 74 - 35 = 39 çikolataları var. Cevabın 39 olduğunu biliyoruz..\n"),
]

COT_EXAMPLES_base = [
    d["content"]
    for d in COT_EXAMPLES_chat
]
COT_EXAMPLES_base = "".join(COT_EXAMPLES_base)

SPECIAL_TOKEN = {
    "Q_token": "Soru:",
    "A_token": "Cevap:"
}

def train_data():
    def format_answer(ground: str):
        rationale, answer = ground.split("####")
        rationale = re.sub(r"<<.*?>>", "", rationale)
        rationale = rationale.strip()
        answer = answer.strip()
        ret = "{} Cevabın {} olduğunu biliyoruz.\n".format(rationale, answer)
        return ret
    train_data = []
    data = load_dataset(DATA_PATH, split="train")
    for d in data:
        train_data.append(
            [
                {"role": "user", "content": "Soru: {}\nAdım adım düşünelim.\n".format(d["question"])},
                {"role": "assistant", "content": "Answer: {}\n".format(format_answer(d["answer"]))}
            ]
        )
    return train_data

def self_data():
    def derive_num_from_answer(answer_test):
        num = answer_test.split("####")[-1]
        num = num.strip()
        num = num.replace(",", "")
        return num
    data = load_dataset(DATA_PATH, split="train")
    inputs = [
        COT_EXAMPLES_chat +
        [dict(role="user", content = "Soru: {}\nAdım adım düşünelim.\n".format(d["question"]))]
        for d in data
    ]
    questions = [
        "Soru: {}\nAdım adım düşünelim.\n".format(d["question"])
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
    data = load_dataset(DATA_PATH, split="test")
    inputs = [
        COT_EXAMPLES_chat +
        [dict(role="user", content = "Soru: {}\nAdım adım düşünelim.\n".format(d["question"]))]
        for d in data
    ]
    ground = [
        derive_num_from_answer(d["answer"])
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
        new_text = new_text.split("Soru:")[0]
        suffix = new_text.split("Cevabın")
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
