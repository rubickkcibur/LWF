from datasets import load_dataset
import re
import os

DATA_PATH="gsm8k_italian"
COT_EXAMPLES_chat = [
    dict(role="user", content="Domanda: Ci sono 15 alberi nel boschetto. Gli operai del boschetto pianteranno alberi nel boschetto oggi. Dopo aver finito, ci saranno 21 alberi. Quanti alberi hanno piantato oggi gli operai del boschetto?\nPensiamoci passo dopo passo.\n"),
    dict(role="assistant", content="Risposta: Iniziamo con 15 alberi. Dopo abbiamo 21 alberi. La differenza deve essere il numero di alberi che hanno piantato. Quindi, devono aver piantato 21 - 15 = 6 alberi. La risposta è 6.\n"),
    dict(role="user", content="Domanda: Se ci sono 3 auto nel parcheggio e ne arrivano altre 2, quante auto ci sono nel parcheggio?\nPensiamoci passo dopo passo.\n"),
    dict(role="assistant", content="Risposta: Ci sono già 3 auto nel parcheggio. Ne arrivano altre 2. Ora ci sono 3 + 2 = 5 auto. La risposta è 5.\n"),
    dict(role="user", content="Domanda: Leah aveva 32 cioccolatini e sua sorella 42. Se ne hanno mangiati 35, quanti pezzi sono rimasti in totale?\nPensiamoci passo dopo passo.\n"),
    dict(role="assistant", content="Risposta: Leah aveva 32 cioccolatini e la sorella di Leah ne aveva 42. Ciò significa che in origine c'erano 32 + 42 = 74 cioccolatini. Ne sono stati mangiati 35. Quindi in totale hanno ancora 74 - 35 = 39 cioccolatini. La risposta è 39.\n"),
]

COT_EXAMPLES_base = [
    d["content"]
    for d in COT_EXAMPLES_chat
]
COT_EXAMPLES_base = "".join(COT_EXAMPLES_base)

SPECIAL_TOKEN = {
    "Q_token": "Domanda:",
    "A_token": "Risposta:"
}

def train_data():
    train_data = []
    data = load_dataset(DATA_PATH, split="train")
    for d in data:
        train_data.append(
            [
                {"role": "user", "content": "Domanda: {}\nensiamoci passo dopo passo.\n".format(d["input_translation"])},
                {"role": "assistant", "content": "Risposta: {} La risposta è {}.\n".format(d["metadata"]["explanation_translation"], d["metadata"]["result"])}
            ]
        )
    return train_data

def self_data():
    data = load_dataset(DATA_PATH, split="train")
    inputs = [
        COT_EXAMPLES_chat +
        [dict(role="user", content = "Domanda: {}\nensiamoci passo dopo passo.\n".format(d["input_translation"]))]
        for d in data
    ]
    questions = [
        "Domanda: {}\nensiamoci passo dopo passo.\n".format(d["input_translation"])
        for d in data
    ]
    ground = [
        int(d["metadata"]["result"])
        for d in data
    ]
    return {
        "inputs": inputs,
        "questions": questions,
        "ground": ground
    }

def test_data():
    data = load_dataset(DATA_PATH, split="test")
    inputs = [
        COT_EXAMPLES_chat +
        [dict(role="user", content = "Domanda: {}\nensiamoci passo dopo passo.\n".format(d["input_translation"]))]
        for d in data
    ]
    ground = [
        int(d["metadata"]["result"])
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
        new_text = new_text.split("Domanda:")[0]
        suffix = new_text.split("La risposta è")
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
