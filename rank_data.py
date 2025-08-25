import jsonlines
import transformers
import torch
import torch.nn.functional as F
from tqdm import tqdm
import sys

from dataset_processor.processor_registers import TRAIN_DATA
from trainLM_tools import SupervisedDataset
from torch.utils.data import DataLoader

from utils import mix_multi_data

def compute_and_store_fisher_weight(base_model, trained_model, trained_task, output_path, device):
    device=device
    BATCH_SIZE = 1
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        base_model,
        model_max_length=800,
        padding_side="left",
        use_fast=False,
        trust_remote_code=True,
    )
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model = transformers.AutoModelForCausalLM.from_pretrained(
        trained_model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).to(device)

    if ";" in trained_task:
        train_data = []
        names = trained_task.split(";")
        for name in names:
            train_data.append(TRAIN_DATA[name]())
        train_data = mix_multi_data(train_data)
    elif "+" in trained_task:
        train_data = []
        names = trained_task.split("+")
        for name in names:
            train_data.append(TRAIN_DATA[name]())
        train_data = mix_multi_data(train_data)
    else:
        train_data = TRAIN_DATA[trained_task]()

    train_dataset = SupervisedDataset(
        train_data,
        tokenizer=tokenizer,
        max_len=800,
        weights=None,
        is_chat_model = False
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size = BATCH_SIZE,
        shuffle = False
    )
    fisher = {}
    for n, p in model.named_parameters():
        fisher[n] = torch.zeros_like(p.data)
    model.train()
    pbar = tqdm(total = len(train_data) // BATCH_SIZE)
    for batch_sample in train_loader:
        model.zero_grad()
        batch_size = batch_sample["input_ids"].shape[0]
        outputs = model(
            input_ids = batch_sample["input_ids"].to(device),
            labels = batch_sample["labels"].to(device),
            attention_mask = batch_sample["attention_mask"].to(device),
        )
        logits = outputs.get("logits")
        labels = batch_sample["labels"].to(device)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        shift_logits = shift_logits.view(-1, model.config.vocab_size)
        shift_labels = shift_labels.view(-1)
        loss = F.cross_entropy(shift_logits, shift_labels, reduction='none')
        loss = loss.view(batch_size, -1)
        loss = torch.mean(loss)
        loss.backward()
        pbar.update(1)
        for n, p in model.named_parameters():
            if p.grad is not None:
                fisher[n] += batch_size * p.grad.data.pow(2)
    with torch.no_grad():
        for n,_ in model.named_parameters():
            fisher[n] = (fisher[n] / len(train_data)).cpu()
    torch.save(fisher, output_path)

def compute_avg_fisher_info(base_model, trained_model, data_path, output_path, importance_weight_path, device1, device2):
    fisher_weight = torch.load(importance_weight_path)
    for n, p in fisher_weight.items():
        fisher_weight[n] = p.to(device1)
    trained_model = transformers.AutoModelForCausalLM.from_pretrained(
        trained_model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).to(device1)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        base_model,
        model_max_length=800,
        padding_side="left",
        use_fast=False,
        trust_remote_code=True,
    )
    tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = transformers.AutoModelForCausalLM.from_pretrained(
        base_model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).to(device2)
    base_model.train()
    
    def compute_one_step_grad(input):
        base_model.zero_grad()
        batch_size = 1
        outputs = base_model(
            input_ids = input["input_ids"].to(device2),
            labels = input["labels"].to(device2),
            attention_mask = input["attention_mask"].to(device2),
        )
        loss = outputs.loss
        loss.backward()

    def train_base_epoch(model, input):
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ).to(device2)
        model.train()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        model.zero_grad()
        batch_size = 1
        outputs = model(
            input_ids = input["input_ids"].to(device2),
            labels = input["labels"].to(device2),
            attention_mask = input["attention_mask"].to(device2),
        )
        logits = outputs.get("logits")
        labels = input["labels"].to(device2)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        shift_logits = shift_logits.view(-1, model.config.vocab_size)
        shift_labels = shift_labels.view(-1)
        loss = F.cross_entropy(shift_logits, shift_labels, reduction='none')
        loss = loss.view(batch_size, -1)
        loss = torch.mean(loss)
        loss.backward()
        optimizer.step()
        return model

    samples = []
    objs = []
    with jsonlines.open(data_path, "r") as reader:
        for obj in reader:
            objs.append(obj)
    
    samples = [
        [
            {"role": "user", "content": obj["user"]},
            {"role": "assistant", "content": obj["assistant"]}
        ]
        for obj in objs
    ]
    train_dataset = SupervisedDataset(
        samples,
        tokenizer=tokenizer,
        max_len=800,
        weights=None,
        is_chat_model = False
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size = 1,
        shuffle = False
    )
    pbar = tqdm(total = len(objs))
    with jsonlines.open(output_path, "w") as writer:
        for idx, sample in enumerate(train_loader):
            torch.cuda.empty_cache()
            compute_one_step_grad(sample)
            base_model.to(device1)
            loss = 0
            with torch.no_grad():
                for (name, param),(_, param_old) in zip(trained_model.named_parameters(), base_model.named_parameters()):
                    if param_old.grad is not None:
                        loss += torch.sum(fisher_weight[name] * (param_old - (1e-3* param_old.grad.data) - param).pow(2) ) / 2
            # del one_step_model
            writer.write({
                # **objs[idx],
                "score": float(loss.detach().cpu().float().numpy())
            })
            pbar.update(1)


if __name__ == "__main__":
    argvs = sys.argv
    func_name = argvs[1]
    args = argvs[2:]
    if func_name == "compute_and_store_fisher_weight":
        base_model, trained_model, trained_task, output_path, device = args
        compute_and_store_fisher_weight(
            base_model=base_model,
            trained_model=trained_model,
            trained_task=trained_task,
            output_path=output_path,
            device=device
        )
    if func_name == "compute_avg_fisher_info":
        base_model, trained_model, data_path, output_path, importance_weight_path, device1, device2 = args
        compute_avg_fisher_info(
            base_model=base_model,
            trained_model=trained_model,
            data_path=data_path,
            output_path=output_path,
            importance_weight_path=importance_weight_path,
            device1=device1,
            device2=device2
        )

