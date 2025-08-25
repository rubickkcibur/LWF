import jsonlines
from dataclasses import dataclass, field
from typing import Optional, List
import transformers
import torch
import random
import numpy as np

from trainLM_tools import SupervisedDataset, build_model, MyTrainer
from utils import mix_multi_data
from datasets import DatasetDict
import os
from accelerate.logging import get_logger
import logging
from dataset_processor.processor_registers import *
import copy


m = transformers.LlamaForCausalLM
'''
this script is to train LLM on filtered generated data. The two major usage is:
1. train baseline methods
2. train modelL in ADADF
'''

os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
logging.basicConfig(level=logging.INFO)
logger = get_logger(__name__)
device = None


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="")
    peft_model_path: str = field(default="")


@dataclass
class DataArguments:
    data_path: str = field(
        default="", metadata={"help": "Path to the training data."}
    )
    eval_data_path: str = field(
        default=None, metadata={"help": "Path to the evaluation data."}
    )
    valid_data_path: str = field(
        default=None, metadata={"help": "valid data path, name:split"}
    )
    temp_data_path: str = field(
        default=None
    )
    dataset_name: str = field(
        default=None
    )
    lazy_preprocess: bool = False
    special_weight_path: str = field(
        default="", metadata={"help": "special weight"}
    )
    unlearning_portion: float = field(
        default=0.25
    )
    arrange: str = field(
        default="interpolation", metadata={"help": "interpolation, ahead"}
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    vocab_size: int = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=800,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    use_lora: bool = False

    unlearning_alpha: float = field(
        default=0.2
    )
    seed: int = field(
        default = 114514
    )
    data_seed: int = field(
        default = 114514
    )
    unlearning_loss: str = field(
        default="GA"
    )


@dataclass
class LoraArguments:
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["c_attn", "c_proj", "w1", "w2"]
    )
    lora_weight_path: str = ""
    lora_bias: str = "none"
    q_lora: bool = False


def load_valid_data(tokenizer: transformers.PreTrainedTokenizer, data_args, training_args, logger, is_chat_model = True):
    logger.info("loading qasc valid data.........")
    qasc_data = TEST_DATA["qasc"]()["inputs"]
    qasc_data = qasc_data[:512]
    qasc_dataset = SupervisedDataset(
        qasc_data,
        tokenizer=tokenizer,
        max_len=training_args.model_max_length,
        is_chat_model = is_chat_model
    )
    logger.info("loading gsm8k valid data.........")
    gsm8k_data = TEST_DATA["gsm8k"]()["inputs"]
    gsm8k_data = gsm8k_data[:512]
    gsm8k_dataset = SupervisedDataset(
        gsm8k_data,
        tokenizer=tokenizer,
        max_len=training_args.model_max_length,
        is_chat_model = is_chat_model
    )

    return DatasetDict({
        "qasc_valid": qasc_dataset, 
        "gsm8k_valid": gsm8k_dataset, 
    })



def load_train_data(tokenizer: transformers.PreTrainedTokenizer, data_args, max_len):
    train_data = TRAIN_DATA[data_args.dataset_name]()
    train_dataset = SupervisedDataset(
        train_data,
        tokenizer=tokenizer,
        max_len=max_len,
    )
    return train_dataset

def load_unlearning_data(tokenizer: transformers.PreTrainedTokenizer, data_args, training_args, logger, is_chat_model = True):
    max_len = training_args.model_max_length
    unlearning_portion = data_args.unlearning_portion
    unlearning_alpha = training_args.unlearning_alpha

    if len(data_args.data_path) <= 0:
        neg_samples = []
    else:
        neg_files = data_args.data_path.strip().split(";")
        neg_samples = []
        for file in neg_files:
            logger.info("load neg data from {}........".format(file))
            with jsonlines.open(file, "r") as reader:
                for obj in reader:
                    neg_samples.append(
                        [
                            {"role": "user", "content": obj["user"]},
                            {"role": "assistant", "content": obj["assistant"]}
                        ]
                    )
    if data_args.dataset_name == "customized":
        assert unlearning_portion == 0
        logger.info("Use customized data from {}!".format(data_args.data_path))
        train_data = neg_samples # use customized data
    elif ";" in data_args.dataset_name:
        train_data = []
        names = data_args.dataset_name.split(";")
        for name in names:
            train_data.append(TRAIN_DATA[name]())
        train_data = mix_multi_data(train_data)
    elif "+" in data_args.dataset_name:
        train_data = []
        names = data_args.dataset_name.split("+")
        for name in names:
            train_data.append(TRAIN_DATA[name]())
        train_data = mix_multi_data(train_data)
    else:
        train_data = TRAIN_DATA[data_args.dataset_name]()


    max_neg_n = int(len(train_data) * (unlearning_portion/(1-unlearning_portion)))
    total_neg_num = min(len(neg_samples), max_neg_n)
    logger.info("pos data number is {}, neg data number is {}".format(len(train_data), total_neg_num))
    if total_neg_num <= 0:
        total_data = copy.deepcopy(train_data)
        weights = [1] * len(train_data)
    elif data_args.arrange == "ahead":
        total_data = copy.deepcopy(neg_samples[:total_neg_num])
        weights = [-unlearning_alpha] * total_neg_num
        total_data.extend(copy.deepcopy(train_data))
        weights.extend([1]*len(train_data))
    elif data_args.arrange == "random":
        total_data = copy.deepcopy(neg_samples[:total_neg_num])
        weights = [-unlearning_alpha] * total_neg_num
        total_data.extend(copy.deepcopy(train_data))
        weights.extend([1]*len(train_data))
        length = len(total_data)
        idx = list(range(length))
        random.shuffle(idx)
        shuffled_data = [total_data[i] for i in idx]
        shuffled_weights = [weights[i] for i in idx]
        total_data = shuffled_data
        weights = shuffled_weights
    else:
        round_n = int(1 / unlearning_portion)
        logger.info("round number is {}".format(round_n))
        total_data = []
        weights = []
        neg_p = 0
        for i in range(len(train_data)):
            if i % (round_n - 1) == 0 and neg_p < total_neg_num:
                total_data.append(neg_samples[neg_p])
                neg_p += 1
                weights.append(-unlearning_alpha)
            total_data.append(train_data[i])
            weights.append(1)
    train_dataset = SupervisedDataset(
        total_data,
        tokenizer=tokenizer,
        max_len=max_len,
        weights=weights,
        is_chat_model = is_chat_model
    )
    return train_dataset


def baseline_ds():
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments, LoraArguments)
    )
    parsed_args = parser.parse_args_into_dataclasses()
    (
        model_args,
        data_args,
        training_args,
        lora_args,
    ) = parsed_args

    os.makedirs(training_args.output_dir, exist_ok=True)
    training_args.logging_dir = os.path.join(training_args.output_dir, "logs")
    with open(os.path.join(training_args.output_dir, "args.log"), "w") as f:
        f.write(str(parsed_args))

    logger.info('Initializing model...')
    modelL, tokenizerL = build_model(model_args, training_args, lora_args, logger)
    tokenizerL.pad_token = tokenizerL.eos_token
    tokenizerL.pad_token_id = tokenizerL.eos_token_id
    training_args.vocab_size = modelL.config.vocab_size
    modelL.to(device)

    logger.info('Loading unlearning data...')

    train_dataset = load_unlearning_data(tokenizerL, data_args, training_args, logger, is_chat_model = ("Instruct" in model_args.model_name_or_path))
    valid_datasets = load_valid_data(tokenizerL, data_args, training_args, logger, is_chat_model = ("Instruct" in model_args.model_name_or_path))
    trainer = MyTrainer(
        modelL,
        training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_datasets
    )
    trainer.train()


if __name__ == "__main__":
    seed = 114514
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["WANDB_PROJECT"]="unlearning"
    os.environ["WANDB_DIR"]="/aifs4su/rubickjiang/wandb"
    os.environ["WANDB_LOG_MODEL"]="false"
    os.environ["WANDB_WATCH"]="false"

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    baseline_ds()


