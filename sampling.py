# Copyright 2023 Bytedance Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from accelerate import Accelerator, InitProcessGroupKwargs
from collections import Counter
from dataclasses import dataclass, field, asdict
from datasets import Dataset
from datetime import timedelta
import deepspeed
from functools import partial
import json
import os
from src.python_engine import run_python_code
from src.utils import set_seed, write_data, floatify, process_save_name
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
from typing import Dict
import regex as re


tqdm = partial(tqdm, ncols=0, leave=False)

TIMEOUT = 10
instruction = None
cot_trigger = None
answer_trigger = None


def setup_cot(src_name, engine):
    assert src_name in ["gsm8k", "mathqa", "svamp", "mathqa-numeric", "mathalgebra", "mathgeometry", "mathc&p", "mathnt", "mathprecalculus", "mathprealgebra", "mathinalgebra"]
    global instruction
    global cot_trigger
    global answer_trigger
    # Complete output is in this form: f'{instruction}{question.strip()}{cot_trigger}{answer_cot.strip()}'
    # cot_trigger = "\nAnswer reasoning:\n"
    cot_trigger = "<|im_end|>\n<|im_start|>assistant\n"
    answer_trigger = "boxed{X}"
    if engine == "python":  
        instruction = "You are a Python programmer. Your task is to write a Python function that solves the given problem. Provide only the solution function without any additional content or explanations. \n\nQuestion:\n"
    elif engine == "nl":
        instruction = 'You are a math expert. Your task is to solve the given math problem step by step and present the answer in the following format: "\\boxed{X}". \n\nQuestion:\n'

    return

def get_data_list(input_path, save_path):
    raw_list=json.load(open(input_path, "r"))
    filtered_list=[]
    save_list=[item.split(".")[0] for item in os.listdir(save_path) if item.endswith(".json") and not item.startswith("0")]
    for item in raw_list:
        if process_save_name(item["item_id"]) not in save_list:
            filtered_list.append(item)
    return filtered_list


post_process_final_answer_fn_mapper = {
    "gsm8k": lambda x: float(x.replace(",", "").strip()),
    "svamp": lambda x: float(x.replace(",", "").strip()),
    "mathqa": lambda x: x.lower().replace('"', "").replace("'", "").strip(),
    "mathqa-numeric": lambda x: float(x.replace(",", "").replace("%", "").strip()),
    "mathalgebra": lambda x:x,
    "mathgeometry": lambda x:x,
    "mathc&p": lambda x:x,
    "mathnt": lambda x:x,
    "mathprecalculus": lambda x:x,
    "mathprealgebra": lambda x:x,
    "mathinalgebra": lambda x:x,
}
### the answer_cot is a list of answer_cot

def process_cot_nl(res, answer_trigger):
    processed_cot = res.split(answer_trigger[:-2])
    if len(processed_cot) <= 1:
        return None
    else:
        return floatify(processed_cot[1].split("}")[0].strip())
    
def extract_boxed_answer(text):
    """
    使用正则表达式提取 \boxed{} 中的答案。
    """
    match = re.findall(r'boxed\{((?:[^\{\}]|\{(?:[^\{\}]|\{[^\{\}]*\})*\})*)\}', text)
    # if not match:
    #     print("None!", text)
    return match[-1] if match else None

post_process_answer_cot_fn_mapper = {
    ("python", "gsm8k"): lambda answer_cot: [
        floatify(res) for res in run_python_code(programs=answer_cot, TIMEOUT=TIMEOUT)
    ],
    ("python", "svamp"): lambda answer_cot: [
        floatify(res) for res in run_python_code(programs=answer_cot, TIMEOUT=TIMEOUT)
    ],
    ("python", "mathqa"): lambda answer_cot: [
        str(res).lower().replace('"', "").replace("'", "").strip()
        for res in run_python_code(programs=answer_cot, TIMEOUT=TIMEOUT)
    ],
    ("python", "mathqa-numeric"): lambda answer_cot: [
        floatify(res) for res in run_python_code(programs=answer_cot, TIMEOUT=TIMEOUT)
    ],
    ("nl", "gsm8k"): lambda answer_cot: [
        process_cot_nl(res, answer_trigger) for res in answer_cot
    ],
    ("nl", "svamp"): lambda answer_cot: [
        process_cot_nl(res, answer_trigger) for res in answer_cot
    ],
    # 需要修改
    ("nl", "mathqa"): lambda answer_cot: [
        process_cot_nl(res, answer_trigger) for res in answer_cot
    ],
    ("nl", "mathqa-numeric"): lambda answer_cot: [
        process_cot_nl(res, answer_trigger) for res in answer_cot
    ],
    ("nl", "mathalgebra"): lambda answer_cot: [
        extract_boxed_answer(res) for res in answer_cot
    ],
    ("nl", "mathgeometry"): lambda answer_cot: [
        extract_boxed_answer(res) for res in answer_cot
    ],
    ("nl", "mathc&p"): lambda answer_cot: [
        extract_boxed_answer(res) for res in answer_cot
    ],
    ("nl", "mathnt"): lambda answer_cot: [
        extract_boxed_answer(res) for res in answer_cot
    ],
    ("nl", "mathprecalculus"): lambda answer_cot: [
        extract_boxed_answer(res) for res in answer_cot
    ],
    ("nl", "mathprealgebra"): lambda answer_cot: [
        extract_boxed_answer(res) for res in answer_cot
    ],
    ("nl", "mathinalgebra"): lambda answer_cot: [
        extract_boxed_answer(res) for res in answer_cot
    ],
}

compare_answer_fn_mapper = {
    "gsm8k": lambda extracted_ans, target_answer: abs(extracted_ans - target_answer)
    <= 1e-2,
    "svamp": lambda extracted_ans, target_answer: abs(extracted_ans - target_answer)
    <= 1e-2,
    "mathqa": lambda extracted_ans, target_answer: extracted_ans == target_answer,
    "mathqa-numeric": lambda extracted_ans, target_answer: abs(
        extracted_ans - target_answer
    )
    <= 1e-2,
    "mathalgebra": lambda extracted_ans, target_answer, model, tokenizer: verify_with_model(extracted_ans, target_answer, model, tokenizer),
    "mathgeometry": lambda extracted_ans, target_answer, model, tokenizer: verify_with_model(extracted_ans, target_answer, model, tokenizer),
    "mathc&p": lambda extracted_ans, target_answer, model, tokenizer: verify_with_model(extracted_ans, target_answer, model, tokenizer),
    "mathnt": lambda extracted_ans, target_answer, model, tokenizer: verify_with_model(extracted_ans, target_answer, model, tokenizer),
    "mathprecalculus": lambda extracted_ans, target_answer, model, tokenizer: verify_with_model(extracted_ans, target_answer, model, tokenizer),
    "mathprealgebra": lambda extracted_ans, target_answer, model, tokenizer: verify_with_model(extracted_ans, target_answer, model, tokenizer),
    "mathinalgebra": lambda extracted_ans, target_answer, model, tokenizer: verify_with_model(extracted_ans, target_answer, model, tokenizer),
}

def verify_with_model(extracted_ans, target_answer, model, tokenizer):
    model.eval()
    # <|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nGive me a short introduction to large language model.<|im_end|>\n<|im_start|>assistant\n
    prompt=f"<|im_start|>system\nYou are a math expert.\
    <|im_end|>\n<|im_start|>user\nI have an answer to a problem that needs verification. \
    The answer may involve complexity, and you should disregard the loss of units (if any) in both answers. \
    My answer is {extracted_ans}, and the correct answer is {target_answer}. \
    Please tell me whether my answer is correct or not in one word: 'Correct' or 'Incorrect'.<|im_end|>\n<|im_start|>assistant\n"
    source_text_res = tokenizer.encode_plus(
            prompt, max_length=1024, truncation=True, add_special_tokens=False
        )
    with torch.no_grad():
        outputs = model.module.generate(
                    torch.tensor([source_text_res['input_ids']]).to(torch.cuda.current_device()),
                    attention_mask=torch.tensor([source_text_res["attention_mask"]]).to(torch.cuda.current_device()),
                    max_new_tokens=10,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    do_sample=False
                )
    decoded_output = tokenizer.batch_decode(
                    outputs,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
    result = decoded_output[0].split("<|im_end|>\n<|im_start|>assistant\n")[-1]
    if "incorrect" in result.lower():
        return False
    elif "correct" in result.lower():
        return True
    else:
        print("Strange Verify Result", result, "extracted_ans", extracted_ans, "target_answer", target_answer)
        return False
    


def tokenize_fn(examples: Dict, tokenizer, src_name, engine):
    features = {
        "input_ids": [],
        "attention_mask": [],
        "answer_value": [],
        "answer_cot": [],
        "question": [],
        "item_id": [],
    }
    for idx, question in enumerate(examples["question"]):
        #text = f"{instruction}{question}{cot_trigger}"
        # <|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nGive me a short introduction to large language model.<|im_end|>\n<|im_start|>assistant\n
    
        text = f'<|im_start|>system\nYou are a math expert.<|im_end|>\n<|im_start|>user\nPlease solve the given math problem step by step and present the answer in the following format: "\\boxed{{X}}", where X is the answer.\n\nQuestion:\n{question}<|im_end|>\n<|im_start|>assistant\n'
        if (
            src_name in ["gsm8k", "mathqa", "svamp", "mathqa-numeric"]
            and engine == "python"
        ):
            text += f'def solution():\n    """{question}"""\n'
        source_text_res = tokenizer.encode_plus(
            text, max_length=1024, truncation=True, add_special_tokens=False
        )
        features["input_ids"].append(source_text_res["input_ids"])
        features["attention_mask"].append(source_text_res["attention_mask"])
        features["question"].append(question)
        features["answer_value"].append(examples["answer_value"][idx])
        features["answer_cot"].append(
            None if "answer_cot" not in examples else examples["answer_cot"][idx]
        )
        features["item_id"].append(examples["item_id"][idx])
    return features


def collate_fn(features, tokenizer):
    # print(features)
    batch = {"input_ids": [], "attention_mask": []}
    max_input_length = max(len(x["input_ids"]) for x in features)
    for feature in features:
        input_ids = feature["input_ids"]
        attention_mask = feature["attention_mask"]
        input_ids = [tokenizer.pad_token_id] * (
            max_input_length - len(input_ids)
        ) + input_ids
        attention_mask = [0] * (max_input_length - len(attention_mask)) + attention_mask
        batch["input_ids"].append(input_ids)
        batch["attention_mask"].append(attention_mask)
    # print(batch["input_ids"])
    batch["input_ids"] = torch.tensor(batch["input_ids"])
    batch["attention_mask"] = torch.tensor(batch["attention_mask"])
    return batch


def main(args):
    set_seed(42)
    # Init parameter
    model_name = args["model_name"]
    input_path = args["input_path"]
    save_dir = args["save_dir"]
    engine = args["engine"]
    batch_size = args["batch_size"]
    max_out_len = args["max_out_len"]
    num_return_sequences = args["num_return_sequences"]
    temperature = args["temperature"]
    do_sample = args["do_sample"]

    save_dir = os.path.join(
        save_dir, model_name.split("/")[-1], f"{input_path.split('/')[-1].split('.json')[0]}_{num_return_sequences}"
    )
    accelerator.print("save_dir:", save_dir)
    os.makedirs(save_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if "llama" in model_name.lower():
        tokenizer.pad_token = tokenizer.eos_token
    # tokenizer.pad_token_id = 1
    # tokenizer.eos_token_id = 2

    # loading training data
    raw_list = get_data_list(input_path, save_dir)
    raw_dataset = Dataset.from_list(raw_list)
    accelerator.print("Raw data:", raw_dataset)

    # processed_number = 0
    # raw_dataset = raw_dataset.select(range(processed_number, len(raw_dataset)))

    print(f"raw_dataset number: {len(raw_dataset)}")
    # print(f"processed number: {processed_number}")

    src_name = raw_dataset[0]["item_id"].split("_")[0]  # e.g., gsm8k_0, gsm8k_1, gsm8k_2, ...
    setup_cot(src_name, engine)
    accelerator.print("Using instruction:", instruction)
    accelerator.print("Using cot_trigger:", cot_trigger)
    accelerator.print("Using answer_trigger:", answer_trigger)
    tokenized_dataset = raw_dataset.map(
        tokenize_fn,
        fn_kwargs={
            "tokenizer": tokenizer,
            "src_name": src_name,
            "engine": engine,
        },
        batched=True,
        remove_columns=raw_dataset.column_names,
        load_from_cache_file=False,
        num_proc=8,
    )
    valid_dataloader = DataLoader(
        tokenized_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        collate_fn=partial(collate_fn, tokenizer=tokenizer),
    )

    # loading model

    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    model = model.eval()
    inf_config = {
        "replace_with_kernel_inject": False,
        "dtype": torch.bfloat16,
        "enable_cuda_graph": False,
        "tensor_parallel": {"tp_size": 1},
        "max_out_tokens": max_out_len,
        "min_out_tokens": 1,
    }
    model = deepspeed.init_inference(model=model, config=inf_config)
    all_results = []
    acc = 0
    for b_idx, batch in tqdm(
        enumerate(valid_dataloader), desc="Generating", total=len(valid_dataloader)
    ):
        with torch.no_grad():
            # model.module.reset_cache()

            print()
            print(tokenizer.decode(batch["input_ids"][0], skip_special_tokens=False))
            outputs = model.module.generate(
                batch["input_ids"].to(torch.cuda.current_device()),
                attention_mask=batch["attention_mask"].to(torch.cuda.current_device()),
                do_sample=do_sample,
                max_new_tokens=max_out_len,
                num_return_sequences=num_return_sequences,
                use_cache=True,
                temperature=temperature,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )  ## batch_size x num_return_sequence, sequence length

            cur_batch_size = len(outputs) // num_return_sequences
            if accelerator.is_main_process:
                decoded_output = tokenizer.batch_decode(
                    outputs,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                cur_idx = len(all_results)
                for b_item_idx in range(cur_batch_size):
                    if cur_idx + b_item_idx >= len(tokenized_dataset):
                        break
                    obj = tokenized_dataset[cur_idx + b_item_idx]
                    new_obj = {
                        "item_id": obj["item_id"],
                        "question": obj["question"],
                        "answer_value": obj["answer_value"],
                        "answer_cot": obj["answer_cot"],
                        "predictions": [],
                    }
                    execute_fn = post_process_answer_cot_fn_mapper[
                        (args["engine"], src_name)
                    ]
                    target_value = post_process_final_answer_fn_mapper[src_name](
                        obj["answer_value"]
                    )
                    prediction_cots = [
                        pred.split(cot_trigger)[-1]
                        for pred in decoded_output[
                            b_item_idx
                            * num_return_sequences : (b_item_idx + 1)
                            * num_return_sequences
                        ]
                    ]

                    #Save tmp file to debug
                    # write_data(
                    #     f"{save_dir}.tmp",
                    #     {**new_obj, "prediction_cots": prediction_cots, "decoded_output": decoded_output},
                    # )
                    # assert False

                    answer_counter = Counter()
                    for i, prediction_value in enumerate(execute_fn(prediction_cots)):
                        if src_name == "mathqa":
                            if len(prediction_value) != 1:
                                prediction_value = None
                        correctness = (
                            compare_answer_fn_mapper[src_name](
                                prediction_value, target_value, model, tokenizer
                            )
                            if prediction_value is not None
                            else False
                        )
                        new_obj["predictions"].append(
                            {
                                "completion": prediction_cots[i],
                                "solving_res": prediction_value,
                                "correctness": correctness,
                            }
                        )
                        if prediction_value is not None:
                            answer_counter[prediction_value] += 1

                    voting_answer = (
                        answer_counter.most_common(1)[0][0] if answer_counter else None
                    )
                    correctness = (
                        compare_answer_fn_mapper[src_name](voting_answer, target_value, model, tokenizer)
                        if voting_answer is not None
                        else False
                    )
                    acc += correctness
                    new_obj["most_voted_answer"] = voting_answer
                    new_obj["is_correct"] = correctness
                    all_results.append(new_obj)

                    save_name = process_save_name(new_obj["item_id"])
                    write_data(os.path.join(save_dir, f"{save_name}.json"), new_obj)
                    print(
                        f"current_acc: {acc} / {len(all_results)} = {acc/len(all_results)* 100}%"
                    )

        # free memory
        del batch
        del outputs
        del decoded_output
        torch.cuda.empty_cache()

    if accelerator.is_main_process:
        all_results = all_results[: len(tokenized_dataset)]
        write_data(f"{save_dir}.json", all_results)
        print(f"current_acc: {acc} / {len(all_results)} = {acc/len(all_results)* 100}%")


if __name__ == "__main__":
    from transformers import HfArgumentParser

    NONE_INT = -100
    NONE_STR = "None"

    @dataclass
    class Arguments:
        model_name: str = field(default="/data2/data/qwen/Qwen2.5-7B-Instruct")
        input_path: str = field(default="data/math_nt_train.json")
        save_dir: str = field(default="/data2/data/llmrs/sampling_pred/")
        engine: str = field(default="nl")
        batch_size: int = field(default=1)
        max_out_len: int = field(default=1024)
        num_return_sequences: int = field(default=100)
        temperature: float = field(default=1.5)
        do_sample: bool = field(default=True)

    parser = HfArgumentParser(Arguments)
    (args,) = parser.parse_args_into_dataclasses()
    args = asdict(args)
    for k, v in args.items():
        if v in [NONE_INT, NONE_STR]:
            args[k] = None
    print(args)
    accelerator = Accelerator(
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(seconds=18000))]
    )  # wait for processing upto 5hrs
    main(args)
