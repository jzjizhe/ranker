import json
import os
import sys

sys.path.append("./")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from tqdm import tqdm
import argparse
import pdb
import logging
from datetime import datetime
import re
from src.utils import process_save_name, floatify
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")


task_name = "mbpp_test_100"
part = 0

data_path = "/data2/data/llmrs/sampling_pred"
out_path = "/data2/data/llmrs/sampling_hidden"
model_path = "/data2/data/qwen/Qwen2.5-7B-Instruct"
model_name = model_path.split("/")[-1]
data_path = os.path.join(data_path, model_name, task_name)
# out_path = os.path.join(out_path, model_name, output_name)
half = True

# data_path="test_hidden/example.json"
# out_path="test_hidden/"

# 设置prompt
instruction = '<|im_start|>system\nYou are an expert Python programmer.<|im_end|>\n<|im_start|>user\nWrite a Python function based on the following instructions and test example. Please ensure that the function is clearly marked with a start and end so I can easily extract it from your output.\n\nInstructions:\n{question}\n\nTest Example:\n{test_list[0]}\n\nPlease provide your code with clear start and end markers, like so:\n\n# START OF CODE\ndef {function_name}(input):\n    # Function code here\n    return result\n# END OF CODE<|im_end|>\n<|im_start|>assistant\n'
answer_trigger = "boxed{X}"
cot_trigger = "<|im_end|>\n<|im_start|>assistant\n"

batch_size = 10  # 设置batch大小

# 设置设备
gpu = 0
device = torch.device(f"cuda:{gpu}")


def read_json_list(file_path, part=0):
    # data_list = os.listdir(file_path)
    file_list = [os.path.join(file_path, item) for item in os.listdir(file_path) if not item.startswith("0") and not item.startswith(".")]
    file_list.sort()
    length = len(file_list)
    if part == 1:
        file_list = file_list[:length//3]
    elif part == 2:
        file_list = file_list[length//3:length//3*2]
    elif part == 3:
        file_list = file_list[length//3*2:]
    data_list = []
    for file in file_list:
        print(f"reading file {file}")
        with open(file, "r", encoding="utf-8") as file:
            data = json.load(file)
            data_list.append(data)
    return data_list


def save_data(item_id, prompt_hidden, cand_hidden, data_dict):
    layer_list = [int(0.3*29), int(0.6*29), 28]
    for layer in range(cand_hidden.shape[1]):
        output_name = f"{task_name}_{layer_list[layer]}"
        output_path = os.path.join(out_path, model_name, output_name)
        save_dir = os.path.join(output_path, item_id)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        hidden_file = os.path.join(save_dir, "hidden_states.pt")
        json_file = os.path.join(save_dir, "description.json")
        torch.save({"prompt_hidden": prompt_hidden[:, layer], "cand_hidden": cand_hidden[:, layer]}, hidden_file)
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(data_dict, f, ensure_ascii=False, indent=4)


def get_res_hidden(model, tokenizer, cand_input_list, prompt_ids, batch_size):
    cand_hidden_list = []
    cand_confidence_list = []
    
    temp_list = []
    with torch.no_grad():
        context_output = model(prompt_ids, output_hidden_states=True)
    for layer in [int(0.3*len(context_output.hidden_states)), int(0.6*len(context_output.hidden_states)), len(context_output.hidden_states)-1]:
        prompt_hidden = context_output.hidden_states[layer][:, -1]
        temp_list.append(prompt_hidden)
    prompt_hidden = torch.stack(temp_list, dim=1)
    
    for i in range(0, len(cand_input_list), batch_size):
        batch_inputs = cand_input_list[i : i + batch_size]
        
        cand_input_bch = tokenizer(batch_inputs, return_tensors="pt", padding=True).to(
            device
        )

        with torch.no_grad():
            cand_outputs = model(**cand_input_bch, output_hidden_states=True)
        temp_list = []
        for layer in [int(0.3*len(context_output.hidden_states)), int(0.6*len(context_output.hidden_states)), len(context_output.hidden_states)-1]:
            cand_hidden = cand_outputs.hidden_states[layer][:, -1]
            temp_list.append(cand_hidden)
        cand_hidden = torch.stack(temp_list, dim=1)
        cand_hidden_list.append(cand_hidden)

        # cand_hidden = cand_outputs.hidden_states[layer][:, -1]
        # cand_hidden_list.append(cand_hidden)

        del cand_input_bch, cand_outputs
        torch.cuda.empty_cache()
    del context_output
    torch.cuda.empty_cache()

    cand_hidden = torch.cat(cand_hidden_list, dim=0)
    return prompt_hidden, cand_hidden

def truncate_cand_new(prompt, text):
    text = text.split("<|endoftext|>")[0]
    return f"{prompt}{text}", None, None

def truncate_cand(prompt, text):

    # Pattern to match 'boxed{X}' where X can be any content
    pattern = r"boxed\{(.*?)\}"

    # Find all occurrences of the pattern
    matches = list(re.finditer(pattern, text))

    if not matches:
        processed_text = f"{prompt}{text}"
        return processed_text, None, None, None

    # # Get the last match
    # last_match = matches[-1]
    # start_index = last_match.start()
    # end_index = last_match.end()

    # Get the first match
    first_match = matches[0]
    start_index = first_match.start()
    end_index = first_match.end()

    # Extract the content inside the last 'boxed{X}'
    x_content = first_match.group(1)

    x_start_index = text.find(x_content, start_index)
    x_end_index = x_start_index + len(x_content)
    # print(text[x_start_index:x_end_index])

    # Extract the content after 'boxed{X}' up to the first space or newline
    text_after_answer = text[end_index:]
    # print(text_after_answer)
    index_space = text_after_answer.find(" ")
    index_newline = text_after_answer.find("\n")
    if index_space != -1 and index_newline != -1:
        processed_text = text[: end_index] + text_after_answer[: min(index_space, index_newline)]
    elif index_space == -1:
        processed_text = text[: end_index] + text_after_answer[:index_newline]
    elif index_newline == -1:
        processed_text = text[: end_index] + text_after_answer[:index_space]
    else:
        processed_text = text

    processed_text = f"{prompt}{processed_text}"
    x_start_index+=len(prompt)
    x_end_index+=len(prompt)

    return processed_text, x_content, x_start_index, x_end_index

def process_item(model, tokenizer, item, batch_size):
    question = item["question"]
    test_list = item["test_list"]
    function_name = item["function_name"]
    prompt = instruction.format(question=question, test_list=test_list, function_name=function_name)
    prompt_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    # prompt_ids_len = prompt_ids.shape[1]
    # with torch.no_grad():
    #     output = model(prompt_ids, output_hidden_states=True)

    # outputs.hidden_states: hidden_layer, [batch_size, seq_len, hidden_size]
    

    cand_input_list = []
    data_dict = {
        "item_id": item["item_id"],
        "prompt": prompt,
        "question": question,
        "code": item["code"],
        "test_list": item["test_list"],
        "function_name": item["function_name"],
        "is_correct": item["is_correct"],
        "predictions": [],
    }
    for res in item["predictions"]:
        cand_cpl = res["completion"]

        #cand_input, x_content, x_start_index, x_end_index = truncate_cand(prompt, cand_cpl)
        cand_input, x_start_index, x_end_index = truncate_cand_new(prompt, cand_cpl)
        # print("-"*100)
        # print(cand_input)
        # print("-"*100)
        cand_input_list.append(cand_input)
        data_dict["predictions"].append(
            {
                "completion": cand_input[len(prompt):],
                "solving_res": res["solving_res"],
                "correctness": res["correctness"],
            }
        )

    # TODO: 需要处理x_content的confidence
    prompt_hidden, cand_hidden = get_res_hidden(model, tokenizer, cand_input_list, prompt_ids, batch_size)
        
    # free memory
    # del batch
    # del outputs
    # del decoded_output
    # torch.cuda.empty_cache()

    return prompt_hidden, cand_hidden, data_dict

def main():
    # # 设置日志
    # log_dir = f"log/cand_hstates_confd_gen"
    # if not os.path.exists(log_dir):
    #     os.makedirs(log_dir)
    # log_file = os.path.join(log_dir, f"{model_name}_{timestamp}.log")
    # logging.basicConfig(level=logging.INFO, format="", filename=log_file)

    # 加载模型和tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        output_hidden_states=True,
        torch_dtype=torch.bfloat16 if half else torch.float32,
    )
    model.to(device)
    model.eval()

    data_list = read_json_list(data_path, part=part)
    for item in tqdm(data_list):
        processed_item_id = process_save_name(item["item_id"])
        # if os.path.exists(os.path.join(out_path, processed_item_id)):
        #     print(f"item {item['item_id']} already processed")
        #     continue
        print(f"processing item {processed_item_id}")
        prompt_hidden, cand_hidden, data_dict = process_item(model, tokenizer, item, batch_size)
        save_data(processed_item_id, prompt_hidden, cand_hidden, data_dict)


if __name__ == "__main__":
    main()
