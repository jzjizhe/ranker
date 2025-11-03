import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import math

import argparse
import random
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm
from datetime import datetime
import logging
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.ranker_structure import RankModel_Transformer
from src.utils import floatify
import pdb
from collections import Counter
import concurrent.futures

timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

cand_num = 20

class RankDataset(Dataset):
    def __init__(self, tokenizer, folders):
        self.tokenizer = tokenizer
        self.candidate_sentences = []
        self.labels = []
        self.attention_mask = []

        # Use concurrent futures to process folders in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=30) as executor:
            results = list(tqdm(executor.map(self.process_test_folder, folders), desc="Loading test data", total=len(folders)))

        # Unzip the results into respective lists

        for cand_sentences, labels, attention_mask in results:
            self.candidate_sentences.append(cand_sentences)
            self.labels.append(labels)
            self.attention_mask.append(attention_mask)

    def process_test_folder(self, folder):
        desc = load_single_data(folder)
        labels = [item["correctness"] for item in desc["predictions"][:cand_num]]  # Extract labels (list of 300)
        labels = torch.tensor(labels, dtype=torch.bool)  # Convert label list to a tensor of shape (300,)
        cand_sentences = [f"{desc['prompt']}{item['solving_res']}" for item in desc["predictions"][:cand_num]]
        cand_sentences = self.tokenizer(cand_sentences, return_tensors="pt", padding=True)

        return cand_sentences.input_ids, labels, cand_sentences.attention_mask

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.candidate_sentences[idx],
            self.labels[idx],
            self.attention_mask[idx]
        )


def load_single_data(path):
    with open(os.path.join(path, "description.json"), "r", encoding="utf-8") as f:
        desc = json.load(f)
    return desc


def get_folders_in_batches(root_dir):
    all_folders = [
        os.path.join(root_dir, folder)
        for folder in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, folder))
    ]
    return all_folders


def evaluate_accuracy(ranker, dataset, device, test_num):
    ranker.eval()
    ranker_correct = 0
    total = 0
    with torch.no_grad():
        for candidate_hstates, labels, attention_mask in tqdm(dataset, desc="Evaluating for test_num " + str(test_num), total=len(dataset)):
            # print("answers: ", answers)
            # print("true_answer: ", true_answer)
            # pdb.set_trace()
            candidate_hstates = candidate_hstates[:test_num].to(device)
            labels = labels[:test_num].to(device)
            attention_mask = attention_mask[:test_num].to(device)
            outputs = ranker(input_ids=candidate_hstates, attention_mask=attention_mask)
            _, predicted = torch.max(outputs.logits, dim=0)

            equal_elements = labels[predicted]
            ranker_correct += equal_elements.sum().item()
            total += 1

    ranker_accuracy = round(100 * ranker_correct / total, 2)
    return ranker_accuracy


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a ranker with cross-attention for ranking"
    )

    parser.add_argument("--gpu", type=int, default=9, help="GPU device number to use")
    parser.add_argument(
        "--root_dir",
        type=str,
        default="/data2/hhzhang/llmrs/sampling_hidden/Qwen2.5-Coder-1.5B-Instruct/gsm8k_test_set_300",
        help="Root directory containing the data folders",
    )
    parser.add_argument("--ranker", type=str, default="trans", help="ranker structure")

    args = parser.parse_args()
    return args


def main():
    args = parse_args()

    device =  torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    ranker_path = "/data2/data/rewardmodel/Skywork-Reward-Llama-3.1-8B-v0.2"
    # ranker_path = "/data2/data/rewardmodel/roberta-base"
    ranker = AutoModelForSequenceClassification.from_pretrained(ranker_path, num_labels=1, torch_dtype=torch.bfloat16).to(device)
    tokenizer = AutoTokenizer.from_pretrained(ranker_path)

    folder_list = get_folders_in_batches(args.root_dir)
    dataset = RankDataset(tokenizer, folder_list)

    test_num_ls, reward_acc_ls = [], []
    for test_num in range(10, cand_num+1, 10):
        reward_acc = evaluate_accuracy(ranker, dataset, device, test_num)
        test_num_ls.append(test_num)
        print(f"test_num: {test_num}, reward_acc: {reward_acc}")
        reward_acc_ls.append(reward_acc)
    print("*"*100)
    print(f"test_num: {test_num_ls}")
    print(f"reward accuracy: {reward_acc_ls}")
    print("*" * 100)


if __name__ == "__main__":
    main()
