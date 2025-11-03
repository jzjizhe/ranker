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
from src.ranker_structure import RankModel_Transformer
from src.utils import floatify
import pdb
from collections import Counter

timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

cand_num = 20

class RankDataset(Dataset):
    def __init__(self, folders):
        self.candidate_hstates = []
        self.labels = []

        for folder in folders:
            # Load data from each folder
            context_hstates, cand_hstates, desc = load_single_data(folder)
            labels = [item["correctness"] for item in desc["predictions"]]  # Extract labels (list of 300)
            labels = torch.tensor(labels, dtype=torch.bool)

            self.candidate_hstates.append(cand_hstates[:cand_num])
            self.labels.append(labels[:cand_num])

    def __len__(self):
        return self.labels.size(0)

    def __getitem__(self, idx):
        return self.candidate_hstates[idx], self.labels[idx]


def load_single_data(path):
    data = torch.load(
        os.path.join(path, "hidden_states.pt"),
        weights_only=False,
        map_location="cpu",
    )
    context_hstates = data["prompt_hidden"]
    cand_hstates = data["cand_hidden"]
    with open(os.path.join(path, "description.json"), "r", encoding="utf-8") as f:
        desc = json.load(f)
    return context_hstates, cand_hstates, desc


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
        for candidate_hstates, labels in dataset:
            # print("answers: ", answers)
            # print("true_answer: ", true_answer)
            # pdb.set_trace()
            candidate_hstates = candidate_hstates[:test_num].to(device)
            labels = labels[:test_num].to(device)
            outputs = ranker(candidate_hstates)
            _, predicted = torch.max(outputs, dim=0)

            equal_elements = labels[predicted]
            ranker_correct += equal_elements.sum().item()
            total += 1

    ranker_accuracy = round(100 * ranker_correct / total, 2)
    return ranker_accuracy


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a ranker with cross-attention for ranking"
    )

    parser.add_argument(
        "--batch_size", type=int, default=16, help="Batch size for training"
    )

    parser.add_argument("--gpu", type=int, default=9, help="GPU device number to use")
    parser.add_argument(
        "--root_dir",
        type=str,
        default="/data2/hhzhang/llmrs/sampling_hidden/Qwen2.5-Coder-1.5B-Instruct/gsm8k_test_set_300",
        help="Root directory containing the data folders",
    )
    # parser.add_argument("--model_path", type=str, default="/data2/data/qwen/Qwen2.5-1.5B")
    parser.add_argument("--ranker", type=str, default="trans", help="ranker structure")

    args = parser.parse_args()
    return args


def main():
    args = parse_args()

    device =  torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    ranker_path = "/data2/hhzhang/llmrs/ranker/Qwen2.5-Coder-1.5B-Instruct_cand10_halfTrue/reward-filtered-multipos-layers4-lr0.01-epoch10-numheads12-bz1024-dp0.1-sgd-20250102200726/Epoch_10-TestA_57.5-TrainL_2.1.pth"

    ranker = torch.load(ranker_path, map_location=device)

    folder_list = get_folders_in_batches(args.root_dir)
    dataset = RankDataset(folder_list)

    test_num_ls, reward_acc_ls = [], []
    for test_num in range(10, cand_num+1, 10):
        reward_acc = evaluate_accuracy(ranker, dataset, device, test_num)
        test_num_ls.append(test_num)
        reward_acc_ls.append(reward_acc)
    print("*"*100)
    print(f"test_num: {test_num_ls}")
    print(f"reward accuracy: {reward_acc_ls}")
    print("*" * 100)
    print("*" * 100)


if __name__ == "__main__":
    main()
