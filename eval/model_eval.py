import json
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import math
import os
import argparse
import random
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm
from datetime import datetime
import logging
from collections import Counter

timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

cand_num = 50

class RankDataset(Dataset):
    def __init__(self, folders):

        self.labels = []
        self.answers = []
        self.true_answers = []

        for folder in folders:
            # Load data from each folder
            desc = load_single_data(folder)
            labels = [
                item["correctness"] for item in desc["predictions"]
            ]  # Extract labels (list of 300)
            labels = torch.tensor(labels, dtype=torch.bool)
            self.true_answers.append(desc["answer_value"])
            self.labels.append(labels[:cand_num])

            answers = []
            for item in desc["predictions"]:
                answers.append(item["solving_res"])
            self.answers.append(answers[:cand_num])

    def __len__(self):
        return self.labels.size(0)

    def __getitem__(self, idx):
        return (
            self.labels[idx],
            self.answers[idx],
            self.true_answers[idx],
        )


def load_single_data(path):
    with open(path, "r", encoding="utf-8") as f:
        desc = json.load(f)
    return desc


def get_files_in_batches(root_dir):
    all_files = [
        os.path.join(root_dir, file)
        for file in os.listdir(root_dir)
        if file.endswith(".json")
    ]
    return all_files


def get_folders_in_batches(root_dir):
    all_folders = [
        os.path.join(root_dir, folder)
        for folder in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, folder))
    ]
    return all_folders


def validate_most_frequent_answer(answers, true_answer):
    # Count occurrences of each element in the answers list
    filtered_answers = [item for item in answers if item is not None]
    if len(filtered_answers) == 0:
        return False
    answer_counts = Counter(filtered_answers)

    # Find the most frequent element
    most_frequent = answer_counts.most_common(1)[0][0]

    # print(answer_counts)
    # print(most_frequent)
    # print(true_answer)

    if most_frequent and most_frequent == float(true_answer):
        return True
    else:
        return False


def evaluate_accuracy(dataset, test_num=10):

    first_correct = 0
    oracle_correct = 0
    random_correct = 0
    mv_correct = 0
    total = 0
    with torch.no_grad():
        for labels, answers, true_answer in dataset:
            labels = labels[:test_num]
            answers = answers[:test_num]
            first_correct += labels[0].item()
            random_correct += labels[random.randint(0, test_num-1)].item()
            oracle_correct += labels.sum().item() > 0
            mv_correct += validate_most_frequent_answer(answers, true_answer)
            total += 1

    first_accuracy = round(100 * first_correct / total, 2)
    oracle_accuracy = round(100 * oracle_correct / total, 2)
    mv_accuracy = round(100 * mv_correct / total, 2)
    random_accuracy = round(100 * random_correct / total, 2)
    return first_accuracy, oracle_accuracy, mv_accuracy, random_accuracy


def parse_args():
    parser = argparse.ArgumentParser(
        description="test model accuracy"
    )

    parser.add_argument(
        "--root_dir",
        type=str,
        default="/data2/hhzhang/llmrs/sampling_pred/Qwen2.5-1.5B-Instruct/gsm8k_test_set_300",
        help="Root directory containing the data folders",
    )

    args = parser.parse_args()
    return args


def main():
    args = parse_args()

    folder_list = get_files_in_batches(args.root_dir)
    dataset = RankDataset(folder_list)

    first_acc_ls, oracle_acc_ls, mv_acc_ls, random_acc_ls = [], [], [], []
    test_num_ls = []

    for test_num in range(10, cand_num+1, 10):
        first_acc, oracle_acc, mv_acc, random_acc = evaluate_accuracy(dataset, test_num)
        test_num_ls.append(test_num)
        first_acc_ls.append(first_acc)
        oracle_acc_ls.append(oracle_acc)
        mv_acc_ls.append(mv_acc)
        random_acc_ls.append(random_acc)
        print("*" * 100)
        print(f"test_num: {test_num}")
        print(f"first accuracy: {first_acc}")
        print(f"random accuracy: {random_acc}")
        print(f"mv accuracy: {mv_acc}")
        print(f"oracle accuracy: {oracle_acc}")

    print("*" * 100)
    print(f"test_num: {test_num_ls}")
    print(f"first accuracy: {first_acc_ls}")
    print(f"random accuracy: {random_acc_ls}")
    print(f"mv accuracy: {mv_acc_ls}")
    print(f"oracle accuracy: {oracle_acc_ls}")
    print("*" * 100)


if __name__ == "__main__":
    main()
