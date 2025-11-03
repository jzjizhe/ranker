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
from src.ranker_structure import RankModel_Transformer
from src.utils import floatify
import pdb
from collections import Counter
import itertools

timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

cand_num = 10

# ToDo: 验证集和测试集有偏差，需要详细分析，补上PAD试试
class RankDataset(Dataset):
    def __init__(self, folders, filtered=True):
        self.context_hstates = []
        self.candidate_hstates = []
        self.labels = []
        self.answers = []
        self.true_answers = []
        self.wrong_num=0

        for folder in folders:
            # Load data from each folder
            context_hstates, cand_hstates, desc = load_single_data(folder)
            labels = [item["correctness"] for item in desc["predictions"]]  # Extract labels (list of 300)
            labels = torch.tensor(labels, dtype=torch.bool)
            if filtered:
                remain_list = [
                    index
                    for index, item in enumerate(desc["predictions"][:cand_num])
                    if item["solving_res"] is not None
                ]
            else:
                remain_list = [
                    index
                    for index, item in enumerate(desc["predictions"][:cand_num])
                ]
            # remain_list=[i for i in range(cand_num)]
            if len(remain_list)==0:
                self.wrong_num+=1
                continue
            self.true_answers.append(desc["answer_value"])
            self.context_hstates.append(context_hstates.squeeze(0))

            answers=[]
            candidate_hstates_list=[]
            labels_list=[]
            for index in remain_list:
                answers.append(desc["predictions"][index]["solving_res"])
                candidate_hstates_list.append(cand_hstates[index])
                labels_list.append(labels[index])
            self.answers.append(answers)
            self.candidate_hstates.append(torch.stack(candidate_hstates_list))
            self.labels.append(torch.stack(labels_list))

            # pdb.set_trace()

        # self.context_hstates = torch.concat(self.context_hstates, dim=0)
        # self.candidate_hstates = torch.stack(self.candidate_hstates)
        # self.labels = torch.stack(self.labels)

    def __len__(self):
        return self.labels.size(0)

    def __getitem__(self, idx):
        return self.context_hstates[idx], self.candidate_hstates[idx], self.labels[idx], self.answers[idx], self.true_answers[idx]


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


def get_folders_in_batches(root_dir, dataset_type, split="test"):
    if dataset_type=="single":
        all_folders = [
            os.path.join(root_dir, folder)
            for folder in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, folder))
        ]
        random.shuffle(all_folders)
        return all_folders
    elif dataset_type[:3]=="all":
        layer=dataset_type[3:]
        all_folders = list(itertools.chain(*[[
            os.path.join(root_dir, category, folder)
            for folder in os.listdir(os.path.join(root_dir, category))
            if os.path.isdir(os.path.join(root_dir, category, folder))
        ] for category in os.listdir(root_dir) if f"_{layer}" in category and split in category and "100" in category and "math" in category]))
        random.shuffle(all_folders)
        return all_folders


def validate_most_frequent_answer(answers, true_answer, labels):
    # Count occurrences of each element in the answers list
    filtered_answers = [item for item in answers if item is not None]
    if len(filtered_answers) == 0:
        return False
    answer_counts = Counter(filtered_answers)

    # Find the most frequent element
    most_frequent = answer_counts.most_common(1)[0][0]
    index = answers.index(most_frequent)

    # print(answer_counts)
    # print(most_frequent)
    # print(true_answer)

    if most_frequent and labels[index]:
        return True
    else:
        return False


def evaluate_accuracy(ranker, dataset, device, args):
    ranker.eval()
    ranker_correct = 0
    first_correct = 0
    oracle_correct = 0
    random_correct = 0
    mv_correct = 0
    total = 0
    with torch.no_grad():
        for context_hstates, candidate_hstates, labels, answers, true_answer in dataset:
            # print("answers: ", answers)
            # print("true_answer: ", true_answer)
            context_hstates, candidate_hstates = context_hstates.unsqueeze(0).to(device), candidate_hstates.unsqueeze(0).to(device)
            labels = labels.to(device)
            outputs = ranker(candidate_hstates, context_hstates)
            _, predicted = torch.max(outputs, dim=1)
            # if not answers[predicted]:
            #     print("ranker predicted: ", answers[predicted])
            #     print("answers: ", answers)
            #     print("true_answer: ", true_answer)
            equal_elements = labels[predicted]
            ranker_correct += equal_elements.sum().item()

            first_correct += labels[0].item()
            oracle_correct += labels.sum().item()>0
            mv_correct += validate_most_frequent_answer(answers, true_answer, labels)
            total += candidate_hstates.size(0)
            # pdb.set_trace()

    print("wrong_num: ", dataset.wrong_num)
    if args.filtered:
        total+=dataset.wrong_num
    ranker_accuracy = 100 * ranker_correct / total
    first_accuracy = 100 * first_correct / total
    oracle_accuracy = 100 * oracle_correct / total
    mv_accuracy = 100 * mv_correct / total
    print(ranker_correct, first_correct, oracle_correct, mv_correct, total)
    return ranker_accuracy, first_accuracy, oracle_accuracy, mv_accuracy


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a ranker with cross-attention for ranking"
    )

    parser.add_argument(
        "--batch_size", type=int, default=16, help="Batch size for training"
    )

    parser.add_argument("--gpu", type=int, default=0, help="GPU device number to use")
    parser.add_argument(
        "--root_dir",
        type=str,
        default="/data2/data/llmrs/sampling_hidden/Qwen2.5-7B-Instruct/",
        help="Root directory containing the data folders",
    )
    # /cpfs/tianqi/llmrs/sampling_hidden/Llama-3.1-8B-Instruct/gsm8k_test_set_100
    # parser.add_argument("--model_path", type=str, default="/data2/data/qwen/Qwen2.5-1.5B")
    parser.add_argument("--ranker", type=str, default="trans", help="ranker structure")
    parser.add_argument("--filtered", action="store_true", default=False)

    args = parser.parse_args()
    return args


def main():
    args = parse_args()

    device =  torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    ranker_path = "/data1/hhzhang/llmrs/ranker/Qwen2.5-7B-Instruct_cand10_halfTrue/trans-multipos-layers1-lr0.1-epoch5-10-numheads16-bz1024-dp0.1-sgd-momentum0.0-wd0.0001-cand10-correct-random-sample500-filtered-True-criteriondpo-schedulecosine-dataset_layer28-20250127185918/best.pth"

    ranker = torch.load(ranker_path, map_location=device)

    folder_list = get_folders_in_batches(args.root_dir, "all28", "test")
    dataset = RankDataset(folder_list, args.filtered)

    ranker_acc, first_acc, oracle_acc, mv_acc = evaluate_accuracy(ranker, dataset, device, args)
    print("*"*100)
    print(f"ranker accuracy: {ranker_acc:.2f}%")
    print(f"first accuracy: {first_acc:.2f}%")
    print(f"oracle accuracy: {oracle_acc:.2f}%")
    print(f"mv accuracy: {mv_acc:.2f}%")
    print("*" * 100)


if __name__ == "__main__":
    main()
