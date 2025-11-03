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

timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

cand_num = 10

# ToDo: 验证集和测试集有偏差，需要详细分析，补上PAD试试
class RankDataset(Dataset):
    def __init__(self, folders):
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
            remain_list = [
                index
                for index, item in enumerate(desc["predictions"][:cand_num])
                if floatify(item["solving_res"]) != None and item["solving_res"] != ""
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


def get_folders_in_batches(root_dir):
    all_folders = [
        os.path.join(root_dir, folder)
        for folder in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, folder))
    ]
    random.shuffle(all_folders)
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

    if most_frequent and most_frequent.strip() == true_answer.strip():
        return True
    else:
        return False


def evaluate_accuracy(ranker, dataset, device):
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

            # 将candidate_hstates第二个维度不足cand_num的用0补足，并且用key_pad中的True显示mask
            padded_cand = torch.zeros((1, cand_num, candidate_hstates.size(-1)), dtype=candidate_hstates.dtype, device=device)
            key_padding_mask = torch.ones((1, cand_num+1), dtype=torch.bool, device=device)

            actual_num_candidates = candidate_hstates.size(1)
            padded_cand[:, :actual_num_candidates, :] = candidate_hstates
            key_padding_mask[:, :actual_num_candidates+1] = False

            outputs = ranker(padded_cand, context_hstates, key_padding_mask)
            _, predicted = torch.max(outputs, dim=1)
            # if not answers[predicted]:
            #     print("ranker predicted: ", answers[predicted])
            #     print("answers: ", answers)
            #     print("true_answer: ", true_answer)
            equal_elements = labels[predicted]
            ranker_correct += equal_elements.sum().item()

            first_correct += labels[0].item()
            oracle_correct += labels.sum().item()>0
            mv_correct += validate_most_frequent_answer(answers, true_answer)
            total += candidate_hstates.size(0)
            # pdb.set_trace()

    print("wrong_num: ", dataset.wrong_num)
    total+=dataset.wrong_num
    ranker_accuracy = 100 * ranker_correct / total
    first_accuracy = 100 * first_correct / total
    oracle_accuracy = 100 * oracle_correct / total
    mv_accuracy = 100 * mv_correct / total
    return ranker_accuracy, first_accuracy, oracle_accuracy, mv_accuracy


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

    ranker_path = "/data2/hhzhang/llmrs/ranker/Qwen2.5-Coder-1.5B-Instruct_cand10_halfTrue/trans-filtered-multipos-layers10-lr5e-06-epoch10-numheads12-bz1024-dp0.1-adamw-20241225171714/Epoch_9-TestA_57.2-TrainL_0.1.pth"

    ranker = torch.load(ranker_path, map_location=device)

    folder_list = get_folders_in_batches(args.root_dir)
    dataset = RankDataset(folder_list)

    ranker_acc, first_acc, oracle_acc, mv_acc = evaluate_accuracy(ranker, dataset, device)
    print("*"*100)
    print(f"ranker accuracy: {ranker_acc:.2f}%")
    print(f"filtered first accuracy: {first_acc:.2f}%")
    print(f"oracle accuracy: {oracle_acc:.2f}%")
    print(f"mv accuracy: {mv_acc:.2f}%")
    print("*" * 100)


if __name__ == "__main__":
    main()
