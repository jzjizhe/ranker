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

filtered=False
padding = True
padding = padding and filtered

cand_num = 10

class RankDataset(Dataset):
    def __init__(self, folders, test_num):
        self.context_hstates = []
        self.candidate_hstates = []
        self.labels = []
        self.wrong_num=0

        for folder in folders:
            # Load data from each folder
            context_hstates, cand_hstates, desc = load_single_data(folder)
            labels = [item["correctness"] for item in desc["predictions"]]  # Extract labels (list of 300)
            labels = torch.tensor(labels, dtype=torch.bool)
            if filtered:
                remain_list = [
                    index
                    for index, item in enumerate(desc["predictions"][:test_num])
                    if floatify(item["solving_res"]) != None and item["solving_res"] != ""
                ]
            else:
                remain_list = [
                    index
                    for index in range(test_num)
                ]
            # remain_list=[i for i in range(cand_num)]
            if len(remain_list)==0:
                self.wrong_num+=1
                continue
            self.context_hstates.append(context_hstates.squeeze(0))

            candidate_hstates_list=[]
            labels_list=[]
            for index in remain_list:
                candidate_hstates_list.append(cand_hstates[index])
                labels_list.append(labels[index])
            self.candidate_hstates.append(torch.stack(candidate_hstates_list))
            self.labels.append(torch.stack(labels_list))

    def __len__(self):
        return self.labels.size(0)

    def __getitem__(self, idx):
        return self.context_hstates[idx], self.candidate_hstates[idx], self.labels[idx]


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


def evaluate_accuracy(ranker, dataset, device, test_num):
    ranker.eval()
    ranker_correct = 0
    total = 0
    with torch.no_grad():
        for context_hstates, candidate_hstates, labels in dataset:
            context_hstates, candidate_hstates = context_hstates.unsqueeze(0).to(device), candidate_hstates.unsqueeze(0).to(device)
            labels = labels.to(device)
            candidate_hstates = candidate_hstates[:,:test_num]
            labels = labels[:test_num]

            # 将candidate_hstates第二个维度不足cand_num的用0补足，并且用key_pad中的True显示mask
            if padding:
                padded_cand = torch.zeros((1, cand_num, candidate_hstates.size(-1)), dtype=candidate_hstates.dtype, device=device)
                key_padding_mask = torch.ones((1, cand_num+1), dtype=torch.bool, device=device)

                actual_num_candidates = candidate_hstates.size(1)
                padded_cand[:, :actual_num_candidates, :] = candidate_hstates
                key_padding_mask[:, :actual_num_candidates+1] = False

                outputs = ranker(padded_cand, context_hstates, key_padding_mask)
            else:
                outputs = ranker(candidate_hstates, context_hstates)
            _, predicted = torch.max(outputs, dim=1)
            equal_elements = labels[predicted]
            ranker_correct += equal_elements.sum().item()

            total += candidate_hstates.size(0)
            # pdb.set_trace()

    print("wrong_num: ", dataset.wrong_num)
    total+=dataset.wrong_num
    ranker_accuracy = round(100 * ranker_correct / total, 2)
    return ranker_accuracy


def parse_args():
    parser = argparse.ArgumentParser(
        description="test ranker accuracy"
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

    ranker_path = "/data2/hhzhang/llmrs/ranker/Qwen2.5-Coder-1.5B-Instruct_cand10_halfTrue/trans-filtered-multipos-layers10-lr5e-06-epoch10-numheads12-bz1024-dp0.1-adamw-20241225171714/Epoch_9-TestA_57.2-TrainL_0.1.pth"

    ranker = torch.load(ranker_path, map_location=device)

    folder_list = get_folders_in_batches(args.root_dir)

    test_num_ls, ranker_acc_ls = [], []
    for test_num in range(10, cand_num+1, 10):
        dataset = RankDataset(folder_list, test_num)
        ranker_acc = evaluate_accuracy(ranker, dataset, device, test_num)
        test_num_ls.append(test_num)
        ranker_acc_ls.append(ranker_acc)
        del dataset

    print("*"*100)
    print(f"filtered: {filtered}, padding: {padding}")
    print(f"test_num: {test_num_ls}")
    print(f"ranker accuracy: {ranker_acc_ls}")
    print("*" * 100)


if __name__ == "__main__":
    main()
