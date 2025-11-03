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

data_path = "/data2/datasets/rank_cand10"
cand_num = 10

log_file = f"log/analysis/frequency_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(level=logging.INFO, format='', filename=log_file)

def load_tensor(file_path, file_description="tensor"):
    if not os.path.exists(file_path):
        logging.info(f"{file_path} does not exist")
        return None
    else:
        try:
            tensor = torch.load(file_path, weights_only=False, map_location="cpu")
            return tensor
        except Exception as e:
            logging.error(f"Failed to load {file_description} from {file_path}: {e}")
            return None


def get_hidden_states(data_id):
    file_path = os.path.join(data_path, data_id, "hidden_states.pt")
    return load_tensor(file_path, "hidden states")


def get_probs(data_id):
    file_path = os.path.join(data_path, data_id, "gt_topk_probs.pt")
    return load_tensor(file_path, "gt_topk_probs")


def get_indices(data_id):
    file_path = os.path.join(data_path, data_id, "gt_topk_indices.pt")
    return load_tensor(file_path, "gt_topk_indices")

def get_proportion(cnt):
    sum_cnt=[]
    c=0
    for i in cnt:
        c+=i
        sum_cnt.append(c)
    proportion = [round(sum_cnt[i]/sum_cnt[-1], 4) for i in range(cand_num+1)]
    return proportion


data_list = os.listdir(data_path)
data_list.sort()

count = [0 for _ in range(cand_num+1)]
for data_id in tqdm(data_list):
    gt_topk_probs = get_probs(data_id)
    gt_topk_indices = get_indices(data_id)
    if len(gt_topk_indices) < cand_num+1:
        logging.info(f"\nSkipping {data_id} due to insufficient number of candidates")
        continue
    gt_column = gt_topk_indices[:, 0]
    cand_columns = gt_topk_indices[:, 1:]
    for i in range(len(gt_column)):
        pos = torch.where(cand_columns[i] == gt_column[i])[0]
        if pos.numel() == 0:
            pos=-1
        count[pos] += 1

    proportion = get_proportion(count)
    logging.info(f"{data_id} ------ \nCount of correct candidates: {count}\nProportion of correct candidates: {proportion}\n")
