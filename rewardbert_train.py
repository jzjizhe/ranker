import json
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import math
import os
import gc
import argparse
import random
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm
from datetime import datetime
import logging
from src.ranker_structure import RankModel_Transformer
from src.utils import floatify
import concurrent.futures
import wandb
import pdb

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn as nn
import torch
import itertools

timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

cand_num = 10

# class SentenceScorer(nn.Module):
#     def __init__(self, model_name="/data2/data/bert/roberta-base", half=True):
#         super(SentenceScorer, self).__init__()
#         self.roberta = RobertaModel.from_pretrained(model_name, torch_dtype=torch.bfloat16 if half else torch.float32)
#         self.regressor = nn.Linear(self.roberta.config.hidden_size, 1)  # 输出一个标量
#         self.sigmoid = nn.Sigmoid()

#         if half:
#             self.to(torch.bfloat16)

#     def forward(self, input_ids, attention_mask):
#         outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
#         cls_output = outputs.last_hidden_state[:, 0, :]  # 提取[CLS] token的表示
#         score = self.regressor(cls_output)
#         return score


class RankDataset(Dataset):
    def __init__(self, tokenizer, folders, istrain=True):
        self.tokenizer = tokenizer
        self.candidate_sentences = []
        self.labels = []
        self.attention_mask = []
        self.istrain = istrain

        # Use concurrent futures to process folders in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            # Process each folder in parallel
            if istrain:
                results = list(tqdm(executor.map(self.process_folder, folders), desc="Loading train data", total=len(folders)))
            else:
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
        cand_sentences = [f"{desc['prompt']}{item['completion']}" for item in desc["predictions"][:cand_num]]
        cand_sentences = self.tokenizer(cand_sentences, return_tensors="pt", padding='max_length', max_length=1024, truncation=True)

        return cand_sentences.input_ids, labels, cand_sentences.attention_mask

    def process_folder(self, folder): 
        desc = load_single_data(folder)
        labels = [item["correctness"] for item in desc["predictions"]]  # Extract labels (list of 300)
        labels = torch.tensor(labels, dtype=torch.bool)  # Convert label list to a tensor of shape (300,)
        cand_sentences = [f"{desc['prompt']}{item['completion']}" for item in desc["predictions"]]
        cand_sentences = self.tokenizer(cand_sentences, return_tensors="pt", padding='max_length', max_length=1024, truncation=True)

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


def get_folders_in_batches(root_dir, dataset_type='all28', split=None):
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


def train_ranker_in_batches(
    ranker_path,
    train_dir,
    test_dir,
    num_epochs=5,
    lr=0.001,
    batch_size=16,
    gpu=9,
    save_dir="./ranker",
    opt="sgd",
    half=False,
    evaluate_only=False
):

    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")

    

    tokenizer = AutoTokenizer.from_pretrained(ranker_path)
    tokenizer.pad_token = tokenizer.eos_token

    # ranker = SentenceScorer().to(device)
    ranker = AutoModelForSequenceClassification.from_pretrained(
        ranker_path, num_labels=2, torch_dtype=torch.bfloat16
    ).to(device)
    
    ranker.config.pad_token_id = tokenizer.pad_token_id
    
    train_info = f"roberta-base-lr{lr}-epoch{num_epochs}-bz{batch_size}-{opt}"

    
    test_folders = get_folders_in_batches(test_dir, split="test")

    test_dataset = RankDataset(tokenizer, test_folders, istrain=False)
    
    if evaluate_only:
        test_accuracy = evaluate_accuracy(ranker, test_dataset, device)
        print(test_accuracy)
        return

    criterion = nn.BCEWithLogitsLoss()

    project_name = save_dir.split("/")[-1]
    id_name=f"gpt2"
    wandb.init(
        project=f"gpt2-{project_name}",
        config={
            "learning_rate": lr,
            "batch_size": batch_size,
            "optimizer": opt,
            "epochs": num_epochs,
            "gpu": gpu,
            "save_dir": save_dir,
            "half_precision": half,
            # "criterion": criterion,
        },
        id=f"{id_name}-{timestamp}",
    )

    log_file = "log/rewardbert_train/" + train_info + "-" + timestamp + ".log"
    logging.basicConfig(filename=log_file, level=logging.INFO, format="")

    # criterion = nn.CrossEntropyLoss()
    # criterion = "kl_div"

    if opt == "sgd":
        optimizer = optim.SGD(ranker.parameters(), lr=lr)
    elif opt == "adam":
        optimizer = optim.Adam(ranker.parameters(), lr=lr)
    elif opt == "adamw":
        optimizer = optim.AdamW(
            ranker.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-4
        )

    
    large_epochs = 5
    for large_epoch in range(large_epochs):
        train_folders = get_folders_in_batches(train_dir, split="train")
        used_folders_num = len(train_folders) // num_epochs
        for epoch_ in range(num_epochs):
            epoch = large_epoch * num_epochs + epoch_
            used_folders = train_folders[:used_folders_num]
            train_folders= train_folders[used_folders_num:]
            train_dataset = RankDataset(tokenizer, used_folders, istrain=True)

            train_loss, test_accuracy = train(
                ranker, train_dataset, criterion, optimizer, device, epoch, test_dataset, batch_size
            )

            logging.info("\n\n\n")
            logging.info(
                "***###------------------------------------------------------------###***"
            )
            logging.info(
                f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%"
            )
            logging.info(
                "***###------------------------------------------------------------###***"
            )



            del train_dataset
            gc.collect()
            torch.cuda.empty_cache()

        ranker_dir = os.path.join(save_dir, f"{train_info}-{timestamp}")
        if not os.path.exists(ranker_dir):
            os.makedirs(ranker_dir)
        ranker_save_path = os.path.join(
                ranker_dir,
                f"Epoch_{epoch+1}-TestA_{test_accuracy:.1f}-TrainL_{train_loss:.1f}",
            )

    ranker.save_pretrained(ranker_save_path)
    logging.info("\n")
    logging.info(f"ranker saved to {ranker_save_path}")


def train(ranker, train_dataset, criterion, optimizer, device, epoch, test_dataset, batch_size):
    ranker.train()
    total_loss = 0.0
    for step, (candidate_sentences, labels, attention_mask) in enumerate(train_dataset):
        # pdb.set_trace()
        candidate_sentences, labels, attention_mask = candidate_sentences.to(device), labels.to(device), attention_mask.to(device)
        optimizer.zero_grad()
        # logging.info(context_hstates.shape, candidate_sentences.shape, labels.shape)

        batch_loss = 0.0
        for batch_idx in range(0, len(candidate_sentences), batch_size):
            if batch_idx + batch_size > len(candidate_sentences):
                break
            batch_inputs = candidate_sentences[batch_idx:batch_idx+batch_size]
            batch_labels = labels[batch_idx:batch_idx+batch_size]
            batch_attention_mask = attention_mask[batch_idx:batch_idx+batch_size]
            #pdb.set_trace()

            outputs = ranker(input_ids=batch_inputs, attention_mask=batch_attention_mask)
            

            # pdb.set_trace()

            loss = criterion(outputs.logits.squeeze(-1), batch_labels.to(torch.bfloat16))

            loss.backward()
            optimizer.step()
            batch_loss += loss.item()

        total_loss += batch_loss/(len(candidate_sentences)//batch_size)

        if step % 10 == 0:
            wandb.log({
                "train_loss": loss.item(),
                "epoch": epoch + 1,
                "step": step + 1
            })
            print(f"Epoch {epoch + 1}, Step {step + 1}, Loss: {loss.item()}")
            logging.info(f"Epoch {epoch + 1}, Step {step + 1}, Loss: {loss.item()}")
        if step == len(train_dataset) - 1:
            test_accuracy = evaluate_accuracy(ranker, test_dataset, device)
            wandb.log({
                "test_accuracy": test_accuracy,
                "epoch": epoch + 1,
                "step": step + 1
            })
            ranker.train()

    return total_loss / len(train_dataset), test_accuracy


def evaluate_accuracy(ranker, test_dataset, device):
    ranker.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for candidate_sentences, labels, attention_mask in tqdm(test_dataset):
            candidate_sentences, labels, attention_mask = candidate_sentences.to(device), labels.to(device), attention_mask.to(device)
            outputs = ranker(input_ids=candidate_sentences, attention_mask=attention_mask)
            _, predicted = torch.max(outputs.logits[:, 1], dim=0)
            equal_elements = labels[predicted]
            correct += equal_elements.sum().item()
            # total += candidate_sentences.size(0)
            total += 1

    # pdb.set_trace()
    accuracy = 100 * correct / total
    return accuracy


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a ranker with cross-attention for ranking"
    )
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate")
    parser.add_argument(
        "--batch_size", type=int, default=50, help="Batch size for training"
    )
    parser.add_argument(
        "--epochs", type=int, default=10, help="Number of training epochs"
    )
    parser.add_argument("--gpu", type=int, default=0, help="GPU device number to use")
    parser.add_argument(
        "--train_dir",
        type=str,
        default="/data2/data/llmrs/sampling_hidden/Qwen2.5-7B-Instruct",
        help="Root directory containing the data folders",
    )
    parser.add_argument(
        "--test_dir",
        type=str,
        default="/data2/data/llmrs/sampling_hidden/Qwen2.5-7B-Instruct",
        help="Root directory containing the data folders",
    )
    parser.add_argument(
        "--model_path", type=str, default="/Qwen2.5-7B-Instruct"
    )
    parser.add_argument("--opt", type=str, default="adamw")
    parser.add_argument(
        "--save_dir",
        type=str,
        default="/data1/hhzhang/llmrs/reward_model",
        help="Directory to save the trained ranker",
    )
    parser.add_argument("--half", action="store_true", default=True)

    args = parser.parse_args()
    return args


def main():
    args = parse_args()

    model_name = args.model_path.split("/")[-1]
    save_dir = os.path.join(
        args.save_dir, f"{model_name}_gpt2_half{args.half}_code"
    )

    #ranker_path = "/data2/data/rewardmodel/gpt2"
    #ranker_path = "/cpfs/tianqi/llmrs/reward_model/Qwen2.5-1.5B-Math"
    ranker_path = "/data1/hhzhang/llmrs/reward_model/Qwen2.5-1.5B-Math1"

    # 训练模型
    train_ranker_in_batches(
        ranker_path=ranker_path,
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        num_epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        gpu=args.gpu,
        save_dir=save_dir,
        opt=args.opt,
        half=args.half,
        evaluate_only=True
    )


if __name__ == "__main__":
    main()
