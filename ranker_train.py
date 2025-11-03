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
from src.ranker_structure import RankModel_Transformer, RankModel_MLP
from src.utils import floatify
import concurrent.futures
import wandb
import pdb
import itertools


timestamp = datetime.now().strftime("%Y%m%d%H%M%S")


# Done: 引入candidate_mask，再考虑是否需要随机sample正样本
# 应当需要sample正样本
# ToDo: 验证集和测试集有偏差，需要详细分析
class ProgressStep():
    def __init__(self):
        self.num = 0

class RankDataset(Dataset):
    def __init__(self, folders, cand_num=10, istrain=True, filtered=True, sample_num=500, correct_sample="random"):
        self.context_hstates = []
        self.candidate_hstates = []
        self.labels = []
        self.key_padding_mask = []
        self.filtered = filtered
        self.cand_num = cand_num
        self.sample_num = sample_num
        self.correct_sample = correct_sample

        # Use concurrent futures to process folders in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            # Process each folder in parallel
            if istrain:
                results = list(tqdm(executor.map(self.process_folder, folders), desc="Loading train data", total=len(folders)))
            else:
                results = list(tqdm(executor.map(self.process_test_folder, folders), desc="Loading test data", total=len(folders)))

        # Unzip the results into respective lists
        
        def transfer(nested_list):
            return list(itertools.chain(*filter(lambda x: x is not None, nested_list)))
        
        #print(results)
        a, b, c, d = zip(*results)
        print("----a----")
        self.context_hstates = transfer(a)
        print("----b----")
        self.candidate_hstates = transfer(b)
        print("----c----")
        self.labels = transfer(c)
        print("----d----")
        self.key_padding_mask = transfer(d)
        
        # for context_hstates, cand_hstates, labels, masks in results:
        #     if context_hstates is None:
        #         continue
        #     self.context_hstates.extend(context_hstates)
        #     self.candidate_hstates.extend(cand_hstates)
        #     self.labels.extend(labels)
        #     self.key_padding_mask.extend(masks)
        #     i = i + 1
        #     print(i)
        # pdb.set_trace()

        # Convert lists to tensors
        old_num_threads = torch.get_num_threads()
        print(old_num_threads)

        try:
            torch.set_num_threads(8)  # 临时设置线程数
            print("----a----")
            self.context_hstates = torch.concat(self.context_hstates, dim=0)  # (batch, feature_dim)
            print("----b----")

            self.candidate_hstates = torch.stack(self.candidate_hstates, dim=0)
            print("----c----")
            self.key_padding_mask = torch.stack(self.key_padding_mask, dim=0)
            print("----d----")
            self.labels = torch.stack(self.labels, dim=0)
        finally:
            # 恢复原始线程数设置
            torch.set_num_threads(old_num_threads)

        print("Dataset Init Finished!")
        # self.labels = torch.stack(self.labels)  # (batch, cand_num)

        # self.candidate_hstates = torch.stack(self.candidate_hstates)  # (batch, cand_num, feature_dim)
        # self.candidate_hstates, self.key_padding_mask, self.labels = self.pad_and_create_mask()

    def process_test_folder(self, folder):
        context_hstates, cand_hstates, desc = load_single_data(folder)
        labels = [item["correctness"] for item in desc["predictions"]]  # Extract labels (list of 300)
        labels = torch.tensor(labels, dtype=torch.bool)  # Convert label list to a tensor of shape (300,)
        if self.filtered:
            remain_labels = [item["solving_res"] is not None for item in desc["predictions"]]
            remain_labels = torch.tensor(remain_labels, dtype=torch.bool)
        else:
            remain_labels = [True for item in desc["predictions"]]
            remain_labels = torch.tensor(remain_labels, dtype=torch.bool)

        # sample_num = len(correct_indices)
        context_hstates_list = []
        cand_hstates_list = []
        labels_list = []
        mask_list = []

        for _ in range(self.sample_num):

            # sampled_indices=random.sample(range(len(labels)), cand_num)
            sampled_indices=[i for i in range(self.cand_num)]
            sampled_indices = torch.tensor(sampled_indices, dtype=torch.int64)
            elected = remain_labels[sampled_indices]
            sampled_indices = sampled_indices[elected]
            sampled_indices=sampled_indices.tolist()
            # random.shuffle(sampled_indices)

            # Create candidate hstates for the current group
            current_candidate_hstates = cand_hstates[sampled_indices]  # Shape (10, 1536)
            current_label = labels[sampled_indices]
            
            padded_tensor = torch.zeros(self.cand_num, context_hstates.size(-1), dtype=torch.bfloat16)
            X = current_candidate_hstates.size(0)
            padded_tensor[:X] = current_candidate_hstates
            
            mask = torch.ones(self.cand_num+1) 
            mask[:X+1] = 0 
            
            padded_label = torch.zeros(self.cand_num)
            padded_label[:X] = current_label

            # Add to the dataset's context, candidates, and labels
            context_hstates_list.append(context_hstates)  # Same context for all groups
            cand_hstates_list.append(padded_tensor)
            labels_list.append(padded_label)
            mask_list.append(mask)

        return (
            context_hstates_list,
            cand_hstates_list,
            labels_list,
            mask_list
        )

    def process_folder(self, folder): 
        context_hstates, cand_hstates, desc = load_single_data(folder)
        labels = [item["correctness"] for item in desc["predictions"]]  # Extract labels (list of 300)
        labels = torch.tensor(labels, dtype=torch.bool)  # Convert label list to a tensor of shape (300,)
        if self.filtered:
            remain_labels = [item["solving_res"] is not None for item in desc["predictions"]]
            remain_labels = torch.tensor(remain_labels, dtype=torch.bool)
        else:
            remain_labels = [True for item in desc["predictions"]]
            remain_labels = torch.tensor(remain_labels, dtype=torch.bool)


        # Find indices of correct and incorrect candidate hstates
        correct_indices = torch.nonzero(labels, as_tuple=True)[0].tolist()  # Indices where labels are True
        incorrect_indices = torch.nonzero(~labels, as_tuple=True)[0].tolist()  # Indices where labels are False

        context_hstates_list = []
        cand_hstates_list = []
        mask_list = []
        labels_list = []

        if len(correct_indices) == 0:
            # print(f"Have no correct samples in {folder.split('/')[-1]}")
            return None, None, None, None

        for _ in range(self.sample_num):
            # if len(correct_indices) == 0:
            #     break  #  Considered in if sample_num == 0

            # Randomly sample correct and incorrect candidates
            if self.correct_sample == "random":
                correct_index = random.choice(correct_indices)
                # sample 1 个正样本或者多个正样本
                # sampled_indices= [correct_index] + random.sample(incorrect_indices, cand_num - 1)
                sampled_indices= [correct_index] + random.sample(range(len(labels)), self.cand_num - 1)
                sampled_indices= list(set(sampled_indices))
            elif self.correct_sample == "fixed":
                correct_index = random.choice(correct_indices)
                sampled_indices= [correct_index] + [random.choice(incorrect_indices) for _ in range(self.cand_num - 1)]
            

            sampled_indices = torch.tensor(sampled_indices, dtype=torch.int64)
            elected = remain_labels[sampled_indices]
            sampled_indices = sampled_indices[elected]
            sampled_indices=sampled_indices.tolist()
            random.shuffle(sampled_indices)

            # Create candidate hstates for the current group
            current_candidate_hstates = cand_hstates[sampled_indices]  # Shape (10, 1536)
            current_label = labels[sampled_indices]

            if current_label.sum() == 0:
                print("All samples are incorrect")
                pdb.set_trace()
                continue
            # print(context_hstates.shape)
            # print(current_candidate_hstates.shape)
            # print(current_label.shape)
            padded_tensor = torch.zeros(self.cand_num, context_hstates.size(-1), dtype=torch.bfloat16)
            X = current_candidate_hstates.size(0)
            padded_tensor[:X] = current_candidate_hstates
            
            mask = torch.ones(self.cand_num+1) 
            mask[:X+1] = 0 
            
            padded_label = torch.zeros(self.cand_num)
            padded_label[:X] = current_label

            # Add to the dataset's context, candidates, and labels
            context_hstates_list.append(context_hstates)  # Same context for all groups
            cand_hstates_list.append(padded_tensor)
            mask_list.append(mask.bool())
            labels_list.append(padded_label.bool())

        return (
            context_hstates_list,
            cand_hstates_list,
            labels_list,
            mask_list
        )

    def pad_and_create_mask(self):
        padded_hstates = []
        key_padding_mask = []
        padded_labels = []
        feature_dim=self.candidate_hstates[0].size(-1)
        print("start1")
        for i, (hstate, label) in enumerate(zip(self.candidate_hstates, self.labels)):
            # 创建一个全零张量 (cand_num, feature_dim)
            print(i, len(self.candidate_hstates))
            padded_tensor = torch.zeros(self.cand_num, feature_dim, dtype=torch.bfloat16)
            X = hstate.size(0)
            padded_tensor[:X] = hstate

            # 创建 key_padding_mask，考虑context_hstates
            mask = torch.ones(self.cand_num+1) 
            mask[:X+1] = 0 

            padded_label=torch.zeros(self.cand_num)
            padded_label[:X]=label

            padded_hstates.append(padded_tensor)
            key_padding_mask.append(mask)
            padded_labels.append(padded_label)

        # 堆叠结果
        padded_hstates = torch.stack(padded_hstates)  # (N, cand_num, feature_dim)
        key_padding_mask = torch.stack(key_padding_mask)  # (N, cand_num)
        padded_labels = torch.stack(padded_labels)  # (N, cand_num)

        return padded_hstates, key_padding_mask.bool(), padded_labels.bool()

    def __len__(self):
        return self.labels.size(0)

    def __getitem__(self, idx):
        return (
            self.context_hstates[idx],
            self.candidate_hstates[idx],
            self.labels[idx],
            self.key_padding_mask[idx],
        )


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
    #print(context_hstates.shape)
    return context_hstates, cand_hstates, desc


# def get_folders_in_batches(root_dir, file_size=100):
#     all_folders = [
#         os.path.join(root_dir, folder)
#         for folder in os.listdir(root_dir)
#         if os.path.isdir(os.path.join(root_dir, folder))
#     ]
#     for i in range(0, len(all_folders), file_size):
#         if i + file_size > len(all_folders):
#             yield all_folders[i:]
#         else:
#             yield all_folders[i : i + file_size]


def get_folders_in_batches(root_dir, dataset_type, split=None):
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


def train_ranker_in_batches(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    train_info = f"{args.ranker_structure}-multipos-layers{args.num_layers}-lr{args.lr}-epoch{args.num_large_epochs}-{args.num_epochs}-numheads{args.num_attention_heads}-bz{args.batch_size}-dp{args.dropout_prob}-{args.opt}-momentum{args.momentum}-wd{args.weight_decay}-cand{args.cand_num}-correct-{args.correct_sample}-sample{args.sample_num}-filtered-{args.filtered}-criterion{args.criterion}-schedule{args.lr_schedule}-dataset_layer{args.dataset_layer}"

    if "trans" in args.ranker_structure:
        if args.ranker_structure == "trans":
            ranker = RankModel_Transformer(
                args.hidden_size, args.hidden_size, args.num_attention_heads, args.dropout_prob, args.num_layers, args.half
            ).to(device)
        elif "*" in args.ranker_structure:
            scale = float(args.ranker_structure.split("*")[-1])
            print(f"Set hidden size as {scale} times as the input size!")
            ranker = RankModel_Transformer(
                args.hidden_size, int(args.hidden_size * scale), args.num_attention_heads, args.dropout_prob, args.num_layers, args.half
            ).to(device)
    if "mlp" in args.ranker_structure:
        if args.ranker_structure == "mlp":
            ranker = RankModel_MLP(args.hidden_size, 1, args.num_layers, args.dropout_prob, None, args.half).to(device)
        elif "_o" in args.ranker_structure:
            # mlp_o128_cri_cos_t0.2
            information = args.ranker_structure.split("_o")[-1]
            output_size = int(information.split("_cri_")[0])
            criterion = information.split("_cri_")[-1]
            ranker = RankModel_MLP(args.hidden_size, output_size, args.num_layers, args.dropout_prob, criterion, args.half).to(device)
        

    # import pdb;pdb.set_trace()
    # args.test_dir="/data2/hhzhang/llmrs/sampling_hidden/Qwen2.5-Coder-1.5B-Instruct/gsm8k_test_set_300"
    # args.train_dir="/data2/hhzhang/llmrs/sampling_hidden/Qwen2.5-Coder-1.5B-Instruct/gsm8k_nl_300"
    test_folders = get_folders_in_batches(args.test_dir, dataset_type=args.dataset_type, split="test")

    test_dataset = RankDataset(test_folders, istrain=False, cand_num=args.cand_num, sample_num=1)
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False
    )

    project_name = args.save_dir.split("/")[-1].split("_can")[0]
    task_name = args.task_name
    id_name=f"cand{args.cand_num}_layers{args.num_layers}"
    wandb.init(
        project=f"ranker-{project_name}-multipos-samesample-{task_name}",
        entity="zero_lab",
        config={
            "candidate_num": args.cand_num,
            "ranker_structure": args.ranker_structure,
            "hidden_size": args.hidden_size,
            "num_attention_heads": args.num_attention_heads,
            "dropout_prob": args.dropout_prob,
            "num_layers": args.num_layers,
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "optimizer": args.opt,
            "epochs": args.num_epochs,
            "large_epochs": args.num_large_epochs,
            "gpu": args.gpu,
            "save_dir": args.save_dir,
            "half_precision": args.half,
            "filtered": args.filtered,
            "momentum": args.momentum,
            "weight_decay": args.weight_decay,
            "lr_schedule": args.lr_schedule,
            "criterion": args.criterion,
            "sample_num": args.sample_num,
            "correct_sample": args.correct_sample,
            "dataset_layer": args.dataset_layer,
        },
        id=f"{id_name}-{timestamp}",
        reinit=True
    )
    
    wandb.define_metric("mystep")
    mystep = ProgressStep()

    wandb.define_metric("test_accuracy", step_metric="mystep")
    wandb.define_metric("train_loss", step_metric="mystep")
    wandb.define_metric("epoch", step_metric="mystep")
    wandb.define_metric("lr", step_metric="mystep")
    wandb.define_metric("total_norm", step_metric="mystep")

    log_file = "log/ranker_train/" + train_info + "-" + timestamp + ".log"
    logging.basicConfig(filename=log_file, level=logging.INFO, format="")

    # criterion = nn.CrossEntropyLoss()
    if args.opt == "sgd":
        optimizer = optim.SGD(ranker.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    elif args.opt == "adam":
        optimizer = optim.Adam(ranker.parameters(), lr=args.lr)
    elif args.opt == "adamw":
        optimizer = optim.AdamW(
            ranker.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay, eps=1e-4
        )
        
    if args.lr_schedule == "constant":
        scheduler = optim.lr_scheduler.ConstantLR(optimizer=optimizer, factor=1.0, total_iters=args.num_epochs)
    elif args.lr_schedule == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs * args.num_large_epochs, eta_min=args.lr * 0.01)
    
    best_test_accuracy = 0
    for large_epoch in range(args.num_large_epochs):
        train_folders = get_folders_in_batches(args.train_dir, dataset_type=args.dataset_type, split="train")
        used_folders_num = len(train_folders) // args.num_epochs
        for epoch in range(args.num_epochs):
            used_folders = train_folders[:used_folders_num]
            train_folders=train_folders[used_folders_num:]
            train_dataset = RankDataset(used_folders, filtered=args.filtered, cand_num=args.cand_num, sample_num=args.sample_num, correct_sample=args.correct_sample)
            logging.info("Dataset Finished!")
            train_loader = DataLoader(
                train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=12, pin_memory=True
            )
            logging.info("Dataloader Finished!")
            train_loss, test_accuracy = train(
                ranker, train_loader, args.criterion, optimizer, device, epoch + large_epoch * args.num_epochs, test_loader, scheduler, mystep
            )
            logging.info(
                "***###------------------------------------------------------------###***"
            )
            logging.info(
                f"Large_Epoch {large_epoch}/{args.num_large_epochs} Epoch {epoch+1}/{args.num_epochs}, Train Loss: {train_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%"
            )
            logging.info(
                "***###------------------------------------------------------------###***"
            )

            ranker_dir = os.path.join(args.save_dir, f"{train_info}-{timestamp}")
            if not os.path.exists(ranker_dir):
                os.makedirs(ranker_dir)
            
            if (large_epoch * args.num_epochs + epoch + 1) % 10 == 0:
                ranker_save_path = os.path.join(
                    ranker_dir,
                    f"Epoch_{large_epoch * args.num_epochs + epoch+1}-TestA_{test_accuracy:.1f}-TrainL_{train_loss:.1f}.pth",
                )
                torch.save(ranker,ranker_save_path)
                logging.info(f"ranker saved to {ranker_save_path}")
            
            if test_accuracy > best_test_accuracy:
                best_test_accuracy = test_accuracy
                ranker_save_path = os.path.join(
                    ranker_dir,
                    f"best.pth",
                )
                torch.save(ranker,ranker_save_path)
                logging.info(f"ranker saved to {ranker_save_path}")

            del train_dataset, train_loader
            gc.collect()
            torch.cuda.empty_cache()


def train(ranker, train_loader, criterion, optimizer, device, epoch, test_loader, scheduler, mystep):
    ranker.train()
    total_loss = 0.0
    for step, (context_hstates, candidate_hstates, labels, key_padding_mask) in enumerate(train_loader):
        # import pdb;pdb.set_trace()
        context_hstates, candidate_hstates, labels, key_padding_mask = (
            context_hstates.to(device),
            candidate_hstates.to(device),
            labels.to(device),
            key_padding_mask.to(device),
        )
        optimizer.zero_grad()
        # logging.info(context_hstates.shape, candidate_hstates.shape, labels.shape)
        if isinstance(ranker, RankModel_Transformer):
            outputs = ranker(candidate_hstates, context_hstates, key_padding_mask)
        elif isinstance(ranker, RankModel_MLP):
            # import pdb;pdb.set_trace()

            outputs = ranker(torch.cat([context_hstates.unsqueeze(1), candidate_hstates], dim=1))
        # outputs[key_padding_mask[:, 1:]] = float("-inf")
        # logging.info(outputs)
        # logging.info(labels)
        if criterion == "kl_div":
            positive_value = 1.0/labels.sum(dim=1).float()
            targets = positive_value.unsqueeze(1) * labels.float()
            targets.to(dtype=torch.bfloat16)
            log_outputs = F.log_softmax(outputs, dim=1)
            loss = F.kl_div(log_outputs, targets + 1e-4, reduction="mean")
            # loss = (targets * (torch.log(targets+1e-4) - log_outputs)).sum(dim=1).mean()
            # if torch.isnan(loss):
            #     pdb.set_trace()

        elif criterion == "logistic":
            labels = labels.to(dtype=torch.bfloat16)
            loss = F.binary_cross_entropy_with_logits(outputs, labels)
        elif criterion == "dpo":
            outputs_matrix = outputs.unsqueeze(-1) - outputs.unsqueeze(-2)
            labels_matrix = labels.to(dtype=torch.bfloat16).unsqueeze(-1) - labels.to(dtype=torch.bfloat16).unsqueeze(-2)
            loss = F.binary_cross_entropy_with_logits(outputs_matrix, labels_matrix, reduction='none')
            loss = (loss * (labels_matrix > 0.5).to(dtype=torch.bfloat16)).sum() / ((labels_matrix > 0.5).to(dtype=torch.bfloat16)).sum()
        elif criterion == "sce":
            positive_value = 1.0/labels.sum(dim=1).float()
            targets = positive_value.unsqueeze(1) * labels.float()
            targets.to(dtype=torch.bfloat16)
            outputs = F.softmax(outputs, dim=1)
            loss = -torch.mean(torch.log(outputs + 1e-4) * targets + torch.log(targets + 1e-4) * outputs)
        else:
            raise NotImplementedError
        loss.backward()
        total_norm = torch.nn.utils.clip_grad_norm_(ranker.parameters(), max_norm=3.0, norm_type=2)
        optimizer.step()
        
        total_loss += loss.item()
        if step % 20 == 0:
            wandb.log({
                "mystep": mystep.num + step,
                "train_loss": loss.item(),
                "epoch": epoch,
                "lr": scheduler.get_last_lr()[0],
                "total_norm": total_norm
            })
            print(f"Epoch {epoch}, Step {step}, Loss: {loss.item()}")
            logging.info(f"Epoch {epoch}, Step {step}, Loss: {loss.item()}")
        if step % 100 == 0 or step == len(train_loader) - 1:
            test_accuracy = evaluate_accuracy(ranker, test_loader, device)
            wandb.log({
                "mystep": mystep.num + step,
                "test_accuracy": test_accuracy,
            })
            
    scheduler.step()
    mystep.num = mystep.num + step + 1

    return total_loss / len(train_loader), test_accuracy


def evaluate_accuracy(ranker, test_loader, device):
    ranker.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for context_hstates, candidate_hstates, labels, key_padding_mask in test_loader:
            context_hstates, candidate_hstates, labels, key_padding_mask = (
                context_hstates.to(device),
                candidate_hstates.to(device),
                labels.to(device),
                key_padding_mask.to(device)
            )
            key_padding_mask = None
            
            if isinstance(ranker, RankModel_Transformer):
                outputs = ranker(candidate_hstates, context_hstates, key_padding_mask)
            elif isinstance(ranker, RankModel_MLP):
                outputs = ranker(torch.cat([context_hstates.unsqueeze(1), candidate_hstates], dim=1))
            # outputs[key_padding_mask[:,1:]] = float("-inf")
            # logging.info(outputs)
            _, predicted = torch.max(outputs, dim=1)
            # logging.info(predicted, labels)
            equal_elements = torch.gather(labels, 1, predicted.unsqueeze(1))
            correct += equal_elements.sum().item()
            total += candidate_hstates.size(0)
    # pdb.set_trace()
    accuracy = 100 * correct / total
    ranker.train()
    return accuracy


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a ranker with cross-attention for ranking"
    )
    # model  
    parser.add_argument(
        "--hidden_size", type=int, default=3584, help="Hidden size of the ranker"
    )
    parser.add_argument(
        "--num_attention_heads", type=int, default=16, help="Number of attention heads"
    )
    parser.add_argument(
        "--dropout_prob", type=float, default=0.1, help="Dropout probability"
    )
    parser.add_argument(
        "--num_layers", type=int, default=1, help="Number of cross-attention layers"
    )
    parser.add_argument("--ranker_structure", type=str, default="trans", help="ranker structure")
    parser.add_argument("--half", action="store_true", default=False)

    
    # opt
    parser.add_argument("--opt", type=str, default="sgd")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--momentum", type=float, default=1.0)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lr_schedule", type=str, default="constant")
    
    # training
    parser.add_argument(
        "--batch_size", type=int, default=1024, help="Batch size for training"
    )
    parser.add_argument(
        "--num_large_epochs", type=int, default=1, help="Number of training epochs"
    )
    parser.add_argument(
        "--num_epochs", type=int, default=50, help="Number of training epochs"
    )
    parser.add_argument("--gpu", type=int, default=0, help="GPU device number to use")
    parser.add_argument("--criterion", type=str, default="kl_div")
    
    # dataset
    parser.add_argument("--filtered", action="store_true", default=False)
    parser.add_argument(
        "--train_dir",
        type=str,
        default="/cpfs/tianqi/llmrs/sampling_hidden/Llama-2-7b-chat-hf/gsm8k_nl_100",
        help="Root directory containing the data folders",
    )
    parser.add_argument(
        "--test_dir",
        type=str,
        default="/cpfs/tianqi/llmrs/sampling_hidden/Llama-2-7b-chat-hf/gsm8k_test_set_100",
        help="Root directory containing the data folders",
    )
    parser.add_argument("--model_path", type=str, default="/cpfs/user/chenhao/pretrained_models/Llama-2-7b-chat-hf")
    parser.add_argument(
        "--file_size", type=int, default=100, help="Number of folders to load at once"
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="/data1/hhzhang/llmrs/ranker/",
        help="Directory to save the trained ranker",
    )
    parser.add_argument("--cand_num", type=int, default=10)
    parser.add_argument("--sample_num", type=int, default=500)
    parser.add_argument("--correct_sample", type=str, default="random")
    parser.add_argument("--dataset_layer", type=int, default=32)
    parser.add_argument("--dataset_type", type=str, default="all")

    args = parser.parse_args()
    return args


def main():
    args = parse_args()

    model_name = args.model_path.split("/")[-1]
    args.save_dir = os.path.join(
        args.save_dir, f"{model_name}_cand{args.cand_num}_half{args.half}"
    )
    if args.dataset_type == "single":                    
        args.task_name = args.train_dir.split("/")[-1]

        if args.dataset_layer is not None:
            args.train_dir = args.train_dir + f"_{args.dataset_layer}"
            args.test_dir = args.test_dir + f"_{args.dataset_layer}"
    elif args.dataset_type[:3] == "all":
        args.dataset_type = f"{args.dataset_type}{args.dataset_layer}"
        args.task_name = "MATH" + "_" + args.dataset_type

    # 训练模型
    # train_ranker_in_batches(
    #     ranker_structure=args.ranker,
    #     train_dir=args.train_dir,
    #     test_dir=args.test_dir,
    #     file_size=args.file_size,
    #     num_epochs=args.epochs,
    #     hidden_size=args.hidden_size,
    #     num_attention_heads=args.num_attention_heads,
    #     dropout_prob=args.dropout_prob,
    #     num_layers=args.num_layers,
    #     lr=args.lr,
    #     batch_size=args.batch_size,
    #     gpu=args.gpu,
    #     save_dir=save_dir,
    #     opt=args.opt,
    #     half=args.half,
    #     filtered=args.filtered,
    #     cand_num=args.cand_num,
    #     momentum=argds.mom
    # )
    train_ranker_in_batches(args)



if __name__ == "__main__":
    main()
