import seaborn as sns
import matplotlib.pyplot as plt
import json
from collections import defaultdict

data_path = "/data2/hhzhang/llmrs/sampling_pred/Qwen2.5-1.5B/gsm8k_nl.json"
# data_path = "sampling_results/gsm8k_nl.json"

figure_path = f"figures/sampling_frequency/{data_path.split('/')[-2]}_"
figure_path+= data_path.split('/')[-1].split('.')[0]+".png"


# 读取字典json列表
def read_json_list(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data

k = 300

data = read_json_list(data_path)
first_right=[]
major_right=[0]*(k+1)
for item in data:
    flag=True
    res_dict=defaultdict(int)
    candidate_list = item["predictions"]
    for pos, candidate in enumerate(candidate_list):
        if candidate["solving_res"]!= None:
            res_dict[candidate["solving_res"]]+=1

        if flag and candidate["correctness"]:
            first_right.append(pos+1)
            flag=False
        if res_dict:
            if max(res_dict, key=lambda x: res_dict[x]) == float(item["answer_value"]):
                major_right[pos+1] += 1
    if flag:
        first_right.append(-1)

print(major_right)

count_dict = {i: 0 for i in range(1, k+1)}
count_dict[-1] = 0  # 用于统计没有正确答案的情况

for pos in first_right:
    count_dict[pos] += 1


assert sum(count_dict.values()) == len(first_right), "item number not match"

# print("all wrong:", count_dict[-1])

sum_dict = {i: sum(count for j, count in count_dict.items() if j <= i and j != -1) for i in range(1, k+1)}
sum_dict[-1] = count_dict[-1]

# print(sum_dict.values())

cvr_dict=defaultdict(int)
cvr_dict[0] = 0
for k, v in sum_dict.items():
    if k != -1:
        cvr_dict[k] = v/len(first_right)

major_cvr=[v/len(first_right) for v in major_right]

x = list(cvr_dict.keys())
y = list(cvr_dict.values())


# 画折线图
plt.figure(figsize=(10, 6))
sns.lineplot(x=x, y=y, label='Oracle Ranking')
sns.lineplot(x=x, y=major_cvr, label="Majority Voting")
plt.xlabel('Sampling number')
plt.ylabel('Accuracy')
plt.title("Accuracy with sampling number")
plt.grid(True)
plt.legend()
plt.savefig(figure_path)
