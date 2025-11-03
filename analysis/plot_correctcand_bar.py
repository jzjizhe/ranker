import seaborn as sns
import matplotlib.pyplot as plt

# 设置seaborn主题
sns.set_theme(style="whitegrid")

prop = [0.8484, 0.9243, 0.9488, 0.9615, 0.9682, 0.9724, 0.9754, 0.9777, 0.9796, 0.9812, 1.0]

# 使用seaborn绘制柱状图
x_label = list(range(1, len(prop)))
x_label.append("all")
sns.barplot(x=x_label, y=prop)
plt.xlabel('Index')
plt.ylabel('Proportion')
plt.title('Proportion of Correct Candidates')
plt.ylim(0.6, 1.01)  
plt.savefig('figures/correct_cand_prop.png')
