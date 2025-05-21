import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

# # 数据
# weights = ['0.5', '1.0','1.5', '2.0', '2.5', '3.0','3.5','4.0','4.5'] #['0.05', '0.1', '0.2', '0.3','0.4']
# data = {
    
#     #MM Dist
#     # 'Ours': [3.61635,4.08499, 4.79269,5.43979,5.89827],#FID
#     # 'Motion Puzzle': [0.185 , 0.185 , 0.185 , 0.185 ,0.185 ],
#     # 'Aberman et al': [0.347, 0.347, 0.347, 0.347,0.347],
#     # 'w/o separating':[3.7782,3.7782,3.7782,3.7782,3.7782]

#     #
#     # 'Ours': [4.2078537, 4.31012, 4.47678, 4.61922,4.74016],
#     # 'Motion Puzzle': [6.467, 6.467, 6.467, 6.467,6.467],
#     # 'Aberman et al': [5.983, 5.983, 5.983, 5.983,5.983],

#     #FID
#     'FID': [0.686, 1.047, 1.495, 2.326,3.168, 3.894,4.290,4.843,5.113],
#     # 'Motion Puzzle': [6.127, 6.127, 6.127, 6.127,6.127],
#     # 'Aberman et al': [3.309, 3.309, 3.309, 3.309,3.309],
 
#     # SRA
#     'SRA': [45.038, 56.488, 74.992, 82.634,87.404,88.550,91.603,92.748,91.221],
#     # 'Motion Puzzle': [63.769, 63.769, 63.769, 63.769,63.769],
#     # 'Aberman et al': [54.367, 54.367, 54.367, 54.367,54.367],
# }

# # 创建画布
# plt.figure()

# # 对每一列数据绘制曲线
# # for product, sales in data.items():
# #     plt.plot(weights, sales, marker='o', label=product)

# plt.plot(weights, data['SRA'], marker='s', label='SRA', color='#800080',linestyle='--')
# plt.plot(weights, data['FID'], marker='o', label='FID', color='#FF8C00',linestyle='--')
# # plt.plot(weights, data['Aberman et al'], marker='o', label='Aberman et al', color='#1f77b4',linestyle='--')

# # 添加标题和标签
# plt.title('')
# plt.xlabel('')
# plt.ylabel('')

# # 添加图例
# # plt.yticks([i for i in range(0, 7)], [i * 0.5 for i in range(0, 7)])

# plt.legend(loc=(0.5, 4.5))

# # 保存图像
# plt.savefig('./figure/SRA_FID.png')

# 显示图形
# plt.show()



#########################

# x = ['10', '11', '12', '13','14', '15', '16']
# # x = ['0.5', '1.0','1.5', '2.0', '2.5', '3.0','3.5','4.0','4.5']
# # y = [6.2177,20.245,31.9492,40.08175,43.41652]
# # z = [71.875, 68.75, 62.89, 53.32,47.07, 45.12,42.58,36.13,37.30]
# # z = [56.835, 57.296, 58.008, 57.617 ,59.179, 61.32, 62.03]
# # z = [3.595, 3.821, 4.203, 4.702,5.077, 5.334,5.577,5.897,6.013]
# z = [4.784, 4.651, 4.493, 4.414,4.309, 4.292, 4.198]
# # z = [0.686, 1.047, 1.495, 2.326,3.168, 3.894,4.290,4.843,5.113]
# # z = [2.482, 1.974, 1.848, 1.782, 1.644, 1.527, 1.437]
# y = [82.251, 80.725, 79.270, 78.763,77.865,77.042, 75.985]
# # y = [45.038, 56.488, 74.992, 82.634,87.404,88.550,91.603,92.748,91.221]
# # z = [0.36139,1.04994, 2.508266,3.990353, 5.08444] # FID
# # z = [3.61635,4.08499, 4.79269,5.43979,5.89827] # MM D
# # z = [0.698060,0.630, 0.52909,0.44827,0.381034] # R


# []
# fig = plt.figure()
# ax = fig.add_subplot(111)
# ax.plot(x,y, '-', label = 'SRA',color='#C71585',linestyle='--',marker='s',linewidth=2.5)

# ax2 = ax.twinx()
# # ax2.plot(x,z, '-r', label = 'R-Precision',color='#FF8C00',linestyle='--',marker='o',linewidth=2.5)
# ax2.plot(x,z, '-r', label = 'MM Dist',color='#FF8C00',linestyle='--',marker='o',linewidth=2.5)
# ax2.invert_yaxis()

# fig.legend(loc=(0.95, 0.15), bbox_to_anchor=(0.65,0.5), bbox_transform=ax.transAxes, fontsize=13)
# ax.axvline(x=5.0, color='green', linestyle='--', linewidth=1.5)
# # fig.legend(loc=(0.65, 0.45))
# ax.set_xlabel("")
# ax.set_ylabel(r"SRA (%)", fontsize=14)
# # ax2.set_ylabel(r"R Precision (%)")
# ax2.set_ylabel(r"MM Dist", fontsize=14)

# plt.savefig('./figure/SRA_MM_wc.pdf')

# labels = ['Realism', 'Style Reflection', 'Content Preservation']
# our_scores = [69.1, 58.7, 75.1]
# mld_motion_scores = [30.9, 41.3, 24.9]

# x = np.arange(len(labels))  # 标签位置
# width = 0.35  # 条形图的宽度

# # 创建条形图
# fig, ax = plt.subplots()
# bars1 = ax.bar(x - width/2, our_scores, width, label='Ours', color='#FFAB40')#F1C40F（黄色）
# # bars1 = ax.bar(x - width/2, our_scores, width, label='Ours', color='#ffc773')#F1C40F（黄色）
# bars2 = ax.bar(x + width/2, mld_motion_scores, width, label='SMooDi', color='#A4D65E')
# # bars2 = ax.bar(x + width/2, mld_motion_scores, width, label='SMooDi', color='#a4e2c6')#A4D65E

# # 添加一些文本
# ax.set_ylabel('Scores', fontsize=16)
# ax.set_title('Stylized Text2Motion', fontsize=16)
# ax.set_xticks(x)
# ax.set_xticklabels(labels, fontsize=12)
# # ax.axhline(50, color='red', linestyle='--', label='50% Threshold')
# ax.legend()
# # 自定义纵坐标格式
# def percentage(x, pos):
#     return f'{int(x)}%'

# formatter = FuncFormatter(percentage)
# ax.yaxis.set_major_formatter(formatter)
# ax.legend(loc='upper left', bbox_transform=fig.transFigure, borderaxespad=0., fontsize=12, frameon=True)

# # 显示每个条形的数值
# def autolabel(bars):
#     """在条形图上显示数据标签"""
#     for bar in bars:
#         height = bar.get_height()
#         ax.annotate(f'{height:.2f}%',
#                     xy=(bar.get_x() + bar.get_width() / 2, height),
#                     xytext=(0, 3),  # 3个点的偏移
#                     textcoords="offset points",
#                     ha='center', va='bottom', fontsize=11)

# autolabel(bars1)
# autolabel(bars2)

# # 显示图形
# plt.ylim(0, 90)
# plt.savefig('./figure/User_study.pdf')
# plt.show()


# import matplotlib.pyplot as plt

# # 数据
# # methods = ['TM2T', 'T2M', 'MotionDiffuse', 'MLD', 'T2M-GPT', 'LaMP-T2M (Ours)', 'MoMask', 'MDM']
# methods = ['MLD','T2M-GPT', 'LaMP-T2M (Ours)', 'MoMask']
# fids = [0.47, 0.12, 0.03, 0.04]
# # fids = [1.50, 1.09, 0.63, 0.47, 0.03, 0.04, 0.54]
# aits = [0.22, 0.38, 0.08, 0.12]
# # aits = [0.76, 0.03, 10.89, 0.22, 0.08, 0.12, 18.20]
# colors = ['blue', 'orange', 'red', 'purple', 'brown', 'magenta', 'green']

# # 创建图形
# plt.figure(figsize=(10, 6))
# plt.xlabel('Average Inference Time (AIT) - sec')
# plt.ylabel('FID')

# # 绘制散点
# for method, fid, ait, color in zip(methods, fids, aits, colors):
#     plt.scatter(ait, fid, color=color, label=method)
#     text = f'{method}\nFID: {fid} AIT: {ait}'
#     horizontal_alignment = 'left' if ait < 10 else 'right'
#     # if method == 'LaMP-T2M (Ours))':
#     #         plt.annotate(text, (ait, fid),
#     #              textcoords="offset points",
#     #              xytext=(),
#     #              ha=horizontal_alignment,
#     #              bbox=dict(boxstyle="round,pad=0.3", edgecolor=color, facecolor='none'))
#     plt.annotate(text, (ait, fid),
#                  textcoords="offset points",
#                  xytext=(0.1 if ait < 0.1 else -0.1, 0.1),
#                  ha=horizontal_alignment,
#                  bbox=dict(boxstyle="round,pad=0.3", edgecolor=color, facecolor='none'))

# # 添加网格
# plt.grid(True)
# plt.xlim(0, 0.5)
# plt.ylim(0, 0.25)

import matplotlib.pyplot as plt
from adjustText import adjust_text

# 数据
methods = ["MoMask", "T2M-GPT", "MLD", "T2M", "TM2T", "MotionDiffuse", "MDM", "LaMP (Ours)"]
fid = [0.04, 0.12, 0.47, 1.09, 1.50, 0.63, 0.54, 0.03]
ait = [0.12, 0.38, 0.22, 0.03, 0.76, 10.89, 18.20, 0.08]
colors = ['brown', 'purple', 'gray', 'orange', 'blue', 'red', 'green', 'pink']

# 创建图形
fig, ax = plt.subplots()

# 绘制散点
sc = ax.scatter(ait, fid, c=colors, label=methods)

# 添加文本注释
texts = []
# for i, method in enumerate(methods):
#     text = ax.text(ait[i], fid[i], f"{method}\nFID: {fid[i]:.2f} AIT: {ait[i]:.2f}",
#                    fontsize=8, ha='left', va='center',
#                    bbox=dict(facecolor='white', edgecolor=colors[i], boxstyle='round,pad=0.3', alpha=0.5))
#     texts.append(text)
sc = ax.scatter(ait, fid, c=colors, label=methods, zorder=3)
for i, method in enumerate(methods):
    text = ax.text(ait[i], fid[i], f"{method}\nFID: {fid[i]:.2f} AIT: {ait[i]:.2f}",
                   fontsize=8, ha='center', va='center',
                   bbox=dict(facecolor='white', edgecolor=colors[i], boxstyle='round,pad=0.3'), zorder=2)
    texts.append(text)

# 调整文本位置
# adjust_text(texts, arrowprops=dict(arrowstyle='->', color='gray', lw=0.5))
adjust_text(texts, x=ait, y=fid, expand_points=(1.3, 1.5),
            arrowprops=dict(arrowstyle='->', color='gray', lw=0.5))
# 设置轴标签
ax.set_xlabel('Average Inference Time (AIT) - sec')
ax.set_ylabel('FID')
ax.grid(True)

# 显示图形
plt.show()
# 显示图形
plt.savefig('./figure/inference_time.pdf')
