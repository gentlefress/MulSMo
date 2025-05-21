from scipy.stats import ttest_ind_from_stats
import math
# 样本大小
n = 22

# 设定得票率百分比
rates = {
    "STM_Ours_S": 72.0,
    "STM_Ours_C": 70.5,
    "STM_Ours_R": 78.0,

    "STM_Puzzle_S": 28.0,
    "STM_Puzzle_C": 29.5,
    "STM_Puzzle_R": 22.0,

    
    # "STM_1D_S": 64.0,
    # "STM_1D_C": 73.5,
    # "STM_1D_R": 77.3,

    # "MST_Puzzle_S": 68.2,
    # "MST_Puzzle_C": 74.2,
    # "MST_Puzzle_R": 83.3,
    # "MST_1D_S": 69.7,
    # "MST_1D_C": 81.8,
    # "MST_1D_R": 80.3,
}

# 计算标准差函数
def calculate_sd(p, n):
    return math.sqrt(p * (1 - p) / n)

# 准备t-test的数据
t_test_data = {}

# 通过得票率计算标准差，并准备t-test的数据
for key, p in rates.items():
    p = p / 100  # 转换成小数形式的比率
    sd = calculate_sd(p, n)
    t_test_data[key] = {'mean': p, 'sd': sd, 'n': n}

# 进行t-test
# 我们将比较Text2Motion的两个比较对和StyleTransfer的两个比较对
t_test_results = {}

# Text2Motion: Ours vs MLD+Motion Puzzle
t_test_results['text2motion_ours_vs_mld_motion_puzzle'] = ttest_ind_from_stats(
    mean1=t_test_data['STM_Ours_C']['mean'],
    std1=t_test_data['STM_Ours_C']['sd'],
    nobs1=t_test_data['STM_Ours_C']['n'],
    mean2=t_test_data['STM_Puzzle_C']['mean'],
    std2=t_test_data['STM_Puzzle_C']['sd'],
    nobs2=t_test_data['STM_Puzzle_C']['n']
)

# # Text2Motion: Ours vs MLD+Aberman
# t_test_results['text2motion_ours_vs_mld_aberman'] = ttest_ind_from_stats(
#     mean1=t_test_data['text2motion_ours']['mean'],
#     std1=t_test_data['text2motion_ours']['sd'],
#     nobs1=t_test_data['text2motion_ours']['n'],
#     mean2=t_test_data['text2motion_aberman']['mean'],
#     std2=t_test_data['text2motion_aberman']['sd'],
#     nobs2=t_test_data['text2motion_aberman']['n']
# )

# # Style Transfer: Ours vs Motion Puzzle
# t_test_results['style_transfer_ours_vs_motion_puzzle'] = ttest_ind_from_stats(
#     mean1=t_test_data['style_transfer_ours']['mean'],
#     std1=t_test_data['style_transfer_ours']['sd'],
#     nobs1=t_test_data['style_transfer_ours']['n'],
#     mean2=t_test_data['style_transfer_motion_puzzle']['mean'],
#     std2=t_test_data['style_transfer_motion_puzzle']['sd'],
#     nobs2=t_test_data['style_transfer_motion_puzzle']['n']
# )

# # Style Transfer: Ours vs Aberman
# t_test_results['style_transfer_ours_vs_aberman'] = ttest_ind_from_stats(
#     mean1=t_test_data['style_transfer_ours']['mean'],
#     std1=t_test_data['style_transfer_ours']['sd'],
#     nobs1=t_test_data['style_transfer_ours']['n'],
#     mean2=t_test_data['style_transfer_ours_against_aberman']['mean'],
#     std2=t_test_data['style_transfer_ours_against_aberman']['sd'],
#     nobs2=t_test_data['style_transfer_ours_against_aberman']['n']
# )

print(t_test_results)
