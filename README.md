# Cookie Cats A/B 测试分析

本仓库包含对移动端游戏 Cookie Cats 进行的完整 A/B 测试分析。测试中将游戏关卡门（进度障碍）从 30 级移动到了 40 级。

## 仓库文件说明

- `cookie_cats.csv` - 主数据集，包含 A/B 测试中的用户行为数据
- `AB_Test_Report.md` - A/B 测试最终报告，包含关键发现和业务建议
- `AB_Test_Analysis.ipynb` - 包含完整分析代码的 Jupyter Notebook
- `ab_test_results.png` - A/B 测试关键结果的可视化图表
- `EDA_Results.md` - 探索性数据分析结果
- `Hypothesis_Testing_Framework.md` - 详细的假设检验框架
- `Statistical_Test_Results.md` - 统计检验结果
- `Effect_Size_Analysis.md` - 效应量计算和解释

## 数据集描述

数据集包含 90,189 条记录，包含以下列：
- `userid`: 唯一用户标识符
- `version`: 测试组 (gate_30 或 gate_40)
- `sum_gamerounds`: 用户进行的游戏回合总数
- `retention_1`: 布尔值，表示用户是否在 1 天后返回
- `retention_7`: 布尔值，表示用户是否在 7 天后返回

## 关键发现

1. **7日留存率**: 存在统计显著性差异 (p = 0.0016)，gate_30 表现更好
2. **1日留存率**: 组间无显著差异 (p = 0.0755)
3. **游戏回合数**: 组间无显著差异 (p = 0.0502)

## 运行分析的方法

1. 确保安装了 Python 及以下包：
   - pandas
   - numpy
   - matplotlib
   - seaborn
   - scipy
   - statsmodels

2. 运行 Jupyter Notebook `AB_Test_Analysis.ipynb` 以重现分析过程

3. 查看 `ab_test_results.png` 中的可视化结果

## 业务建议

根据分析结果，建议将关卡门保留在 30 级，因为它在 7 日留存率上表现出统计显著性的提升，这是用户参与度和游戏长期成功的关键指标。