## 基于 Transformer 框架的金融资产日内价格预测研究

项目使用 Transformer 联合预测期货的开盘价、最高价、最低价和收盘价（OHLC），以 Naive、SVR、随机森林、LSTM 和 GRU 为基准，并以甲醇日度 OHLC 预测为输入研究交易策略。

## 数据与目录

论文数据来自 Wind，样本区间为 **2022-08-30 至 2025-08-29**。预测实验覆盖甲醇（`MA.CZC`）、纯碱（`SA.CZC`）和原油（`SC.INE`），每个品种均包含 5 分钟、30 分钟、日、周、月五种粒度。

| 路径 | 内容 |
| --- | --- |
| `data/original data/` | 三个品种的原始分钟数据，格式为 XLSX |
| `data/2024_MA.CZC.xlsx` | 2024年甲醇高频OHLC数据，格式为 XLSX |
| `data/MA.CZ_OHLC data/` | 甲醇 OHLC CSV |
| `data/SA.CZC_OHLC data/` | 纯碱 OHLC CSV |
| `data/SC.INE_OHLC data/` | 原油 OHLC CSV |
| `data/data_25%.py` | 从分钟数据构造多粒度 OHLC，另导出含分位数的结果 |
| `predict/` | Transformer 与五种基准模型 |
| `strategy/` | 日度预测导出与交易回测 |

预测 CSV 使用中文列名，第一列为日期或时间，随后为 `开盘,最高,最低,收盘`，应保持时间升序。甲醇的月度文件名是 `month_ohlc_result.csv`，另外两个品种使用 `monthly_ohlc_result.csv`。


## 运行环境

以下为建议的复现环境。命令以 **Windows 64 位、PowerShell、CPython 3.12** 为例，所有命令均从仓库根目录执行。CPU 可以运行全部脚本。深度学习脚本会在 PyTorch 检测到 CUDA 时自动使用 `cuda:0`。以下命令安装 CPU 版 PyTorch。

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install numpy==2.2.6 pandas==2.2.3 matplotlib==3.10.1 scikit-learn==1.6.1 joblib==1.4.2 openpyxl==3.1.5
& $python -c "import torch, numpy, pandas, matplotlib, sklearn, joblib, openpyxl; print(torch.__version__, torch.cuda.is_available())"
```

上述版本为建议配置，原项目目录未提供论文训练环境的依赖锁定文件。无图形界面的环境可先运行 `$env:MPLBACKEND = "Agg"`，绘图脚本仍会保存 PNG。

## 复现价格预测

### 1. 准备甲醇输入

当前预测脚本默认从根目录下的 `MA.CZ_data/` 读取甲醇 CSV。使用仓库已有的聚合数据即可开始预测，无需先运行预处理脚本。

```powershell
New-Item -ItemType Directory -Force -Path MA.CZ_data | Out-Null
Copy-Item -LiteralPath (Get-ChildItem -LiteralPath "data/MA.CZ_OHLC data" -Filter "*.csv").FullName -Destination MA.CZ_data
```

### 2. 运行模型

```powershell
# Naive 基线，可用于快速检查 CSV 和路径
& $python -X utf8 predict/naive.py

# Transformer，默认使用甲醇日度数据
& $python -X utf8 predict/Transformer.py

# 其他基准
& $python -X utf8 predict/SVR.py
& $python -X utf8 predict/random_forest.py
& $python -X utf8 predict/GRU.py
& $python -X utf8 predict/LSTM.py
```

| 模型 | 当前默认输入 | 主要输出 |
| --- | --- | --- |
| Transformer | 日度 | `transformer_pred_test_Daily.csv`、`transformer_prediction_results.png` |
| Naive | 五种粒度 | `naive_results_summary.csv`、`naive_results_numeric.csv` |
| SVR | 五种粒度 | `svr_results_summary.csv`、`svr_results_numeric.csv` |
| 随机森林 | 五种粒度 | `random_forest_results_summary.csv`、`random_forest_results_numeric.csv` |
| GRU | 日度 | `gru_pred_test_Daily.csv`、`gru_prediction_results.png` |
| LSTM | 5 分钟 | `lstm_pred_test_5Minutes.csv`、`lstm_prediction_results.png` |

Transformer 的默认设置为按时间顺序取约 80% 训练、约 20% 评估，窗口长度 5，初始学习率 0.001，训练 500 轮。运行后可查看终端中的 MAPE、MAE、RMSE、AR 和 UDRATE。快速检查时，甲醇日度 Naive 的 MAE 约为 **16.3898**。

### 3. 切换品种或时间粒度

在 `Transformer.py`、`GRU.py` 或 `LSTM.py` 的主程序中修改 `csv_file_name`。例如，把值改为 `"data/SC.INE_OHLC data/30minutes_ohlc_result.csv"` 可运行原油 30 分钟预测。Naive、SVR 和随机森林需要修改主程序中五种粒度对应的 CSV 路径。跨模型比较前，请检查各脚本的样本区间和粒度是否一致。

部分输出文件名写死为 `Daily` 或 `5Minutes`，修改输入后文件名仍沿用原值。每次运行结束后，按品种、粒度和模型归档结果，避免后续运行覆盖文件。


复现甲醇交易回测

回测使用 **2024 年甲醇日度 OHLC 预测和同一批交易日的分钟行情**。所有命令从仓库根目录执行。

| 文件 | 准备方式 |
| --- | --- |
| `2024daily_ohlc.csv` | 用 2024 年以前的甲醇日度数据训练 Transformer，再逐日预测 2024 年的 OHLC，按下文格式导出到仓库根目录 |
| `data/2024_MA.CZC.xlsx` | 已准备好的分钟行情，包含 `Data`（分钟时间戳）、`open`、`high`、`low`、`close`。回测脚本从根目录读取，将文件复制到根目录后运行 |

### 生成 2024 年日度预测

调整 `strategy/predict1.py`，以 `data/MA.CZ_OHLC data/daily_ohlc_result.csv` 为输入，使用其中的 `日期` 列标记预测目标日。脚本当前采用 80/20 切分，运行前需将训练、验证及预测改为以下日期划分。

1. **训练与选模。** 按交易日期升序排序。用 2024 年 1 月 1 日之前的数据训练，并在这段数据内留出验证集选模。归一化参数仅从训练集计算，验证和预测沿用这些参数。
2. **逐日预测。** 使用选定的模型，对 2024 年每个交易日做一步预测。每次只输入目标日之前已收盘的交易日行情。首个交易日的输入窗口接续 2023 年末的历史数据，之后的窗口可以纳入已经收盘的 2024 年行情。
3. **导出。** 将预测结果按目标交易日与真实 OHLC 合并，每天一行，按日期升序保存为 `2024daily_ohlc.csv`。真实 OHLC 用于回测。CSV 列顺序如下。

```csv
日期,预测_open,预测_high,预测_low,预测_close,真实_open,真实_high,真实_low,真实_close
```

### 运行回测

回测脚本按行位置将日度预测与分钟行情分组配对。运行前确认预测日期无重复，并核对两份文件覆盖的交易日逐日一致。

```powershell
Copy-Item -LiteralPath "data/2024_MA.CZC.xlsx" -Destination "2024_MA.CZC.xlsx"
& $python -X utf8 strategy/strategy.py
```

脚本在根目录生成 `backtest_results_Methanol.csv` 和 `backtest_summary_Methanol.csv`。启用参数搜索时，还会生成 `alpha_beta_optimization_results.csv`。

## 结果比较

深度学习训练含随机初始化与打乱顺序，复跑时请记录依赖版本、设备、数据版本和模型参数。当前 Transformer 脚本的归一化使用全样本统计量，并用后段样本 MAE 选择模型；这些指标对应现有实现的评估口径。

## 参考文献

- Huang, W., Gao, T., Hao, Y., & Wang, X. (2023). Transformer-based forecasting for intraday trading in the Shanghai crude oil market: Analyzing open-high-low-close prices. *Energy Economics*, 127, 107106. [DOI: 10.1016/j.eneco.2023.107106](https://doi.org/10.1016/j.eneco.2023.107106).
