基于 Transformer 框架的金融资产日内价格预测研究

本项目对应彭楚涵的西南交通大学本科毕业论文（2026 年）。项目使用 Transformer 联合预测期货的开盘价、最高价、最低价和收盘价（OHLC），以 Naive、SVR、随机森林、LSTM 和 GRU 为基准，并以甲醇日度 OHLC 预测为输入研究交易策略。

## 数据与目录

论文数据来自 Wind，样本区间为 **2022-08-30 至 2025-08-29**。预测实验覆盖甲醇（`MA.CZC`）、纯碱（`SA.CZC`）和原油（`SC.INE`），每个品种均包含 5 分钟、30 分钟、日、周、月五种粒度。

| 路径 | 内容 |
| --- | --- |
| `data/original data/` | 三个品种的原始分钟数据，格式为 XLSX |
| `data/MA.CZ_OHLC data/` | 甲醇 OHLC CSV |
| `data/SA.CZC_OHLC data/` | 纯碱 OHLC CSV |
| `data/SC.INE_OHLC data/` | 原油 OHLC CSV |
| `data/data_25%.py` | 从分钟数据构造多粒度 OHLC，另导出含分位数的结果 |
| `predict/` | Transformer 与五种基准模型 |
| `strategy/` | 日度预测导出与交易回测 |

预测 CSV 使用中文列名，第一列为日期或时间，随后为 `开盘,最高,最低,收盘`，应保持时间升序。甲醇的月度文件名是 `month_ohlc_result.csv`，另外两个品种使用 `monthly_ohlc_result.csv`。

如果公开仓库没有附带 Wind 数据，请通过自有授权取得对应品种、样本区间和粒度的数据，再按上表放置文件。要比较论文数值，还应保持相同的行情口径和聚合规则。发布原始数据及衍生 CSV 前，请确认相应的再分发权限。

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

## 从分钟数据重新聚合（可选）

将 `data/data_25%.py` 主流程中的 `file_path` 改为 `"data/original data/MA.CZC.xlsx"`，然后运行以下命令。切换品种时使用相应的 XLSX 文件。输入前五列依次为时间、开盘、最高、最低、收盘。

```powershell
& $python -X utf8 "data/data_25%.py"
```

脚本输出到 `multi_period_output/`，包括各粒度的 `*_ohlc_with_percentiles.csv` 和汇总 Excel。复跑预测时，优先使用现有的 `*_ohlc_result.csv`。若要改用新聚合结果，先核对交易时段、日期、OHLC 列顺序及样本数，再将预测入口指向对应文件。

## 复现甲醇交易回测

论文回测使用 **2024 年甲醇日度预测及对应的分钟行情**。当前项目目录缺少回测脚本直接读取的两个文件。若已留存论文实验输入，将它们放在仓库根目录：

| 文件 | 输入要求 |
| --- | --- |
| `2024daily_ohlc.csv` | 前九列依次为交易日期、四列预测 OHLC、四列真实 OHLC。两组价格都使用开、高、低、收顺序 |
| `2024_MA.CZC.xlsx` | 包含 `Data`（分钟时间戳）、`open`、`high`、`low`、`close` 五列。可从原始甲醇分钟数据筛出实际参与回测的日期并整理列名 |

回测脚本按行位置将预测与按日期分组的分钟数据配对。运行前确认预测日期升序且无重复，两份输入的交易日期逐日一致。运行后，根目录会生成 `backtest_results_Methanol.csv` 和 `backtest_summary_Methanol.csv`，启用参数搜索时还会生成 `alpha_beta_optimization_results.csv`。

```powershell
& $python -X utf8 strategy/strategy.py
```

如需用当前代码重跑一组回测，可先运行 `strategy/predict1.py` 生成 `transformer_prediction_results.csv`。使用现有日度 CSV 时，先将该脚本 `get_val_dates()` 中的 `['Data']` 改为 `['日期']`。默认按 80/20 切分得到的是当前样本末段预测。若要用这组结果回测，将 `strategy.py` 的预测文件名改为实际导出的文件名，并按导出日期筛选分钟行情。要逐表复现论文 2024 年回测，仍需提供原预测文件，或补齐能重建该文件的训练与预测配置。

## 结果比较

深度学习训练含随机初始化与打乱顺序，复跑时请记录依赖版本、设备、数据版本和模型参数。当前 Transformer 脚本的归一化使用全样本统计量，并用后段样本 MAE 选择模型；这些指标对应现有实现的评估口径。

## 参考文献

- Huang, W., Gao, T., Hao, Y., & Wang, X. (2023). Transformer-based forecasting for intraday trading in the Shanghai crude oil market: Analyzing open-high-low-close prices. *Energy Economics*, 127, 107106. [DOI: 10.1016/j.eneco.2023.107106](https://doi.org/10.1016/j.eneco.2023.107106).
