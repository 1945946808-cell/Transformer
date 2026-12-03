import argparse
import copy
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR


# sin/cos position
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=10):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) *
                             -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]


# transformer - 编码器和解码器层数均为1，注意力头维度32
class Model(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.dropout = nn.Dropout(0.5)
        self.input_embedding = nn.Linear(input_size, 32)
        self.input_position = PositionalEncoding(32)
        self.output_embedding = nn.Linear(4, 32)
        self.output_position = PositionalEncoding(32)
        self.input_dropout = nn.Dropout(0.1)
        self.output_dropout = nn.Dropout(0.1)
        self.transformer = nn.Transformer(d_model=32, nhead=1,
                                          num_encoder_layers=1, num_decoder_layers=1,
                                          dim_feedforward=32, batch_first=True)
        self.predictor = nn.Linear(32, 4)

    def forward(self, x, tgt_label):
        src = self.input_embedding(x) + self.input_position(x)
        tgt = self.output_embedding(tgt_label) + self.output_position(tgt_label)
        r_out = self.transformer(src, tgt)
        r_out = r_out[:, -1, :]
        r_out = self.predictor(r_out)
        return r_out[:, 0], r_out[:, 1], r_out[:, 2], r_out[:, 3]


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="训练 Transformer 并导出 2024 年甲醇日度预测")
    parser.add_argument("--input", type=Path, default=root / "data/MA.CZ_OHLC data/daily_ohlc_result.csv")
    parser.add_argument("--output", type=Path, default=root / "2024daily_ohlc.csv")
    parser.add_argument("--epochs", type=int, default=500)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs 必须为正整数")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(1)

    prices = ["open", "high", "low", "close"]
    data = pd.read_csv(args.input).rename(columns={
        "Data": "日期", "开盘": "open", "最高": "high", "最低": "low", "收盘": "close",
    })
    data = data[["日期", *prices]].copy()
    data["日期"] = pd.to_datetime(data["日期"], errors="raise").dt.normalize()
    data = data.sort_values("日期").reset_index(drop=True)
    if data["日期"].isna().any() or data["日期"].duplicated().any():
        raise ValueError("日度数据必须包含有效且唯一的交易日期")
    data = data.loc[data["日期"] < "2025-01-01"].reset_index(drop=True)
    values = data[prices].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("日度 OHLC 包含缺失或非有限值")

    window = 5
    first_test = int((data["日期"] < "2024-01-01").sum())
    first_validation = int(first_test * 0.8)
    if not window < first_validation < first_test < len(data):
        raise ValueError("数据必须包含足够的 2024 年前交易日及 2024 年预测目标")

    # 按目标日期划分样本。每个输入窗口只包含目标日之前的 5 个交易日。
    mean = values[:first_validation].mean(axis=0)
    std = values[:first_validation].std(axis=0)
    if np.any(std == 0):
        raise ValueError("训练期至少一列 OHLC 的标准差为零")
    normalized = (values - mean) / std
    windows = torch.tensor(
        np.stack([normalized[i - window:i] for i in range(window, len(values))]),
        dtype=torch.float32, device=device,
    )
    targets = torch.tensor(normalized[window:first_validation], dtype=torch.float32, device=device)
    train_end = first_validation - window
    validation_end = first_test - window

    model = Model(len(prices)).to(device)
    loss_function = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-5)
    scheduler = StepLR(optimizer, step_size=100, gamma=0.1)
    best_mae = float("inf")
    best_state = None
    best_epoch = 0
    print(f"设备: {device}, 训练: {train_end}, 验证: {validation_end - train_end}, "
          f"2024 年预测: {len(values) - first_test}", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in torch.randperm(train_end, device=device).split(32):
            history = windows[batch]
            predictions = torch.stack(model(history, history), dim=-1)
            loss = loss_function(predictions, targets[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.inference_mode():
            history = windows[train_end:validation_end]
            predictions = torch.stack(model(history, history), dim=-1).cpu().numpy()
            predictions = predictions * std + mean
            mae = np.abs(predictions - values[first_validation:first_test]).mean()
        if mae < best_mae:
            best_mae = mae
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs:
            print(f"第 {epoch} 轮，验证 MAE: {mae:.6f}", flush=True)

    if best_state is None:
        raise RuntimeError("验证误差无有效结果，无法导出预测")
    model.load_state_dict(best_state)
    with torch.inference_mode():
        history = windows[validation_end:]
        predictions = torch.stack(model(history, history), dim=-1).cpu().numpy()
        predictions = predictions * std + mean
    if not np.isfinite(predictions).all():
        raise RuntimeError("模型预测包含非有限值")

    results = pd.DataFrame(predictions, columns=[f"预测_{price}" for price in prices])
    results.insert(0, "日期", data["日期"].iloc[first_test:].dt.strftime("%Y-%m-%d").to_numpy())
    results[[f"真实_{price}" for price in prices]] = values[first_test:]
    results.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"最佳轮次: {best_epoch}, 验证 MAE: {best_mae:.6f}")
    print(f"已导出 {len(results)} 条预测: {args.output}")


if __name__ == "__main__":
    main()
