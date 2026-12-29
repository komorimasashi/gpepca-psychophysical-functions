import numpy as np
from pathlib import Path
import pandas as pd


def load_data():
    data = []
    for i in range(1, 21):
        df = pd.read_csv(
            Path(__file__).resolve().parents[2] / "data/rectangle" / f"data{i}.csv"
        )
        print(f"data{i}を読み込んでいます。")
        data.append(df.values)
    data = np.array(data)
    X = data[:, :, 2][:, :, None]
    # X = data[:, :, 0][:, :, None]
    y = (data[:, :, 1] - data[:, :, 1].mean(axis=1, keepdims=True)) / data[:, :, 1].std(
        axis=1, keepdims=True
    )
    return X, y
