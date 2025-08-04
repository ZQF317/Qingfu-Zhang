import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os
import seaborn as sns
import pyarrow as pa
import pyarrow.parquet as pq


class PowerDataset(torch.utils.data.Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        assert len(self.X) == len(self.y), "特征和标签数量不匹配"

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def prepare_data(file_path, window_size=30):
    print("加载和预处理数据...")
    data = pd.read_csv(file_path)
    data['datetime'] = pd.to_datetime(data['Date'] + ' ' + data['Time'])
    data = data.set_index('datetime').drop(columns=['Date', 'Time'])

    print("创建功率等级标签...")
    data['power_class'] = pd.qcut(data['Global_active_power'], 5,
                                  labels=False, duplicates='drop')

    features = ['Global_reactive_power', 'Voltage', 'Global_intensity',
                'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']
    target_col = 'power_class'

    print("创建时间窗口数据...")
    feature_array = data[features].values.astype(np.float32)
    target_array = data[target_col].values.astype(np.int64)

    valid_length = len(target_array) - window_size
    X = np.zeros((valid_length, window_size, len(features)), dtype=np.float32)
    y = np.zeros(valid_length, dtype=np.int64)

    for i in range(valid_length):
        X[i] = feature_array[i:i + window_size]
        y[i] = target_array[i + window_size]

    print("划分数据集 (训练集70%, 验证集10%, 测试集20%)...")

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, shuffle=False)

    test_val_split = len(X_temp) * 0.6666
    X_val, X_test = X_temp[:int(len(X_temp) - test_val_split)], X_temp[int(len(X_temp) - test_val_split):]
    y_val, y_test = y_temp[:int(len(y_temp) - test_val_split)], y_temp[int(len(y_temp) - test_val_split):]

    print("标准化特征数据...")
    scaler = StandardScaler()

    train_shape = X_train.shape
    X_train_flat = X_train.reshape(-1, X_train.shape[-1])
    X_train = scaler.fit_transform(X_train_flat).reshape(train_shape)

    val_shape = X_val.shape
    X_val = scaler.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(val_shape)

    test_shape = X_test.shape
    X_test = scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(test_shape)

    print("检查数据质量...")
    assert not np.isnan(X_train).any(), "训练集包含NaN值"
    assert not np.isnan(X_val).any(), "验证集包含NaN值"
    assert not np.isnan(X_test).any(), "测试集包含NaN值"

    print("保存数据集为Parquet文件...")
    os.makedirs("processed_data", exist_ok=True)

    train_df = pd.DataFrame({
        "features_flat": [x.ravel() for x in X_train],
        "original_shape": [x.shape for x in X_train],
        "target": y_train
    })
    pq.write_table(pa.Table.from_pandas(train_df), "processed_data/train_dataset.parquet")

    val_df = pd.DataFrame({
        "features_flat": [x.ravel() for x in X_val],
        "original_shape": [x.shape for x in X_val],
        "target": y_val
    })
    pq.write_table(pa.Table.from_pandas(val_df), "processed_data/val_dataset.parquet")

    test_df = pd.DataFrame({
        "features_flat": [x.ravel() for x in X_test],
        "original_shape": [x.shape for x in X_test],
        "target": y_test
    })
    pq.write_table(pa.Table.from_pandas(test_df), "processed_data/test_dataset.parquet")

    print("\n" + "=" * 50)
    print("电力预测数据预处理报告")
    print("=" * 50)
    print(f"特征数量: {len(features)}")
    print(f"最终特征集: {', '.join(features)}")
    print(f"时间窗口大小: {window_size} 分钟")
    print(f"总样本数量: {len(X)}")
    print(f"训练集样本: {len(X_train)} ({len(X_train) / len(X) * 100:.1f}%)")
    print(f"验证集样本: {len(X_val)} ({len(X_val) / len(X) * 100:.1f}%)")
    print(f"测试集样本: {len(X_test)} ({len(X_test) / len(X) * 100:.1f}%)")
    print(f"样本数据维度(X):" + str(X_test.shape))
    print(f"样本数据维度(Y):" + str(y_test.shape))

    print("\n特征相关性分析 (|ρ|):")
    corr_data = data[features + [target_col]].copy()
    correlations = corr_data.corr()[target_col].abs().drop(target_col)

    correlations_sorted = correlations.sort_values(ascending=False)
    for feat, corr_val in correlations_sorted.items():
        print(f"{feat}: {corr_val:.4f}")

    plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

    plt.figure(figsize=(12, 10))
    corr_matrix = corr_data.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("特征相关性矩阵", fontsize=14)
    plt.tight_layout()
    plt.savefig("processed_data/feature_correlation.png")
    plt.close()

    plt.figure(figsize=(12, 10))

    plt.subplot(2, 1, 1)
    data[target_col].value_counts().sort_index().plot(kind='bar', color='skyblue')
    plt.title("功率等级分布", fontsize=14)
    plt.xlabel("功率等级", fontsize=12)
    plt.ylabel("样本数量", fontsize=12)
    plt.grid(axis='y', alpha=0.75)

    counts = data[target_col].value_counts().sort_index().values
    for i, v in enumerate(counts):
        plt.text(i, v + 5000, f"{v:,}", ha='center', fontsize=10)

    plt.subplot(2, 1, 2)
    dataset_counts = pd.Series({
        '训练集': len(X_train),
        '验证集': len(X_val),
        '测试集': len(X_test)
    })
    bars = dataset_counts.plot(kind='bar', color=['#1f77b4', '#2ca02c', '#d62728'])
    plt.title("数据集分布", fontsize=14)
    plt.ylabel("样本数量", fontsize=12)
    plt.grid(axis='y', alpha=0.75)

    total_samples = len(X)
    for i, v in enumerate(dataset_counts.values):
        plt.text(i, v + 1000, f"{v:,}\n({v / total_samples * 100:.1f}%)",
                 ha='center', fontsize=10)

    plt.tight_layout()
    plt.savefig("processed_data/dataset_distribution.png")
    plt.close()

    plt.figure(figsize=(14, 8))
    plt.plot(data.index, data['Global_active_power'], label='Global_active_power', alpha=0.7)
    plt.xlabel("Time", fontsize=12)
    plt.ylabel("Global_active_power(kW)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("processed_data/power_time_series.png")
    plt.close()

    plt.figure(figsize=(12, 6))
    data.boxplot(column='Global_active_power', by='power_class', grid=False)
    plt.title("不同功率等级的有功功率分布", fontsize=14)
    plt.xlabel("功率等级", fontsize=12)
    plt.ylabel("有功功率(kW)", fontsize=12)
    plt.suptitle("")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("processed_data/power_class_boxplot.png")
    plt.close()

    print("\n数据处理完成!")
    print(f"结果已保存到 processed_data/ 目录")

    return (
        PowerDataset(X_train, y_train),
        PowerDataset(X_val, y_val),
        PowerDataset(X_test, y_test)
    )


if __name__ == "__main__":
    dataset_path = "household_power_consumption.csv"
    train_dataset, val_dataset, test_dataset = prepare_data(dataset_path)