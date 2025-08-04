import psutil
import time
import torch
import platform
import os
import sys
import numpy as np
import csv
from datetime import datetime

from kan import KANLayer
from memory_profiler import memory_usage
import torch.nn as nn

# 在代码顶部的导入部分添加以下内容
try:
    from tabulate import tabulate
    TABULATE_AVAILABLE = True
except ImportError:
    TABULATE_AVAILABLE = False

class RNNClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        """
        RNN分类器

        参数:
            input_size (int): 输入特征维度
            hidden_size (int): RNN隐藏层大小
            num_layers (int): RNN层数
            num_classes (int): 输出类别数量
        """
        super(RNNClassifier, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # RNN层
        self.rnn = nn.RNN(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True  # 输入格式为(batch, seq, feature)
        )

        # 全连接输出层
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # 输入形状: [batch_size, seq_len, input_size]
        batch_size = x.size(0)

        # 初始化隐藏状态
        h0 = self.init_hidden(batch_size, x.device)

        # RNN前向传播
        out, _ = self.rnn(x, h0)

        # 提取最后一个时间步的输出
        out = out[:, -1, :]  # 使用最后一个时间步的输出

        # 全连接层
        out = self.fc(out)
        return out

    def init_hidden(self, batch_size, device):
        # 初始化隐藏状态
        h0 = torch.zeros(
            self.num_layers,
            batch_size,
            self.hidden_size
        ).to(device)
        return h0


class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, embedding_size,
                 bidirectional=False, dropout=0.3):
        """
        LSTM特征提取器

        参数:
            input_size (int): 输入特征维度
            hidden_size (int): LSTM隐藏层大小
            num_layers (int): LSTM层数
            embedding_size (int): 输出嵌入维度
            bidirectional (bool): 是否双向LSTM
            dropout (float): Dropout比例
        """
        super(LSTMClassifier, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # LSTM层
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,  # 输入格式为(batch, seq, feature)
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0
        )

        # 特征提取层
        self.feature_extractor = nn.Sequential(
            nn.Linear(hidden_size * self.num_directions, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, embedding_size)
        )

    def forward(self, x):
        # 输入形状: [batch_size, seq_len, input_size]
        batch_size = x.size(0)

        # 初始化隐藏状态和细胞状态
        h0, c0 = self.init_hidden(batch_size, x.device)

        # LSTM前向传播
        out, _ = self.lstm(x, (h0, c0))

        # 提取最后一个时间步的输出
        out = out[:, -1, :]  # [batch_size, hidden_size * num_directions]

        # 提取特征向量
        embeddings = self.feature_extractor(out)
        return embeddings

    def init_hidden(self, batch_size, device):
        # 初始化隐藏状态和细胞状态
        h0 = torch.zeros(
            self.num_layers * self.num_directions,
            batch_size,
            self.hidden_size
        ).to(device)
        c0 = torch.zeros(
            self.num_layers * self.num_directions,
            batch_size,
            self.hidden_size
        ).to(device)
        return h0, c0

class HarmonicLoss(nn.Module):
    def __init__(self, num_classes, embedding_size, n=2, epsilon=1e-6):
        super(HarmonicLoss, self).__init__()
        self.n = n
        self.epsilon = epsilon

        # 可学习的类别质心
        self.centroids = nn.Parameter(torch.randn(num_classes, embedding_size))
        nn.init.kaiming_normal_(self.centroids)

    def forward(self, embeddings, targets):
        distances = torch.cdist(embeddings, self.centroids, p=2) + self.epsilon

        # 计算调和分布概率
        inv_dist = 1.0 / torch.pow(distances, self.n)
        probs = inv_dist / (inv_dist.sum(dim=1, keepdim=True) + self.epsilon)

        # 提取目标概率 [batch_size]
        batch_indices = torch.arange(embeddings.size(0), device=embeddings.device)
        target_probs = probs[batch_indices, targets]

        # 避免概率为0导致对数运算错误
        safe_target_probs = torch.clamp(target_probs, min=self.epsilon)

        # 计算负对数似然损失
        loss = -torch.log(safe_target_probs).mean()
        return loss

    def predict(self, embeddings):
        with torch.no_grad():
            # 计算到所有质心的距离
            distances = torch.cdist(embeddings, self.centroids, p=2)
            # 返回距离最小的类别
            return torch.argmin(distances, dim=1)

    def predict_proba(self, embeddings):
        """返回类别概率分布"""
        with torch.no_grad():
            distances = torch.cdist(embeddings, self.centroids, p=2) + self.epsilon
            inv_dist = 1.0 / torch.pow(distances, self.n)
            return inv_dist / (inv_dist.sum(dim=1, keepdim=True) + self.epsilon)

class LSTMKANClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, embedding_size,
                 kan_params1, kan_params2,
                 dropout=0.3, bidirectional=False):
        """
        LSTM + 双层KANLayer嵌入模型（修复版本）
        """
        super(LSTMKANClassifier, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.embedding_size = embedding_size

        # LSTM层
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        # Dropout层
        self.dropout = nn.Dropout(dropout)

        # 修复的KANLayer初始化
        self.kan1 = KANLayer(
            in_dim=hidden_size * self.num_directions,
            out_dim=embedding_size,
            num=kan_params1["num"],
            k=kan_params1["k"],
            noise_scale=kan_params1["noise_scale"],
            grid_range=kan_params1["grid_range"],
            sp_trainable=kan_params1["sp_trainable"],
            sb_trainable=kan_params1["sb_trainable"]
        )

        # 激活函数
        self.activation = nn.ReLU()

        # 第二层KANLayer
        self.kan2 = KANLayer(
            in_dim=embedding_size,
            out_dim=embedding_size,
            num=kan_params2["num"],
            k=kan_params2["k"],
            noise_scale=kan_params2["noise_scale"],
            grid_range=kan_params2["grid_range"],
            sp_trainable=kan_params2["sp_trainable"],
            sb_trainable=kan_params2["sb_trainable"]
        )

    def forward(self, x):
        # 输入形状: [batch_size, seq_len, input_size]
        batch_size = x.size(0)

        # 初始化隐藏状态和细胞状态
        h0, c0 = self.init_hidden(batch_size, x.device)

        # LSTM前向传播
        out, _ = self.lstm(x, (h0, c0))

        # 提取最后一个时间步的输出
        out = out[:, -1, :]  # [batch_size, hidden_size * num_directions]

        # 应用dropout
        out = self.dropout(out)

        # 第一层KANLayer
        embeddings1, _, _, _ = self.kan1(out)

        # 激活函数
        embeddings1 = self.activation(embeddings1)

        # 第二层KANLayer
        embeddings2, _, _, _ = self.kan2(embeddings1)

        return embeddings2

    def init_hidden(self, batch_size, device):
        # 初始化隐藏状态和细胞状态
        h0 = torch.zeros(
            self.num_layers * self.num_directions,
            batch_size,
            self.hidden_size
        ).to(device)
        c0 = torch.zeros(
            self.num_layers * self.num_directions,
            batch_size,
            self.hidden_size
        ).to(device)
        return h0, c0


# === 全局配置 ===
input_shape = (1, 30, 6)  # 输入形状：(batch, seq_len, features)
DEVICE_CONFIG = {
    "SmartMeter": {"cpu_cores": 1, "max_ram_mb": 256},
    "Gateway": {"cpu_cores": 4, "max_ram_mb": 512},
    "Cloud": {}
}


# === 修复的模型加载函数 ===
def load_model(model_path: str, device_type: str, model_class, model_args):
    """修复的模型加载函数"""
    # 检查文件是否存在
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    # 创建模型实例
    model = model_class(**model_args)

    # 加载检查点
    checkpoint = torch.load(model_path, map_location='cpu')

    # 智能状态字典处理
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    # 加载状态字典
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        print(f"部分加载状态字典: {str(e)}")
        # 选择性加载匹配的键
        model_state_dict = model.state_dict()
        matched_state_dict = {}

        for key in state_dict:
            if key in model_state_dict and state_dict[key].shape == model_state_dict[key].shape:
                matched_state_dict[key] = state_dict[key]

        model_state_dict.update(matched_state_dict)
        model.load_state_dict(model_state_dict, strict=False)

    return model


# === 修复的性能评估函数 ===
def evaluate_performance(model, device_type: str):
    """修复的性能评估函数"""
    # 根据设备类型设置不同批次大小
    batch_size = {
        "SmartMeter": 1,
        "Gateway": 16,
        "Cloud": 256
    }[device_type]

    # 准备输入数据
    dummy_input = torch.randn(batch_size, *input_shape[1:])

    # 预热
    for _ in range(5):
        with torch.no_grad():
            _ = model(dummy_input)

    # 内存占用测试
    def inference_wrapper():
        with torch.no_grad():
            model(dummy_input)

    mem_result = memory_usage(inference_wrapper, interval=0.01, max_usage=True)
    mem_usage = mem_result if isinstance(mem_result, float) else max(mem_result)

    # 延迟测试
    latencies = []
    for _ in range(100):
        start = time.perf_counter()
        with torch.no_grad():
            _ = model(dummy_input)
        latencies.append((time.perf_counter() - start) * 1000)  # 毫秒

    avg_latency = np.mean(latencies)
    std_latency = np.std(latencies)

    # CPU利用率
    cpu_percent = psutil.cpu_percent(interval=0.5)

    # 能耗估算
    power = mem_usage * 0.5 + cpu_percent * 0.1

    return {
        "Device": device_type,
        "Batch Size": batch_size,
        "Avg Latency (ms)": f"{avg_latency:.2f} ± {std_latency:.2f}",
        "Peak RAM (MB)": f"{mem_usage:.1f}",
        "CPU (%)": f"{cpu_percent:.1f}",
        "Power (mW)": f"{power:.1f}"
    }


# === 主执行流程 ===
if __name__ == "__main__":
    # 打印系统信息
    print("=== 边缘部署性能评估 ===")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"操作系统: {platform.system()} {platform.release()}")
    print(f"Python版本: {platform.python_version()}")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"处理器: {platform.processor()}")
    print(f"CPU核心: {psutil.cpu_count(logical=False)}物理/{psutil.cpu_count()}逻辑")
    print(f"内存: {psutil.virtual_memory().total / 1024 ** 3:.1f}GB")

    # 修复的模型配置
    MODEL_CONFIGS = [
        {
            "name": "SmartMeter",
            "path": "models/rnn_cl_best.pth",
            "model_class": RNNClassifier,
            "model_args": {
                "input_size": 6,
                "hidden_size": 128,
                "num_layers": 2,
                "num_classes": 5
            }
        },
        {
            "name": "Gateway",
            "path": "models/lstm_hl_best.pth",
            "model_class": LSTMClassifier,
            "model_args": {
                "input_size": 6,
                "hidden_size": 128,
                "num_layers": 2,
                "embedding_size": 64
            }
        },
        {
            "name": "Cloud",
            "path": "models/lstm_kan_hl_best.pth",
            "model_class": LSTMKANClassifier,
            "model_args": {
                "input_size": 6,
                "hidden_size": 128,
                "num_layers": 2,
                "embedding_size": 64,
                "kan_params1": {
                    "num": 7,
                    "k": 3,
                    "noise_scale": 0.1,
                    "grid_range": [-3, 3],
                    "sp_trainable": True,
                    "sb_trainable": True
                },
                "kan_params2": {
                    "num": 5,
                    "k": 4,
                    "noise_scale": 0.05,
                    "grid_range": [-1.5, 1.5],
                    "sp_trainable": True,
                    "sb_trainable": True
                }
            }
        }
    ]

    results = []
    for config in MODEL_CONFIGS:
        print(f"\n>>> 测试 {config['name']} 设备: {config['path']}")
        result = {
            "Device": config["name"],
            "Status": "Success",
            "Error": ""
        }
        try:
            # 加载模型
            model = load_model(
                config["path"],
                config["name"],
                config["model_class"],
                config["model_args"]
            )

            # 评估性能
            metrics = evaluate_performance(model, config["name"])
            result.update(metrics)
            print(f"√ 测试完成")
        except MemoryError:
            result["Status"] = "Memory Error"
            result["Error"] = "内存不足 (OOM)"
            print(f"! 内存不足 (OOM)")
        except FileNotFoundError as e:
            result["Status"] = "File Error"
            result["Error"] = f"模型文件不存在: {str(e)}"
            print(f"! 模型文件不存在: {str(e)}")
        except Exception as e:
            result["Status"] = "Runtime Error"
            result["Error"] = str(e)
            print(f"! 测试失败: {str(e)}")
            import traceback

            traceback.print_exc()

        results.append(result)

    # 打印结果表格
    print("\n=== 边缘部署性能报告 ===")
    headers = ["Device", "Status", "Batch Size", "Avg Latency (ms)",
               "Peak RAM (MB)", "CPU (%)", "Power (mW)", "Error"]

    table_data = []
    for result in results:
        if "Batch Size" not in result:
            result["Batch Size"] = ""
        if "Avg Latency (ms)" not in result:
            result["Avg Latency (ms)"] = ""
        if "Peak RAM (MB)" not in result:
            result["Peak RAM (MB)"] = ""
        if "CPU (%)" not in result:
            result["CPU (%)"] = ""
        if "Power (mW)" not in result:
            result["Power (mW)"] = ""

    # 创建表格数据
    table_data = []
    headers = ["Device", "Status", "Batch Size", "Avg Latency (ms)", "Peak RAM (MB)", "CPU (%)", "Power (mW)", "Error"]

    for res in results:
        table_data.append([
            res.get("Device", ""),
            res.get("Status", ""),
            res.get("Batch Size", ""),
            res.get("Avg Latency (ms)", ""),
            res.get("Peak RAM (MB)", ""),
            res.get("CPU (%)", ""),
            res.get("Power (mW)", ""),
            res.get("Error", "")
        ])

    # 打印表格
    if TABULATE_AVAILABLE:
        try:
            print(tabulate(table_data, headers=headers, tablefmt="grid"))
        except Exception as e:
            print(f"表格打印失败: {str(e)}")
            print("使用简单格式输出结果:")
            for row in table_data:
                print("\t".join(map(str, row)))
    else:
        print("警告：未安装tabulate，以简单格式输出结果")
        for row in table_data:
            print("\t".join(map(str, row)))

    # 保存到CSV（增强兼容性）
    if results:
        csv_path = f"result.csv"

        # 确保所有结果都有相同的字段
        all_keys = set()
        for result in results:
            all_keys |= set(result.keys())

        # 添加缺失字段
        for result in results:
            for key in all_keys:
                if key not in result:
                    result[key] = ""

        try:
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=sorted(all_keys))
                writer.writeheader()
                writer.writerows(results)

            print(f"\n结果已保存至: {os.path.abspath(csv_path)}")
        except Exception as e:
            print(f"保存CSV失败: {str(e)}")
            print("尝试保存为简单格式...")
            try:
                with open(csv_path, 'w', encoding='utf-8') as f:
                    f.write("Device,Status,Batch Size,Avg Latency (ms),Peak RAM (MB),CPU (%),Power (mW),Error\n")
                    for res in results:
                        f.write(f"{res.get('Device', '')},"
                                f"{res.get('Status', '')},"
                                f"{res.get('Batch Size', '')},"
                                f"{res.get('Avg Latency (ms)', '')},"
                                f"{res.get('Peak RAM (MB)', '')},"
                                f"{res.get('CPU (%)', '')},"
                                f"{res.get('Power (mW)', '')},"
                                f"{res.get('Error', '')}\n")
                print(f"简单格式结果已保存至: {os.path.abspath(csv_path)}")
            except Exception as e2:
                print(f"保存简单格式也失败: {str(e2)}")
                print("请在控制台手动记录结果:")
                for res in results:
                    print(res)

    print("\n测试完成!")