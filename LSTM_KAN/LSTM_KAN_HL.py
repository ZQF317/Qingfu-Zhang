import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import numpy as np
import matplotlib.pyplot as plt
import os
import logging
import time
from datetime import datetime
import pyarrow.parquet as pq
import torch
from sklearn.metrics import f1_score  # 导入F1分数计算
from kan import KANLayer

# 配置日志和模型保存路径
os.makedirs('log', exist_ok=True)
os.makedirs('models', exist_ok=True)

# 日志配置
logging.basicConfig(
    filename='log/lstm_kan_hl_training.log',  # hl标识
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('DeepKANLSTM')

# 确保可重现性
torch.manual_seed(317)
np.random.seed(317)

# 设置matplotlib避免中文警告
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# Harmonic Loss损失函数
class HarmonicLoss(nn.Module):
    def __init__(self, num_classes, embedding_size, n=2, epsilon=1e-6):
        super(HarmonicLoss, self).__init__()
        self.n = n
        self.epsilon = epsilon

        # 可学习的类别质心
        self.centroids = nn.Parameter(torch.randn(num_classes, embedding_size))
        nn.init.kaiming_normal_(self.centroids)

        logger.info(f"Initialized Harmonic Loss with {num_classes} classes and embedding size {embedding_size}")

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
        """返回类别概率分布 - 用于ROC曲线计算"""
        with torch.no_grad():
            distances = torch.cdist(embeddings, self.centroids, p=2) + self.epsilon
            inv_dist = 1.0 / torch.pow(distances, self.n)
            return inv_dist / (inv_dist.sum(dim=1, keepdim=True) + self.epsilon)


# 获取GPU详细信息
def get_gpu_info():
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        cuda_version = torch.version.cuda
        gpu_memory = f"{torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.2f} GB"
        return f"CUDA Device: {gpu_name} | CUDA Version: {cuda_version} | GPU Memory: {gpu_memory}"
    else:
        return "No GPU available, using CPU"


# =============================
# 1. 加载预处理数据
# =============================
def load_parquet_data():
    logger.info("Loading preprocessed data from parquet files...")

    # 加载训练集
    train_table = pq.read_table("../data/processed_data/train_dataset.parquet")
    train_df = train_table.to_pandas()

    # 正确重建特征数组
    X_train = np.array([
        np.array(x, dtype=np.float32).reshape(shape)
        for x, shape in zip(train_df['features_flat'], train_df['original_shape'])
    ])
    y_train = train_df['target'].values.astype(np.int64)

    # 加载验证集
    val_table = pq.read_table("../data/processed_data/val_dataset.parquet")
    val_df = val_table.to_pandas()
    X_val = np.array([
        np.array(x, dtype=np.float32).reshape(shape)
        for x, shape in zip(val_df['features_flat'], val_df['original_shape'])
    ])
    y_val = val_df['target'].values.astype(np.int64)

    # 加载测试集
    test_table = pq.read_table("../data/processed_data/test_dataset.parquet")
    test_df = test_table.to_pandas()
    X_test = np.array([
        np.array(x, dtype=np.float32).reshape(shape)
        for x, shape in zip(test_df['features_flat'], test_df['original_shape'])
    ])
    y_test = test_df['target'].values.astype(np.int64)

    logger.info(f"Train shape: {X_train.shape}, {y_train.shape}")
    logger.info(f"Validation shape: {X_val.shape}, {y_val.shape}")
    logger.info(f"Test shape: {X_test.shape}, {y_test.shape}")

    return X_train, y_train, X_val, y_val, X_test, y_test


# =============================
# 2. 数据集类
# =============================
class ParquetPowerDataset(data.Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# =============================
# 3. LSTM + 双层KANLayer模型定义
# =============================
class DeepKANEmbedding(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers,
                 embedding_size, kan_params1, kan_params2,
                 dropout=0.3, bidirectional=False):
        super(DeepKANEmbedding, self).__init__()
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

        # 第一层KANLayer
        self.kan1 = KANLayer(
            in_dim=hidden_size * self.num_directions,
            out_dim=embedding_size,
            **kan_params1
        )

        # 激活函数
        self.activation = nn.ReLU()

        # 第二层KANLayer
        self.kan2 = KANLayer(
            in_dim=embedding_size,
            out_dim=embedding_size,  # 保持相同维度或根据需求调整
            **kan_params2
        )

        # 日志记录器
        self.logger = logging.getLogger('DeepKANEmbedding')
        self.logger.info(f"Created DeepKANEmbedding with double KAN layers")
        self.logger.info(f"First KANLayer: {kan_params1}")
        self.logger.info(f"Second KANLayer: {kan_params2}")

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


# =============================
# 4. 训练函数（优化模型保存策略）
# =============================
def train_model(model, criterion, train_loader, val_loader, optimizer,
                device, n_epochs=50, patience=7):
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': [],
        'epoch_times': []
    }

    # 早停机制变量
    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_epoch = -1
    early_stop_counter = 0
    early_stop_triggered = False
    # 使用固定文件名保存最佳模型（包含hl标识）
    best_model_path = "models/best_lstm_kan_hl_model.pth"

    start_time = time.time()

    for epoch in range(n_epochs):
        epoch_start = time.time()

        # 训练阶段
        model.train()
        criterion.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            # 前向传播得到嵌入向量
            embeddings = model(inputs)

            # 使用Harmonic Loss计算损失
            loss = criterion(embeddings, labels)

            loss.backward()
            # 梯度裁剪 - 防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(criterion.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()

            # 预测类别
            predicted = criterion.predict(embeddings)
            correct_train += (predicted == labels).sum().item()
            total_train += labels.size(0)

            # 每100个批次记录一次
            if batch_idx % 100 == 0:
                batch_loss = loss.item()
                batch_acc = correct_train / total_train
                logger.info(f"Epoch {epoch + 1}/{n_epochs}, Batch {batch_idx}/{len(train_loader)}, "
                            f"Loss: {batch_loss:.4f}, Acc: {batch_acc:.4f}")

        # 计算训练平均损失和准确率
        train_loss = running_loss / len(train_loader)
        train_acc = correct_train / total_train
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)

        # 验证阶段
        model.eval()
        criterion.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)

                # 前向传播得到嵌入向量
                embeddings = model(inputs)

                # 使用Harmonic Loss计算损失
                loss = criterion(embeddings, labels)
                val_loss += loss.item()

                # 预测类别
                predicted = criterion.predict(embeddings)
                correct_val += (predicted == labels).sum().item()
                total_val += labels.size(0)

        # 计算验证平均损失和准确率
        val_loss = val_loss / len(val_loader)
        val_acc = correct_val / total_val
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        # 记录训练历史
        epoch_time = time.time() - epoch_start
        history['epoch_times'].append(epoch_time)

        # 记录日志
        logger.info(f"Epoch {epoch + 1}/{n_epochs} completed in {epoch_time:.2f} seconds")
        logger.info(f"  Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        logger.info(f"  Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")

        # 更新最佳模型 (基于验证损失)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch + 1
            early_stop_counter = 0  # 重置早停计数器

            # 保存最佳模型（覆盖之前的）
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'criterion_state_dict': criterion.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, best_model_path)
            logger.info(
                f"Saved best DeepKAN model: {best_model_path} (Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f})")
        else:
            # 没有改进，增加早停计数器
            early_stop_counter += 1
            logger.info(f"No improvement in validation loss. Early stop counter: {early_stop_counter}/{patience}")

            # 检查早停条件
            if early_stop_counter >= patience:
                early_stop_triggered = True
                logger.info(f"Early stopping triggered at epoch {epoch + 1}. Best was at epoch {best_epoch}.")
                break

    # 计算总训练时间
    total_time = time.time() - start_time
    actual_epochs = epoch + 1
    if early_stop_triggered:
        logger.info(f"Training stopped early! Actual epochs: {actual_epochs}, Best epoch: {best_epoch}.")
    else:
        logger.info(f"Training completed all {n_epochs} epochs! Best epoch: {best_epoch}.")

    logger.info(f"Total training time: {total_time / 60:.2f} minutes")

    # 将早停相关信息添加到历史记录中
    history['early_stop_triggered'] = early_stop_triggered
    history['early_stop_epoch'] = actual_epochs if early_stop_triggered else None
    history['best_epoch'] = best_epoch
    history['actual_epochs'] = actual_epochs

    return model, criterion, history, best_val_acc, best_model_path, best_epoch, early_stop_triggered, actual_epochs


# =============================
# 5. 增强测试函数（添加F1分数和ROC数据）
# =============================
def test_model(model, criterion, test_loader, device, model_path=None):
    if model_path:
        logger.info(f"Loading model for testing: {model_path}")
        try:
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            criterion.load_state_dict(checkpoint['criterion_state_dict'])
        except Exception as e:
            logger.warning(f"Failed to load model: {str(e)}")
            logger.warning("Using current model")

    model.eval()
    criterion.eval()
    test_loss = 0.0
    all_labels = []
    all_preds = []
    all_probs = []

    test_start = time.time()

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            # 前向传播得到嵌入向量
            embeddings = model(inputs)

            # 使用Harmonic Loss计算损失
            loss = criterion(embeddings, labels)
            test_loss += loss.item()

            # 预测类别
            predicted = criterion.predict(embeddings)

            # 获取概率分布（用于ROC曲线）
            probas = criterion.predict_proba(embeddings)

            # 收集结果
            all_labels.append(labels.cpu().numpy())
            all_preds.append(predicted.cpu().numpy())
            all_probs.append(probas.cpu().numpy())

    # 计算最终指标
    test_loss /= len(test_loader)
    test_acc = np.mean(np.concatenate(all_preds) == np.concatenate(all_labels))

    # 计算F1分数（宏平均和微平均）
    f1_macro = f1_score(np.concatenate(all_labels), np.concatenate(all_preds), average='macro')
    f1_micro = f1_score(np.concatenate(all_labels), np.concatenate(all_preds), average='micro')

    # 保存ROC数据
    all_labels_np = np.concatenate(all_labels)
    all_probs_np = np.concatenate(all_probs)
    roc_data_path = 'models/roc_lstm_kan_hl_data.npz'
    np.savez(roc_data_path,
             true_labels=all_labels_np,
             probabilities=all_probs_np,
             predicted_labels=np.concatenate(all_preds))

    logger.info(f"Saved ROC data for ensemble plotting: {roc_data_path}")

    test_time = time.time() - test_start

    logger.info(f"Testing complete! Time: {test_time:.2f} seconds")
    logger.info(f"Test results: Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}")
    logger.info(f"F1 Macro: {f1_macro:.4f}, F1 Micro: {f1_micro:.4f}")

    return test_loss, test_acc, f1_macro, f1_micro


# =============================
# 6. 增强可视化函数（含F1分数）
# =============================
def visualize_history(history, test_loss, test_acc, f1_macro, f1_micro,
                      best_epoch, early_stop_epoch=None):
    plt.figure(figsize=(16, 14))

    # 损失曲线
    plt.subplot(2, 1, 1)
    epochs = range(1, len(history['train_loss']) + 1)

    # 绘制训练和验证损失
    plt.plot(epochs, history['train_loss'], label='Training Loss', marker='o', alpha=0.7)
    plt.plot(epochs, history['val_loss'], label='Validation Loss', marker='s', alpha=0.7)

    # 标记最佳模型位置
    if best_epoch <= len(epochs):
        best_val_loss = history['val_loss'][best_epoch - 1]
        plt.scatter(best_epoch, best_val_loss, c='red', s=100, zorder=10,
                    label=f'Best Model (Epoch {best_epoch})')

    # 标记早停位置
    if early_stop_epoch and early_stop_epoch <= len(epochs):
        early_stop_loss = history['val_loss'][early_stop_epoch - 1]
        plt.scatter(early_stop_epoch, early_stop_loss, c='green', s=100, marker='s',
                    edgecolors='black', zorder=10, label=f'Early Stop (Epoch {early_stop_epoch})')

    plt.title(f'DeepKAN Loss Curve (Test Loss: {test_loss:.4f})')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(bottom=0)

    # 添加水平线标记最佳验证损失
    plt.axhline(y=best_val_loss, color='gray', linestyle='--', alpha=0.5)

    # 准确率曲线
    plt.subplot(2, 1, 2)
    plt.plot(epochs, history['train_acc'], label='Training Accuracy', marker='o', alpha=0.7)
    plt.plot(epochs, history['val_acc'], label='Validation Accuracy', marker='s', alpha=0.7)

    # 标记最佳模型位置
    if best_epoch <= len(epochs):
        best_val_acc = history['val_acc'][best_epoch - 1]
        plt.scatter(best_epoch, best_val_acc, c='red', s=100, zorder=10,
                    label=f'Best Model (Epoch {best_epoch})')

    # 标记早停位置
    if early_stop_epoch and early_stop_epoch <= len(epochs):
        early_stop_acc = history['val_acc'][early_stop_epoch - 1]
        plt.scatter(early_stop_epoch, early_stop_acc, c='green', s=100, marker='s',
                    edgecolors='black', zorder=10, label=f'Early Stop (Epoch {early_stop_epoch})')

    # 添加测试结果信息（含F1分数）
    plt.figtext(0.5, 0.01,
                f"Test Results: Loss={test_loss:.4f}, Acc={test_acc:.4f}, F1 Macro={f1_macro:.4f}, F1 Micro={f1_micro:.4f}",
                ha="center", fontsize=11,
                bbox={"facecolor": "lightblue", "alpha": 0.3, "pad": 5})

    plt.title(f'DeepKAN Accuracy Curve (Test Accuracy: {test_acc:.4f})')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)

    # 添加图例说明
    plt.figtext(0.5, 0.05,
                f"Markers: ● Best model (epoch {best_epoch}) | ■ Early stop (epoch {early_stop_epoch if early_stop_epoch else 'N/A'})",
                ha="center", fontsize=10,
                bbox={"facecolor": "orange", "alpha": 0.2, "pad": 5})

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    # 保存图像（含hl标识）
    plot_path = 'models/lstm_kan_hl_training_history.png'
    plt.savefig(plot_path, dpi=300)
    logger.info(f"Saved DeepKAN training history plot: {plot_path}")
    plt.close()


# =============================
# 7. 主程序（含F1分数和ROC支持）
# =============================
def main():
    # 设备设置和GPU信息增强
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_info = get_gpu_info()
    logger.info(f"Hardware Info: {device_info}")
    print(f"Hardware Info: {device_info}")

    # 加载数据
    X_train, y_train, X_val, y_val, X_test, y_test = load_parquet_data()

    # 数据参数
    SEQ_LENGTH = X_train.shape[1]
    NUM_FEATURES = X_train.shape[2]
    NUM_CLASSES = len(np.unique(y_train))

    logger.info(
        f"Extracted parameters: SEQ_LENGTH={SEQ_LENGTH}, NUM_FEATURES={NUM_FEATURES}, NUM_CLASSES={NUM_CLASSES}")

    # 设置训练参数
    BATCH_SIZE = 128
    MAX_EPOCHS = 50
    PATIENCE = 7
    LR = 2e-4
    EMBEDDING_SIZE = 64

    # LSTM参数
    HIDDEN_SIZE = 128
    NUM_LAYERS = 2
    DROPOUT = 0.3
    BIDIRECTIONAL = False

    # 第一层KAN参数 - 粗粒度特征提取
    kan_params1 = {
        'num': 7,  # 更多网格点
        'k': 3,
        'noise_scale': 0.1,
        'grid_range': [-3, 3],  # 更大的范围
        'sp_trainable': True,
        'sb_trainable': True,
        'device': device
    }

    # 第二层KAN参数 - 细粒度特征处理
    kan_params2 = {
        'num': 5,  # 更少的网格点
        'k': 4,  # 更高阶多项式
        'noise_scale': 0.05,
        'grid_range': [-1.5, 1.5],  # 更小的范围
        'sp_trainable': True,
        'sb_trainable': True,
        'device': device
    }

    logger.info(f"Training settings: Max Epochs={MAX_EPOCHS}, Patience={PATIENCE}, LR={LR}")
    logger.info(f"Embedding size: {EMBEDDING_SIZE}")

    # 创建数据集
    logger.info("Creating datasets...")
    train_dataset = ParquetPowerDataset(X_train, y_train)
    val_dataset = ParquetPowerDataset(X_val, y_val)
    test_dataset = ParquetPowerDataset(X_test, y_test)

    # 数据加载器
    train_loader = data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = data.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Validation batches: {len(val_loader)}")
    logger.info(f"Test batches: {len(test_loader)}")

    # 初始化模型
    model = DeepKANEmbedding(
        input_size=NUM_FEATURES,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        embedding_size=EMBEDDING_SIZE,
        kan_params1=kan_params1,
        kan_params2=kan_params2,
        dropout=DROPOUT,
        bidirectional=BIDIRECTIONAL
    ).to(device)

    # 初始化Harmonic Loss
    criterion = HarmonicLoss(num_classes=NUM_CLASSES, embedding_size=EMBEDDING_SIZE).to(device)

    # 计算模型参数量
    model_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion_params = sum(p.numel() for p in criterion.parameters() if p.requires_grad)
    total_params = model_params + criterion_params

    logger.info(f"DeepKAN-Embedding model parameters: {model_params:,}")
    logger.info(f"Loss function parameters: {criterion_params:,}")
    logger.info(f"Total trainable parameters: {total_params:,}")

    # 优化器
    optimizer = optim.Adam([
        {'params': model.parameters()},
        {'params': criterion.parameters()}
    ], lr=LR)

    # 训练模型
    logger.info(f"Starting DeepKAN model training with double KAN layers...")
    trained_model, criterion, history, best_val_acc, best_model_path, best_epoch, early_stop_triggered, actual_epochs = train_model(
        model, criterion, train_loader, val_loader, optimizer, device,
        n_epochs=MAX_EPOCHS, patience=PATIENCE
    )

    logger.info(f"Best validation accuracy: {best_val_acc:.4f} at epoch {best_epoch}")
    logger.info(f"Best model saved at: {best_model_path}")

    # 在测试集上评估
    logger.info("Evaluating best DeepKAN model on test set...")
    test_loss, test_acc, f1_macro, f1_micro = test_model(trained_model, criterion, test_loader, device, best_model_path)

    # 可视化训练历史（含F1分数）
    visualize_history(history, test_loss, test_acc, f1_macro, f1_micro, best_epoch,
                      history.get('early_stop_epoch') if early_stop_triggered else None)

    # 创建训练报告（含F1分数和ROC信息）
    avg_epoch_time = np.mean(history['epoch_times'])
    early_stop_epoch = history.get('early_stop_epoch', actual_epochs) if early_stop_triggered else None
    total_training_time = sum(history['epoch_times'])
    peak_memory = torch.cuda.max_memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0

    report = (
        f"\n===== DeepKAN Power Prediction Report =====\n"
        f"Training date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Hardware: {device_info}\n\n"
        f"Configuration:\n"
        f"  Sequence length: {SEQ_LENGTH}\n"
        f"  Features: {NUM_FEATURES}\n"
        f"  Classes: {NUM_CLASSES}\n"
        f"  Embedding size: {EMBEDDING_SIZE}\n"
        f"  Hidden size: {HIDDEN_SIZE}\n"
        f"  Number of layers: {NUM_LAYERS}\n"
        f"  Bidirectional: {BIDIRECTIONAL}\n"
        f"  Dropout: {DROPOUT}\n"
        f"  Batch size: {BATCH_SIZE}\n"
        f"  Max epochs: {MAX_EPOCHS}\n"
        f"  Patience: {PATIENCE}\n"
        f"  Learning rate: {LR}\n"
        f"  Model params: {model_params:,}\n"
        f"  Loss function params: {criterion_params:,}\n"
        f"  Total params: {total_params:,}\n"
        f"KANLayer1 params: {kan_params1}\n"
        f"KANLayer2 params: {kan_params2}\n\n"
        f"Training Results:\n"
        f"  Best epoch: {best_epoch}\n"
        f"  Actual epochs completed: {actual_epochs}\n"
        f"  Early stopping triggered: {'Yes' if early_stop_triggered else 'No'}"
        f"{f' (at epoch {early_stop_epoch})' if early_stop_triggered else ''}\n"
        f"  Final train loss: {history['train_loss'][-1]:.4f}\n"
        f"  Final validation loss: {history['val_loss'][-1]:.4f}\n"
        f"  Final train accuracy: {history['train_acc'][-1]:.4f}\n"
        f"  Final validation accuracy: {history['val_acc'][-1]:.4f}\n"
        f"  Best validation accuracy: {best_val_acc:.4f} (epoch {best_epoch})\n\n"
        f"Test Results:\n"
        f"  Test loss: {test_loss:.4f}\n"
        f"  Test accuracy: {test_acc:.4f}\n"
        f"  F1 Macro: {f1_macro:.4f}\n"
        f"  F1 Micro: {f1_micro:.4f}\n\n"
        f"ROC Data:\n"
        f"  Saved at: models/roc_lstm_kan_hl_data.npz\n\n"
        f"Performance:\n"
        f"  Total training time: {total_training_time:.2f} seconds ({total_training_time / 60:.2f} min)\n"
        f"  Avg. epoch time: {avg_epoch_time:.2f} seconds\n"
        f"  Peak memory usage: {peak_memory:.2f} GB\n" if torch.cuda.is_available() else ""
                                                                                         f"=====================================================\n"
    )

    # 记录和打印报告
    logger.info(report)
    print(report)

    # 保存报告到文件（含hl标识）
    report_path = 'models/lstm_kan_hl_training_report.txt'
    with open(report_path, 'w') as f:
        f.write(report)
    logger.info(f"Saved training report: {report_path}")

    # 保存训练历史数据（含hl标识）
    history_path = 'models/lstm_kan_hl_training_history.npy'
    np.save(history_path, history)
    logger.info(f"Saved training history: {history_path}")


if __name__ == "__main__":
    main()