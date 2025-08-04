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
from sklearn.metrics import f1_score
import torch

# 配置日志和模型保存路径
os.makedirs('log', exist_ok=True)
os.makedirs('models', exist_ok=True)

# 日志配置
logging.basicConfig(
    filename='log/rnn_hl_training.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('PowerPredictionRNN')

# 确保可重现性
torch.manual_seed(317)
np.random.seed(317)

# 设置matplotlib避免中文警告
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# =============================
# 定义谐波损失函数
# =============================
class HarmonicLoss(nn.Module):
    def __init__(self, num_classes, embedding_size, n=2, epsilon=1e-6):
        """
        谐波损失函数 - 基于距离的分类损失

        参数:
            num_classes (int): 类别数量
            embedding_size (int): 嵌入向量维度
            n (int): 距离的幂次（默认为2）
            epsilon (float): 避免除零的小常数
        """
        super(HarmonicLoss, self).__init__()
        self.n = n
        self.epsilon = epsilon
        self.num_classes = num_classes
        self.embedding_size = embedding_size

        # 可学习的类别质心 - 使用更好的初始化方法
        self.centroids = nn.Parameter(torch.randn(num_classes, embedding_size))
        nn.init.xavier_uniform_(self.centroids)  # 更好的初始化方法

        logger.info(f"Initialized Harmonic Loss with {num_classes} classes and embedding size {embedding_size}")

    def forward(self, embeddings, targets):
        # 计算输入嵌入向量与各质心之间的距离
        # embeddings.shape = (batch_size, embedding_size)
        # self.centroids.shape = (num_classes, embedding_size)
        distances = torch.cdist(embeddings, self.centroids, p=2) + self.epsilon

        # 计算调和分布概率
        inv_dist = 1.0 / torch.pow(distances, self.n)
        probs = inv_dist / (inv_dist.sum(dim=1, keepdim=True) + self.epsilon)

        # 提取目标类别的概率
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
# 3. RNN模型定义（返回嵌入向量和logits）
# =============================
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

        # 全连接输出层 - 使用更好的初始化
        self.fc = nn.Linear(hidden_size, num_classes)
        nn.init.xavier_uniform_(self.fc.weight)

    def forward(self, x):
        # 输入形状: [batch_size, seq_len, input_size]
        batch_size = x.size(0)

        # 初始化隐藏状态
        h0 = self.init_hidden(batch_size, x.device)

        # RNN前向传播
        out, _ = self.rnn(x, h0)

        # 提取最后一个时间步的输出（嵌入向量）
        embeddings = out[:, -1, :]  # 使用最后一个时间步的输出 [batch_size, hidden_size]

        # 全连接层获取logits
        logits = self.fc(embeddings)

        return logits, embeddings  # 返回logits和嵌入向量

    def init_hidden(self, batch_size, device):
        # 初始化隐藏状态
        h0 = torch.zeros(
            self.num_layers,
            batch_size,
            self.hidden_size
        ).to(device)
        return h0


# =============================
# 4. 增强的训练函数（使用谐波损失）
# =============================
def train_model(model, harmonic_loss, train_loader, val_loader, optimizer,
                device, n_epochs=30, patience=7):
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': [],
        'epoch_times': []
    }

    # 早停相关变量
    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_model_path = None
    best_loss_path = None
    best_epoch = 0
    early_stop_counter = 0
    early_stop_triggered = False
    early_stop_epoch = 0

    start_time = time.time()

    for epoch in range(n_epochs):
        epoch_start = time.time()

        # 训练阶段
        model.train()
        harmonic_loss.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            # 前向传播
            logits, embeddings = model(inputs)

            # 使用谐波损失计算损失
            loss = harmonic_loss(embeddings, labels)

            # 反向传播
            loss.backward()
            # 梯度裁剪 - 防止RNN梯度爆炸（使用更安全的裁剪值）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()

            # 使用谐波损失进行预测（基于嵌入向量）
            predicted = harmonic_loss.predict(embeddings)
            correct_train += (predicted == labels).sum().item()
            total_train += labels.size(0)

            # 每100个批次记录一次
            if batch_idx % 100 == 0:
                batch_loss = loss.item()
                batch_acc = (predicted == labels).sum().item() / labels.size(0)
                logger.info(f"Epoch {epoch + 1}/{n_epochs}, Batch {batch_idx}/{len(train_loader)}, "
                            f"Loss: {batch_loss:.4f}, Acc: {batch_acc:.4f}")

        # 计算训练平均损失和准确率
        train_loss = running_loss / len(train_loader)
        train_acc = correct_train / total_train

        # 验证阶段
        model.eval()
        harmonic_loss.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)

                # 前向传播
                logits, embeddings = model(inputs)

                # 使用谐波损失计算损失
                loss = harmonic_loss(embeddings, labels)
                val_loss += loss.item()

                # 使用谐波损失进行预测（基于嵌入向量）
                predicted = harmonic_loss.predict(embeddings)
                correct_val += (predicted == labels).sum().item()
                total_val += labels.size(0)

        # 计算验证平均损失和准确率
        val_loss = val_loss / len(val_loader)
        val_acc = correct_val / total_val

        # 记录训练历史
        epoch_time = time.time() - epoch_start
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['epoch_times'].append(epoch_time)

        # 记录日志
        logger.info(f"Epoch {epoch + 1}/{n_epochs} completed in {epoch_time:.2f} seconds")
        logger.info(f"  Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        logger.info(f"  Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")

        # 检查验证损失是否改善
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch + 1

            # 删除旧的best模型（如果存在）
            if best_model_path and os.path.exists(best_model_path):
                os.remove(best_model_path)
            if best_loss_path and os.path.exists(best_loss_path):
                os.remove(best_loss_path)

            # 使用固定文件名保存最佳模型和损失函数
            model_path = f'models/rnn_hl_best.pth'
            loss_path = f'models/rnn_hl_loss_best.pth'

            # 保存模型
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, model_path)

            # 保存损失函数
            torch.save({
                'epoch': epoch + 1,
                'loss_state_dict': harmonic_loss.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, loss_path)

            best_model_path = model_path
            best_loss_path = loss_path
            logger.info(f"Saved best RNN model and harmonic loss at epoch {epoch + 1}")
            logger.info(f"  Model path: {model_path}")
            logger.info(f"  Loss path: {loss_path}")

            # 重置早停计数器
            early_stop_counter = 0
        else:
            # 验证损失没有改善，增加早停计数器
            early_stop_counter += 1
            logger.info(f"No improvement in validation loss for {early_stop_counter}/{patience} epochs")

            # 检查是否触发早停
            if early_stop_counter >= patience:
                early_stop_triggered = True
                early_stop_epoch = epoch + 1
                logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                break  # 结束训练循环

    # 计算总训练时间
    total_time = time.time() - start_time
    logger.info(f"Training complete! Total time: {total_time / 60:.2f} minutes")

    # 记录训练状态
    actual_epochs = len(history['val_loss'])
    logger.info(f"Actual training epochs: {actual_epochs}/{n_epochs}")

    # 检查是否有最佳模型（可能早停触发前就有）
    if best_model_path is None and not early_stop_triggered:
        # 如果没有保存过最佳模型（但已完成所有epoch），保存最终模型
        model_path = f'models/rnn_hl_best.pth'
        loss_path = f'models/rnn_hl_loss_best.pth'

        # 保存模型
        torch.save({
            'epoch': n_epochs,
            'model_state_dict': model.state_dict(),
            'val_loss': history['val_loss'][-1],
            'val_acc': history['val_acc'][-1],
        }, model_path)

        # 保存损失函数
        torch.save({
            'epoch': n_epochs,
            'loss_state_dict': harmonic_loss.state_dict(),
            'val_loss': history['val_loss'][-1],
            'val_acc': history['val_acc'][-1],
        }, loss_path)

        best_model_path = model_path
        best_loss_path = loss_path
        best_epoch = n_epochs
        logger.info(f"Saved final model as best: {model_path}, {loss_path}")

    return model, harmonic_loss, history, best_val_acc, best_model_path, best_loss_path, best_epoch, early_stop_triggered, early_stop_epoch


# =============================
# 5. 增强的测试函数（使用谐波损失）
# =============================
def test_model(model, harmonic_loss, test_loader, device, model_path=None, loss_path=None):
    if model_path and loss_path:
        logger.info(f"Loading model and harmonic loss for testing: {model_path}, {loss_path}")
        try:
            # 加载模型
            model_checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(model_checkpoint['model_state_dict'])

            # 加载损失函数
            loss_checkpoint = torch.load(loss_path, map_location=device)
            harmonic_loss.load_state_dict(loss_checkpoint['loss_state_dict'])

            logger.info(f"Loaded model and harmonic loss from epoch {model_checkpoint['epoch']}")
        except Exception as e:
            logger.warning(f"Failed to load best model or loss: {e}, using current model and loss")
            logger.error("Exception details:", exc_info=True)

    model.eval()
    harmonic_loss.eval()
    test_loss = 0.0
    correct_test = 0
    total_test = 0

    # 用于存储ROC数据和计算F1分数
    all_labels = []
    all_preds = []
    all_probs = []

    test_start = time.time()

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            # 前向传播
            logits, embeddings = model(inputs)

            # 使用谐波损失计算损失
            loss = harmonic_loss(embeddings, labels)
            test_loss += loss.item()

            # 使用谐波损失进行预测（基于嵌入向量）
            predicted = harmonic_loss.predict(embeddings)

            # 获取所有类别的概率（使用谐波损失）
            probs = harmonic_loss.predict_proba(embeddings)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

            correct_test += (predicted == labels).sum().item()
            total_test += labels.size(0)

    # 合并所有概率
    all_probs = np.vstack(all_probs)  # (n_samples, n_classes)

    # 计算最终指标
    test_loss /= len(test_loader)
    test_acc = correct_test / total_test

    # 计算F1分数
    if len(np.unique(all_labels)) > 1:
        f1_macro = f1_score(all_labels, all_preds, average='macro')
        f1_micro = f1_score(all_labels, all_preds, average='micro')
    else:
        logger.warning("Only one class present in test data, cannot calculate F1 score")
        f1_macro = f1_micro = 0.0

    test_time = time.time() - test_start

    logger.info(f"Testing complete! Time: {test_time:.2f} seconds")
    logger.info(f"Test results: Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}")
    logger.info(f"F1 Macro: {f1_macro:.4f}, F1 Micro: {f1_micro:.4f}")

    # 保存ROC数据（真实标签和预测概率）
    roc_data_path = 'models/rnn_hl_roc_data.npz'
    np.savez(roc_data_path,
             true_labels=np.array(all_labels),
             probabilities=all_probs,
             predicted_labels=np.array(all_preds))
    logger.info(f"Saved ROC data to {roc_data_path}")

    return test_loss, test_acc, f1_macro, f1_micro


# =============================
# 6. 可视化函数
# =============================
def visualize_history(history, test_loss, test_acc, f1_macro, f1_micro,
                      best_epoch, early_stop_triggered=False, early_stop_epoch=None):
    plt.figure(figsize=(16, 8))

    # 损失曲线
    plt.subplot(2, 1, 1)
    plt.plot(history['train_loss'], label='Training Loss', marker='o')
    plt.plot(history['val_loss'], label='Validation Loss', marker='o')

    # 标记最佳模型位置（红色点）
    plt.scatter(best_epoch - 1, history['val_loss'][best_epoch - 1],
                color='red', s=100, zorder=10,
                label=f'Best Model (Epoch {best_epoch})')

    # 标记早停位置（绿色方块）
    if early_stop_triggered and early_stop_epoch is not None:
        plt.scatter(early_stop_epoch - 1, history['val_loss'][early_stop_epoch - 1],
                    color='green', marker='s', s=100, zorder=10,
                    label=f'Early Stop (Epoch {early_stop_epoch})')

    plt.title(f'Model Loss Curve (Test Loss: {test_loss:.4f})')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    plt.ylim(bottom=0)

    # 准确率曲线
    plt.subplot(2, 1, 2)
    plt.plot(history['train_acc'], label='Training Accuracy', marker='o')
    plt.plot(history['val_acc'], label='Validation Accuracy', marker='o')

    # 标记最佳模型位置（红色点）
    plt.scatter(best_epoch - 1, history['val_acc'][best_epoch - 1],
                color='red', s=100, zorder=10,
                label=f'Best Model (Epoch {best_epoch})')

    # 标记早停位置（绿色方块）
    if early_stop_triggered and early_stop_epoch is not None:
        plt.scatter(early_stop_epoch - 1, history['val_acc'][early_stop_epoch - 1],
                    color='green', marker='s', s=100, zorder=10,
                    label=f'Early Stop (Epoch {early_stop_epoch})')

    plt.title(f'Model Accuracy Curve (Test Accuracy: {test_acc:.4f})')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    plt.ylim(0, 1)

    # 在图表底部添加测试结果
    plt.figtext(0.5, 0.01,
                f"Test Results: Accuracy={test_acc:.4f}, F1 Macro={f1_macro:.4f}, F1 Micro={f1_micro:.4f}",
                ha="center", fontsize=10,
                bbox={"facecolor": "orange", "alpha": 0.2, "pad": 5})

    plt.tight_layout()

    # 保存图像
    plot_path = 'models/rnn_hl_training_history.png'
    plt.savefig(plot_path, dpi=300)
    logger.info(f"Saved training history plot: {plot_path}")
    plt.close()


# =============================
# 7. 主程序（使用谐波损失）
# =============================
def main():
    # 增强的GPU信息
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == 'cuda':
        device_info = f"{torch.cuda.get_device_name(0)}"
        cuda_version = torch.version.cuda
        total_mem = f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB"
        logger.info(f"Using CUDA device: {device_info}")
        logger.info(f"CUDA version: {cuda_version}")
        logger.info(f"GPU Memory: {total_mem}")
    else:
        device_info = "CPU"
        logger.info(f"Using device: CPU")

    # 加载数据
    X_train, y_train, X_val, y_val, X_test, y_test = load_parquet_data()

    # 检查数据有效性
    unique_classes = np.unique(np.concatenate([y_train, y_val, y_test]))
    logger.info(f"Unique classes found: {len(unique_classes)}")
    if len(unique_classes) == 1:
        logger.error("Only one class present in data! Check data preprocessing.")
        return

    # 数据参数（从数据中获取）
    SEQ_LENGTH = X_train.shape[1]  # 时间窗口大小
    NUM_FEATURES = X_train.shape[2]  # 特征数量
    NUM_CLASSES = len(unique_classes)  # 类别数量

    logger.info(
        f"Extracted parameters: SEQ_LENGTH={SEQ_LENGTH}, NUM_FEATURES={NUM_FEATURES}, NUM_CLASSES={NUM_CLASSES}")

    # 设置训练参数
    BATCH_SIZE = 128
    EPOCHS = 50
    LR = 2e-4

    # 设置早停参数
    PATIENCE = 7  # 默认值7，可根据需要调整

    # RNN超参数
    HIDDEN_SIZE = 128  # RNN隐藏层大小，也是嵌入向量维度
    NUM_LAYERS = 2  # RNN层数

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
    model = RNNClassifier(
        input_size=NUM_FEATURES,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        num_classes=NUM_CLASSES
    ).to(device)

    # 计算模型参数量
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model architecture:\n{model}")
    logger.info(f"Trainable parameters: {total_params:,}")

    # 初始化谐波损失函数
    harmonic_loss = HarmonicLoss(
        num_classes=NUM_CLASSES,
        embedding_size=HIDDEN_SIZE,
        n=2
    ).to(device)

    # 使用Adam优化器，同时优化模型和损失函数的参数
    optimizer = optim.Adam([
        {'params': model.parameters(), 'lr': LR},
        {'params': harmonic_loss.parameters(), 'lr': LR }  # 质心学习率略低于模型
    ])

    # 训练模型（使用谐波损失）
    logger.info(f"Starting RNN model training with Harmonic Loss and patience={PATIENCE}...")
    trained_model, trained_loss, history, best_val_acc, best_model_path, best_loss_path, best_epoch, early_stop, early_stop_epoch = train_model(
        model, harmonic_loss, train_loader, val_loader, optimizer,
        device, n_epochs=EPOCHS, patience=PATIENCE
    )

    # 补充的最终模型信息
    actual_epochs = len(history['val_loss'])
    logger.info(f"Best validation accuracy: {best_val_acc:.4f} (at epoch {best_epoch})")

    if early_stop:
        logger.info(f"Training stopped early at epoch {early_stop_epoch} due to no improvement in validation loss")

    # 在测试集上评估最佳模型
    logger.info(f"Evaluating best model (epoch {best_epoch}) on test set...")
    test_loss, test_acc, f1_macro, f1_micro = test_model(
        trained_model, trained_loss, test_loader, device, best_model_path, best_loss_path
    )

    # 可视化训练历史
    visualize_history(history, test_loss, test_acc, f1_macro, f1_micro,
                      best_epoch, early_stop, early_stop_epoch)

    # 创建训练报告（增强版）
    avg_epoch_time = np.mean(history['epoch_times'])
    total_time = np.sum(history['epoch_times'])
    stop_reason = "Early stopping" if early_stop else f"Reached max {EPOCHS} epochs"

    report = (
        f"\n===== RNN Power Prediction Report =====\n"
        f"Training date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Hardware info: {device_info}\n"
        f"Configuration:\n"
        f"  Sequence length: {SEQ_LENGTH}\n"
        f"  Features: {NUM_FEATURES}\n"
        f"  Classes: {NUM_CLASSES}\n"
        f"  Hidden size: {HIDDEN_SIZE}\n"
        f"  Number of layers: {NUM_LAYERS}\n"
        f"  Batch size: {BATCH_SIZE}\n"
        f"  Max epochs: {EPOCHS}\n"
        f"  Actual epochs: {actual_epochs}\n"
        f"  Early stop patience: {PATIENCE}\n"
        f"  Learning rate: {LR}\n"
        f"  Model params: {total_params:,}\n"
        f"Training results:\n"
        f"  Stop reason: {stop_reason}\n"
        f"  Best model epoch: {best_epoch}\n"
        f"  Final train loss: {history['train_loss'][-1]:.4f}\n"
        f"  Final validation loss: {history['val_loss'][-1]:.4f}\n"
        f"  Final train accuracy: {history['train_acc'][-1]:.4f}\n"
        f"  Final validation accuracy: {history['val_acc'][-1]:.4f}\n"
        f"  Best validation accuracy: {best_val_acc:.4f}\n"
        f"Test results:\n"
        f"  Test loss: {test_loss:.4f}\n"
        f"  Test accuracy: {test_acc:.4f}\n"
        f"  F1 Macro: {f1_macro:.4f}\n"
        f"  F1 Micro: {f1_micro:.4f}\n"
        f"Performance:\n"
        f"  Avg. epoch time: {avg_epoch_time:.2f} seconds\n"
        f"  Total training time: {total_time / 60:.2f} minutes\n"
    )

    # 添加早停详细信息（如果发生了）
    if early_stop:
        report += (
            f"  Early stopping occurred at epoch: {early_stop_epoch}\n"
            f"  Stopped after {early_stop_epoch} epochs of {EPOCHS} planned\n"
        )

    report += (
        f"Additional outputs:\n"
        f"  ROC data saved at: models/rnn_hl_roc_data.npz\n"
        f"  Best model saved at: {best_model_path}\n"
        f"  Training history plot: models/rnn_hl_training_history.png\n"
        f"  Training report: models/rnn_hl_training_report.txt\n"
        f"  Training history data: models/rnn_hl_training_history.npy\n"
        f"  Harmonic loss saved at: {best_loss_path}\n"
        f"================================================\n"
    )

    # 记录和打印报告
    logger.info(report)
    print(report)

    # 保存报告到文件
    report_path = 'models/rnn_hl_training_report.txt'
    with open(report_path, 'w') as f:
        f.write(report)
    logger.info(f"Saved training report: {report_path}")

    # 保存训练历史数据
    history_path = 'models/rnn_hl_training_history.npy'
    np.save(history_path, history)
    logger.info(f"Saved training history: {history_path}")


# 运行主程序
if __name__ == "__main__":
    logger.info("===== RNN Training with Harmonic Loss Started =====")
    main()
    logger.info("===== Training and Testing Completed =====")