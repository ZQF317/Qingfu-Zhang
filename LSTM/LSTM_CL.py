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
from sklearn.metrics import f1_score

# 配置日志和模型保存路径
os.makedirs('log', exist_ok=True)
os.makedirs('models', exist_ok=True)

# 日志配置
logging.basicConfig(
    filename='log/lstm_cl_training.log',  # 更新日志文件名
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('PowerPredictionLSTM')

# 确保可重现性
torch.manual_seed(317)
np.random.seed(317)

# 设置matplotlib避免中文警告
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def get_gpu_info():
    if torch.cuda.is_available():
        device = torch.device("cuda")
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
# 3. LSTM模型定义
# =============================
class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout=0.3, bidirectional=False):
        super(LSTMClassifier, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        self.fc = nn.Linear(hidden_size * self.num_directions, num_classes)

        self.dropout = nn.Dropout(dropout)

        self.logger = logging.getLogger('LSTMClassifier')
        self.logger.info(f"Created LSTMClassifier: input_size={input_size}, hidden_size={hidden_size}, "
                         f"num_layers={num_layers}, num_classes={num_classes}, "
                         f"bidirectional={bidirectional}, dropout={dropout}")

    def forward(self, x):
        batch_size = x.size(0)

        h0, c0 = self.init_hidden(batch_size, x.device)

        out, _ = self.lstm(x, (h0, c0))

        out = out[:, -1, :]

        out = self.dropout(out)

        out = self.fc(out)
        return out

    def init_hidden(self, batch_size, device):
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


def train_model(model, train_loader, val_loader, criterion, optimizer,
                device, n_epochs=50, patience=7):
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': [],
        'epoch_times': []
    }

    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_epoch = -1
    early_stop_counter = 0
    early_stop_triggered = False
    best_model_path = "models/lstm_cl_best.pth"

    start_time = time.time()

    for epoch in range(n_epochs):
        epoch_start = time.time()

        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            loss.backward()
            # Gradient clipping - prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            correct_train += (predicted == labels).sum().item()
            total_train += labels.size(0)

            if batch_idx % 100 == 0:
                batch_loss = loss.item()
                batch_acc = (predicted == labels).sum().item() / labels.size(0)
                logger.info(f"Epoch {epoch + 1}/{n_epochs}, Batch {batch_idx}/{len(train_loader)}, "
                            f"Loss: {batch_loss:.4f}, Acc: {batch_acc:.4f}")

        train_loss = running_loss / len(train_loader)
        train_acc = correct_train / total_train
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)

        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                correct_val += (predicted == labels).sum().item()
                total_val += labels.size(0)

        val_loss = val_loss / len(val_loader)
        val_acc = correct_val / total_val
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['epoch_times'].append(time.time() - epoch_start)

        logger.info(f"Epoch {epoch + 1}/{n_epochs} completed in {history['epoch_times'][-1]:.2f}s")
        logger.info(f"  Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        logger.info(f"  Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch + 1
            early_stop_counter = 0

            torch.save({
                'epoch': best_epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, best_model_path)
            logger.info(f"Saved new best LSTM model: {best_model_path}")
        else:
            early_stop_counter += 1
            logger.info(f"No improvement in validation loss for {early_stop_counter}/{patience} epochs")

            # Check early stopping condition
            if early_stop_counter >= patience:
                early_stop_triggered = True
                logger.info(f"Early stopping triggered at epoch {epoch + 1}.")
                break

    total_time = time.time() - start_time
    actual_epochs = epoch + 1
    logger.info(f"Best epoch: {best_epoch}, Validation Accuracy: {best_val_acc:.4f}")
    logger.info(f"Total training time: {total_time / 60:.2f} minutes")

    return model, history, best_val_acc, best_model_path, best_epoch, early_stop_triggered, actual_epochs


def test_model(model, test_loader, criterion, device, model_path=None):
    if model_path:
        logger.info(f"Loading model for testing: {model_path}")
        try:
            state_dict = torch.load(model_path, map_location=device)
            model.load_state_dict(state_dict['model_state_dict'])
        except Exception as e:
            logger.warning(f"Failed to load model: {str(e)}")

    model.eval()
    test_loss = 0.0
    all_labels = []
    all_preds = []
    all_probs = []
    classes = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            test_loss += loss.item()

            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            classes = list(range(probs.shape[1]))

    test_loss /= len(test_loader)
    test_acc = (np.array(all_preds) == np.array(all_labels)).mean()

    f1_macro = f1_score(all_labels, all_preds, average='macro')
    f1_micro = f1_score(all_labels, all_preds, average='micro')

    logger.info(f"Test results: Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}")
    logger.info(f"F1 Macro: {f1_macro:.4f}, F1 Micro: {f1_micro:.4f}")

    roc_data_path = 'models/lstm_cl_roc_data.npz'
    np.savez(roc_data_path,
             true_labels=np.array(all_labels),
             predicted_labels=np.array(all_preds),
             probabilities=np.vstack(all_probs),
             classes=np.array(classes))
    logger.info(f"Saved ROC data with 'cl' identifier: {roc_data_path}")

    return test_loss, test_acc, f1_macro, f1_micro


def visualize_history(history, test_loss, test_acc, f1_macro, f1_micro,
                      best_epoch, early_stop_epoch=None):
    plt.figure(figsize=(16, 12))

    plt.subplot(2, 1, 1)
    epochs = range(1, len(history['train_loss']) + 1)
    plt.plot(epochs, history['train_loss'], 'b-o', label='Training Loss')
    plt.plot(epochs, history['val_loss'], 'r-s', label='Validation Loss')

    plt.scatter(best_epoch, history['val_loss'][best_epoch - 1],
                s=100, c='red', label=f'Best Model (Epoch {best_epoch})')

    if early_stop_epoch:
        plt.scatter(early_stop_epoch, history['val_loss'][early_stop_epoch - 1],
                    s=100, marker='s', c='green', label=f'Early Stop (Epoch {early_stop_epoch})')

    plt.title(f'LSTM Loss Curve (Test Loss: {test_loss:.4f})')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    plt.ylim(bottom=0)

    plt.subplot(2, 1, 2)
    plt.plot(epochs, history['train_acc'], 'b-o', label='Training Accuracy')
    plt.plot(epochs, history['val_acc'], 'r-s', label='Validation Accuracy')

    plt.scatter(best_epoch, history['val_acc'][best_epoch - 1],
                s=100, c='red', label=f'Best Model (Epoch {best_epoch})')

    if early_stop_epoch:
        plt.scatter(early_stop_epoch, history['val_acc'][early_stop_epoch - 1],
                    s=100, marker='s', c='green', label=f'Early Stop (Epoch {early_stop_epoch})')
    plt.figtext(0.5, 0.01,
                f"Test Results: Accuracy={test_acc:.4f}, F1 Macro={f1_macro:.4f}, F1 Micro={f1_micro:.4f}",
                ha="center", fontsize=11,
                bbox={"facecolor": "orange", "alpha": 0.2, "pad": 5})

    plt.title(f'LSTM Accuracy Curve (Test Accuracy: {test_acc:.4f})')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    plt.ylim(0, 1)
    plt.tight_layout()

    plot_path = 'models/lstm_cl_training_history.png'
    plt.savefig(plot_path, dpi=300)
    logger.info(f"Saved LSTM training history plot: {plot_path}")
    plt.close()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_info = get_gpu_info()
    logger.info(f"Hardware Info: {device_info}")
    print(f"Hardware Info: {device_info}")

    X_train, y_train, X_val, y_val, X_test, y_test = load_parquet_data()
    SEQ_LENGTH = X_train.shape[1]
    NUM_FEATURES = X_train.shape[2]
    NUM_CLASSES = len(np.unique(y_train))

    BATCH_SIZE = 128
    MAX_EPOCHS = 50
    PATIENCE = 7
    LR = 2e-4

    HIDDEN_SIZE = 128
    NUM_LAYERS = 2
    DROPOUT = 0.3
    BIDIRECTIONAL = False

    train_dataset = ParquetPowerDataset(X_train, y_train)
    val_dataset = ParquetPowerDataset(X_val, y_val)
    test_dataset = ParquetPowerDataset(X_test, y_test)

    train_loader = data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = data.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = LSTMClassifier(
        input_size=NUM_FEATURES,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
        bidirectional=BIDIRECTIONAL
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"LSTM model architecture:\n{model}")
    logger.info(f"Trainable parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(model.parameters(), lr=LR)

    trained_model, history, best_val_acc, best_model_path, best_epoch, early_stop, actual_epochs = train_model(
        model, train_loader, val_loader, criterion, optimizer,
        device, n_epochs=MAX_EPOCHS, patience=PATIENCE
    )

    test_loss, test_acc, f1_macro, f1_micro = test_model(
        trained_model, test_loader, criterion, device, best_model_path
    )

    visualize_history(
        history, test_loss, test_acc, f1_macro, f1_micro,
        best_epoch, actual_epochs if early_stop else None
    )

    avg_epoch_time = np.mean(history['epoch_times'])
    total_time = sum(history['epoch_times'])
    stop_reason = "Early stopping" if early_stop else f"Completed {MAX_EPOCHS} epochs"

    report = (
        f"\n===== LSTM Classification (cl) Report =====\n"
        f"Training date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Hardware: {device_info}\n"
        f"Configuration:\n"
        f"  Sequence length: {SEQ_LENGTH}\n"
        f"  Features: {NUM_FEATURES}\n"
        f"  Classes: {NUM_CLASSES}\n"
        f"  Hidden size: {HIDDEN_SIZE}\n"
        f"  Layers: {NUM_LAYERS}\n"
        f"  Bidirectional: {BIDIRECTIONAL}\n"
        f"  Dropout: {DROPOUT}\n"
        f"  Batch size: {BATCH_SIZE}\n"
        f"  Max epochs: {MAX_EPOCHS}\n"
        f"  Patience: {PATIENCE}\n"
        f"  Learning rate: {LR}\n"
        f"  Model params: {total_params:,}\n"
        f"Training Results:\n"
        f"  Stop reason: {stop_reason}\n"
        f"  Best epoch: {best_epoch}\n"
        f"  Actual epochs: {actual_epochs}\n"
        f"  Best validation accuracy: {best_val_acc:.4f}\n"
        f"Test Results:\n"
        f"  Test loss: {test_loss:.4f}\n"
        f"  Test accuracy: {test_acc:.4f}\n"
        f"  F1 Macro: {f1_macro:.4f}\n"
        f"  F1 Micro: {f1_micro:.4f}\n"
        f"Performance:\n"
        f"  Avg. epoch time: {avg_epoch_time:.2f} seconds\n"
        f"  Total training time: {total_time / 60:.2f} minutes\n"
        f"Outputs:\n"
        f"  ROC data saved at: models/lstm_cl_roc_data.npz\n"
        f"  Best model saved at: models/lstm_cl_best.pth\n"
        f"=============================================\n"
        )

    logger.info(report)
    print(report)
    report_path = 'models/lstm_cl_training_report.txt'
    with open(report_path, 'w') as f:
        f.write(report)
    logger.info(f"Saved training report: {report_path}")

    history_path = 'models/lstm_cl_training_history.npy'
    np.save(history_path, history)
    logger.info(f"Saved training history: {history_path}")


if __name__ == "__main__":
    main()