import torch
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


os.makedirs('log', exist_ok=True)
os.makedirs('models', exist_ok=True)


logging.basicConfig(
    filename='log/cnn_hl_training.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('PowerPredictionCNN')

torch.manual_seed(317)
np.random.seed(317)


plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False



def load_parquet_data():
    logger.info("Loading preprocessed data from parquet files...")

    train_table = pq.read_table("../data/processed_data/train_dataset.parquet")
    train_df = train_table.to_pandas()

    X_train = np.array([
        np.array(x, dtype=np.float32).reshape(shape)
        for x, shape in zip(train_df['features_flat'], train_df['original_shape'])
    ])
    y_train = train_df['target'].values.astype(np.int64)

    val_table = pq.read_table("../data/processed_data/val_dataset.parquet")
    val_df = val_table.to_pandas()
    X_val = np.array([
        np.array(x, dtype=np.float32).reshape(shape)
        for x, shape in zip(val_df['features_flat'], val_df['original_shape'])
    ])
    y_val = val_df['target'].values.astype(np.int64)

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



class ParquetPowerDataset(data.Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        sequence = self.X[idx]
        sequence = sequence.permute(1, 0)
        return sequence, self.y[idx]



class HarmonicLoss(nn.Module):
    def __init__(self, num_classes, feature_dim, n=2):
        super().__init__()
        self.n = n
        self.centroids = nn.Parameter(torch.randn(num_classes, feature_dim))

    def forward(self, features, targets):
        distances = torch.cdist(features, self.centroids, p=2)

        distances = distances + 1e-8

        inv_dist = 1.0 / torch.pow(distances, self.n)
        probs = inv_dist / inv_dist.sum(dim=1, keepdim=True)

        target_probs = probs[torch.arange(len(targets)), targets]
        return -torch.log(target_probs).mean()

    def predict(self, features):
        with torch.no_grad():
            distances = torch.cdist(features, self.centroids, p=2)
            return torch.argmin(distances, dim=1)

    def predict_proba(self, features):
        with torch.no_grad():
            distances = torch.cdist(features, self.centroids, p=2)
            distances = distances + 1e-8
            inv_dist = 1.0 / torch.pow(distances, self.n)
            return inv_dist / inv_dist.sum(dim=1, keepdim=True)


class CNNFeatureExtractor(nn.Module):
    def __init__(self, input_features, seq_length, feature_dim=128):
        super(CNNFeatureExtractor, self).__init__()
        self.seq_length = seq_length

        self.conv1 = nn.Conv1d(in_channels=input_features, out_channels=32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2)

        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

        self.feature_dim = self._calc_flattened_size(input_features, seq_length, feature_dim)

        self.fc1 = nn.Linear(self.feature_dim, feature_dim)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.4)

    def _calc_flattened_size(self, input_features, seq_length, feature_dim):
        x = torch.zeros(1, input_features, seq_length)
        x = self.conv1(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.pool(x)
        return x.numel() // x.shape[0]

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)

        x = self.relu(self.conv2(x))


        x = self.pool(x)

        x = x.view(x.size(0), -1)

        x = self.dropout(self.relu(self.fc1(x)))

        return x


def train_model(model, loss_module, train_loader, val_loader, optimizer,
                device, n_epochs=30, patience=7):
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': [],
        'epoch_times': []
    }

    best_val_acc = 0.0
    best_model_path = None
    best_val_loss = float('inf')
    patience_counter = 0
    stopped_early = False
    stop_epoch = None
    best_epoch = 0

    start_time = time.time()

    for epoch in range(n_epochs):
        epoch_start = time.time()

        model.train()
        loss_module.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            features = model(inputs)

            loss = loss_module(features, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()

            with torch.no_grad():
                predicted = loss_module.predict(features)
            correct_train += (predicted == labels).sum().item()
            total_train += labels.size(0)

            if batch_idx % 100 == 0:
                batch_loss = loss.item()
                batch_acc = (predicted == labels).sum().item() / labels.size(0)
                logger.info(f"Epoch {epoch + 1}/{n_epochs}, Batch {batch_idx}/{len(train_loader)}, "
                            f"Loss: {batch_loss:.4f}, Acc: {batch_acc:.4f}")

        train_loss = running_loss / len(train_loader)
        train_acc = correct_train / total_train


        model.eval()
        loss_module.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)


                features = model(inputs)

                loss = loss_module(features, labels)
                val_loss += loss.item()

                predicted = loss_module.predict(features)
                correct_val += (predicted == labels).sum().item()
                total_val += labels.size(0)

        val_loss = val_loss / len(val_loader)
        val_acc = correct_val / total_val

        epoch_time = time.time() - epoch_start
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['epoch_times'].append(epoch_time)

        logger.info(f"Epoch {epoch + 1}/{n_epochs} completed in {epoch_time:.2f} seconds")
        logger.info(f"  Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        logger.info(f"  Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch + 1

                if best_model_path and os.path.exists(best_model_path):
                    os.remove(best_model_path)

                model_path = f'models/power_cnn_hl_best.pth'
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'loss_module_state_dict': loss_module.state_dict(),
                    'val_loss': val_loss,
                    'val_acc': val_acc,
                }, model_path)
                best_model_path = model_path
                logger.info(f"Saved best model with harmonic loss: {model_path}")
        else:
            patience_counter += 1
            logger.info(f"No improvement in validation loss for {patience_counter} epochs")

            if patience_counter >= patience:
                stopped_early = True
                stop_epoch = epoch + 1
                logger.info(f"Early stopping triggered at epoch {stop_epoch}")
                break

    total_time = time.time() - start_time
    logger.info(f"Training complete! Total time: {total_time / 60:.2f} minutes")

    early_stop_info = {
        'stopped_early': stopped_early,
        'stop_epoch': stop_epoch,
        'patience_used': patience_counter,
        'best_epoch': best_epoch,
        'best_model_path': best_model_path
    }

    return model, loss_module, history, best_val_acc, best_model_path, early_stop_info


def test_model(model, loss_module, test_loader, device, model_path=None):
    if model_path:
        logger.info(f"Loading model for testing: {model_path}")
        try:
            state_dict = torch.load(model_path, map_location=device)
            model.load_state_dict(state_dict['model_state_dict'])
            loss_module.load_state_dict(state_dict['loss_module_state_dict'])
            logger.info(f"Loaded model from epoch {state_dict['epoch']}, val_acc: {state_dict['val_acc']:.4f}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return 0, 0, 0, 0

    model.eval()
    loss_module.eval()
    test_loss = 0.0
    correct_test = 0
    total_test = 0

    all_labels = []
    all_preds = []
    all_probs = []

    test_start = time.time()

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            features = model(inputs)
            loss = loss_module(features, labels)
            test_loss += loss.item()

            predicted = loss_module.predict(features)

            probs = loss_module.predict_proba(features)

            correct_test += (predicted == labels).sum().item()
            total_test += labels.size(0)

            all_labels.append(labels.cpu().numpy())
            all_preds.append(predicted.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)
    all_probs = np.vstack(all_probs)


    f1_macro = f1_score(all_labels, all_preds, average='macro')
    f1_micro = f1_score(all_labels, all_preds, average='micro')


    test_loss /= len(test_loader)
    test_acc = correct_test / total_test
    test_time = time.time() - test_start

    logger.info(f"Testing complete! Time: {test_time:.2f} seconds")
    logger.info(f"Test results: Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}")
    logger.info(f"F1 Macro: {f1_macro:.4f}, F1 Micro: {f1_micro:.4f}")


    roc_data_path = 'models/hl_roc_data.npz'
    np.savez(roc_data_path,
             true_labels=all_labels,
             probabilities=all_probs,
             predicted_labels=all_preds)
    logger.info(f"Saved ROC data to {roc_data_path}")

    return test_loss, test_acc, f1_macro, f1_micro


def visualize_history(history, test_loss, test_acc, f1_macro, f1_micro, stopped_early=None, best_epoch=None):
    plt.figure(figsize=(16, 12))

    plt.subplot(2, 1, 1)
    plt.plot(history['train_loss'], label='Training Loss', marker='o')
    plt.plot(history['val_loss'], label='Validation Loss', marker='o')

    if best_epoch and best_epoch <= len(history['val_loss']):
        best_idx = best_epoch - 1
        plt.scatter(best_idx, history['val_loss'][best_idx],
                    color='red', zorder=5, label=f'Best Model (Epoch {best_epoch})',
                    s=100)

    if stopped_early and history['val_loss']:
        plt.scatter(len(history['val_loss']) - 1, history['val_loss'][-1],
                    color='green', zorder=5, label=f'Early Stopping (Epoch {len(history["val_loss"])})',
                    s=100, marker='s')

    plt.title(f'Model Loss Curve (Test Loss: {test_loss:.4f})')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    plt.ylim(bottom=0)

    plt.subplot(2, 1, 2)
    plt.plot(history['train_acc'], label='Training Accuracy', marker='o')
    plt.plot(history['val_acc'], label='Validation Accuracy', marker='o')

    if best_epoch and best_epoch <= len(history['val_acc']):
        best_idx = best_epoch - 1
        plt.scatter(best_idx, history['val_acc'][best_idx],
                    color='red', zorder=5, label=f'Best Model (Epoch {best_epoch})',
                    s=100)

    if stopped_early and history['val_acc']:
        plt.scatter(len(history['val_acc']) - 1, history['val_acc'][-1],
                    color='green', zorder=5, label=f'Early Stopping (Epoch {len(history["val_acc"])})',
                    s=100, marker='s')

    plt.figtext(0.5, 0.01,
                f"Test Results: Accuracy={test_acc:.4f}, F1 Macro={f1_macro:.4f}, F1 Micro={f1_micro:.4f}",
                ha="center", fontsize=10,
                bbox={"facecolor": "orange", "alpha": 0.2, "pad": 5})

    plt.title(f'Model Accuracy Curve (Test Accuracy: {test_acc:.4f})')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    plt.ylim(0, 1)

    plt.tight_layout()

    plot_path = 'models/cnn_hl_training_history.png'
    plt.savefig(plot_path, dpi=300)
    logger.info(f"Saved training history plot: {plot_path}")
    plt.close()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_info = f"{torch.cuda.get_device_name(0)}" if device.type == 'cuda' else "CPU"
    logger.info(f"Using device: {device.type}, {device_info}")
    if device.type == 'cuda':
        logger.info(f"CUDA version: {torch.version.cuda}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.2f} GB")

    X_train, y_train, X_val, y_val, X_test, y_test = load_parquet_data()

    SEQ_LENGTH = X_train.shape[1]
    NUM_FEATURES = X_train.shape[2]
    NUM_CLASSES = len(np.unique(y_train))
    FEATURE_DIM = 128

    logger.info(
        f"Extracted parameters: SEQ_LENGTH={SEQ_LENGTH}, NUM_FEATURES={NUM_FEATURES}, "
        f"NUM_CLASSES={NUM_CLASSES}, FEATURE_DIM={FEATURE_DIM}"
    )

    BATCH_SIZE = 128
    EPOCHS = 50
    PATIENCE = 7
    LR = 2e-4
    HARMONIC_EXPONENT = 2

    logger.info("Creating datasets...")
    train_dataset = ParquetPowerDataset(X_train, y_train)
    val_dataset = ParquetPowerDataset(X_val, y_val)
    test_dataset = ParquetPowerDataset(X_test, y_test)

    train_loader = data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = data.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Validation batches: {len(val_loader)}")
    logger.info(f"Test batches: {len(test_loader)}")

    model = CNNFeatureExtractor(
        input_features=NUM_FEATURES,
        seq_length=SEQ_LENGTH,
        feature_dim=FEATURE_DIM
    ).to(device)

    loss_module = HarmonicLoss(
        num_classes=NUM_CLASSES,
        feature_dim=FEATURE_DIM,
        n=HARMONIC_EXPONENT
    ).to(device)

    model_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    loss_params = sum(p.numel() for p in loss_module.parameters() if p.requires_grad)
    total_params = model_params + loss_params

    logger.info(f"Model architecture:\n{model}")
    logger.info(f"Harmonic Loss architecture:\n{loss_module}")
    logger.info(f"Trainable parameters: Model {model_params:,}, Loss Module {loss_params:,}, Total {total_params:,}")

    optimizer = optim.Adam(
        list(model.parameters()) + list(loss_module.parameters()),
        lr=LR
    )

    logger.info("Starting model training with Harmonic Loss and early stopping...")
    _, _, history, best_val_acc, best_model_path, early_stop_info = train_model(
        model,
        loss_module,
        train_loader,
        val_loader,
        optimizer,
        device,
        n_epochs=EPOCHS,
        patience=PATIENCE
    )

    stopped_early = early_stop_info['stopped_early']
    stop_epoch = early_stop_info['stop_epoch']
    patience_used = early_stop_info['patience_used']
    best_epoch = early_stop_info['best_epoch']

    if stopped_early:
        logger.info(f"Training stopped early at epoch {stop_epoch} (after {patience_used} epochs without improvement)")
    else:
        logger.info(f"Training completed all {EPOCHS} epochs without early stopping")

    logger.info(f"Best validation accuracy: {best_val_acc:.4f} (achieved at epoch {best_epoch})")
    logger.info(f"Best model saved at: {best_model_path}")

    logger.info("Evaluating best model on test set with Harmonic Loss...")
    test_loss, test_acc, f1_macro, f1_micro = test_model(
        model,
        loss_module,
        test_loader,
        device,
        best_model_path
    )

    visualize_history(history, test_loss, test_acc, f1_macro, f1_micro, stopped_early, best_epoch)

    actual_epochs = len(history['train_loss'])
    avg_epoch_time = np.mean(history['epoch_times']) if history['epoch_times'] else 0
    total_time = np.sum(history['epoch_times']) if history['epoch_times'] else 0

    report = (
        f"\n===== CNN Power Prediction with Harmonic Loss =====\n"
        f"Training date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Device: {device_info}\n"
        f"Configuration:\n"
        f"  Sequence length: {SEQ_LENGTH}\n"
        f"  Features: {NUM_FEATURES}\n"
        f"  Classes: {NUM_CLASSES}\n"
        f"  Feature dimension: {FEATURE_DIM}\n"
        f"  Batch size: {BATCH_SIZE}\n"
        f"  Max epochs: {EPOCHS}\n"
        f"  Patience: {PATIENCE}\n"
        f"  Learning rate: {LR}\n"
        f"  Harmonic exponent (n): {HARMONIC_EXPONENT}\n"
        f"  Model params: {model_params:,}\n"
        f"  Loss module params: {loss_params:,}\n"
        f"Training results:\n"
        f"  Completed epochs: {actual_epochs}\n"
    )

    if stopped_early:
        report += (
            f"  TRAINING STOPPED EARLY at epoch {stop_epoch}\n"
            f"  Best model achieved at epoch {best_epoch}\n"
            f"  Epochs without improvement: {patience_used}\n"
        )
    else:
        report += "  Training completed all epochs without early stopping\n"

    report += (
        f"  Final train loss: {history['train_loss'][-1]:.4f}\n"
        f"  Final validation loss: {history['val_loss'][-1]:.4f}\n"
        f"  Final train accuracy: {history['train_acc'][-1]:.4f}\n"
        f"  Final validation accuracy: {history['val_acc'][-1]:.4f}\n"
        f"  Best validation accuracy: {best_val_acc:.4f} (achieved at epoch {best_epoch})\n"
        f"Test results:\n"
        f"  Test loss: {test_loss:.4f}\n"
        f"  Test accuracy: {test_acc:.4f}\n"
        f"  F1 Macro: {f1_macro:.4f}\n"
        f"  F1 Micro: {f1_micro:.4f}\n"
        f"Performance:\n"
        f"  Avg. epoch time: {avg_epoch_time:.2f} seconds\n"
        f"  Total training time: {total_time / 60:.2f} minutes\n"
        f"Additional outputs:\n"
        f"  ROC data saved at: models/roc_data.npz\n"
        f"  Best model saved at: {best_model_path}\n"
        f"===================================================\n"
    )

    logger.info(report)
    print(report)

    report_path = 'models/cnn_hl_training_report.txt'
    with open(report_path, 'w') as f:
        f.write(report)
    logger.info(f"Saved training report: {report_path}")

    history_path = 'models/cnn_hl_training_history.npy'
    np.save(history_path, history)
    logger.info(f"Saved training history: {history_path}")


if __name__ == "__main__":
    main()