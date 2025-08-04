def extract_and_format_metrics(file_path, output_path):
    target_labels = ["Train Loss", "Val Loss", "Train Acc", "Val Acc"]
    epoch_metrics = {}

    with open(file_path, 'r', encoding='utf-8') as file:
        current_epoch = None
        metrics = {}

        for line in file:
            if "Epoch" in line and "completed" in line:
                if metrics:
                    epoch_metrics[current_epoch] = metrics
                current_epoch = line.split(' ')[1].split('/')[0]
                metrics = {}

            for label in target_labels:
                if label in line:
                    try:
                        value = line.split(f"{label}: ")[1].split(',')[0].strip()
                        metrics[label] = value
                    except IndexError:
                        continue

    if current_epoch and metrics:
        epoch_metrics[current_epoch] = metrics

    with open(output_path, 'w', encoding='utf-8') as output_file:
        for epoch, metrics in epoch_metrics.items():
            if all(label in metrics for label in target_labels):
                line = f"Train Loss: {metrics['Train Loss']}, Val Loss: {metrics['Val Loss']}\n"
                line += f"Train Acc: {metrics['Train Acc']}, Val Acc: {metrics['Val Acc']}\n"
                output_file.write(line)

    print(f"已提取 {len(epoch_metrics)} 个epoch的指标数据并保存到 {output_path}")


if __name__ == "__main__":
    input_file = "C:/Users/27910/OneDrive/Desktop/数据/TCN_CL0.txt"
    output_file = "C:/Users/27910/OneDrive/Desktop/数据/TCN_CL.txt"

    extract_and_format_metrics(input_file, output_file)
