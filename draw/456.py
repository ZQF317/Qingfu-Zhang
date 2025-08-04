import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from matplotlib.lines import Line2D

# 设置全局样式（无网格纯白背景）
sns.set_style("white")
plt.rcParams.update({
    'font.family': 'Arial',  # 使用通用字体避免乱码
    'font.size': 10,
    'axes.titlesize': 10,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.linewidth': 0.8,
    'axes.edgecolor': '#444444'
})


def plot_cev_comparison(data_dict, save_path="cev_comparison.png"):
    fig = plt.figure(figsize=(14, 4.7), constrained_layout=False)

    gs = gridspec.GridSpec(
        1, 6, figure=fig,
        width_ratios=[1] * 6,
        wspace=0.0,
        left=0.05,
        right=0.95,
        top=0.80,
        bottom=0.25
    )

    tasks = ['CNN', 'RNN', 'LSTM', 'LSTM-KAN', 'TCN', 'TCN-KAN']

    model_settings = {
        'Cross Entropy(train)': {'color': '#D62F2B', 'linestyle': '-'},  # 红色实线
        'Cross Entropy(val)': {'color': '#D62F2B', 'linestyle': '--'},  # 红色虚线
        'Harmonic(train)': {'color': '#2B5BD6', 'linestyle': '-'},  # 蓝色实线
        'Harmonic(val)': {'color': '#2B5BD6', 'linestyle': '--'}  # 蓝色虚线
    }

    for i, task in enumerate(tasks):
        ax = fig.add_subplot(gs[0, i])
        ax.set_box_aspect(1)

        task_data = data_dict[task]

        for model_name, settings in model_settings.items():
            if model_name in task_data:
                y_values = task_data[model_name]
                x_values = np.arange(len(y_values))

                ax.plot(
                    x_values,
                    y_values,
                    color=settings['color'],
                    linewidth=1.0,
                    linestyle=settings['linestyle'],
                    alpha=0.9
                )

        max_epochs = max(len(data) for data in task_data.values())
        ax.set_xlim(0, max_epochs - 1)
        ax.set_ylim(0.7, 1.0)

        ax.yaxis.set_major_locator(plt.MultipleLocator(0.05))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.01))
        ax.set_yticks([0.6,0.65,0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0])

        x_ticks = np.arange(0, max_epochs, 5)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([f"{int(x)}" for x in x_ticks], rotation=45)  # 旋转45度避免重叠

        ax.set_title(task, fontsize=10, pad=10, fontweight='bold')
        ax.grid(False)

        if i > 0:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Accuracy Curve", fontsize=10, labelpad=12)
            ax.yaxis.set_tick_params(labelsize=8)

        ax.xaxis.set_tick_params(labelsize=8)

    fig.text(0.5, 0.17, "Training Epoch", ha='center', fontsize=10)
    fig.text(0.01, 0.92, "(b)", fontsize=12, fontweight='bold', ha='left')

    box_y = 0.92
    box_y2 = 0.88
    center_x = 0.40

    line_width = 2.0
    legend_line_length = 0.03
    text_spacing = 0.15

    loss_x = center_x - text_spacing / 2
    harmonic_x = center_x + text_spacing / 2

    text_offset = 0.025

    fig.add_artist(Line2D(
        [loss_x - 0.030, loss_x - 0.030 + legend_line_length],
        [box_y, box_y],
        color='#D62F2B', linestyle='-', linewidth=line_width,
        transform=fig.transFigure
    ))
    fig.text(
        loss_x - 0.030 + legend_line_length + 0.005,
        box_y,
        "Cross Entropy(train)",
        fontsize=10, fontweight='bold', color='black',
        ha='left', va='center'
    )

    fig.add_artist(Line2D(
        [harmonic_x - 0.030, harmonic_x - 0.030 + legend_line_length],
        [box_y, box_y],
        color='#2B5BD6', linestyle='-', linewidth=line_width,
        transform=fig.transFigure
    ))
    fig.text(
        harmonic_x - 0.030 + legend_line_length + 0.005,
        box_y,
        "Harmonic(train)",
        fontsize=10, fontweight='bold', color='black',
        ha='left', va='center'
    )

    fig.add_artist(Line2D(
        [loss_x - 0.030, loss_x - 0.030 + legend_line_length],
        [box_y2, box_y2],
        color='#D62F2B', linestyle='--', linewidth=line_width,
        transform=fig.transFigure
    ))
    fig.text(
        loss_x - 0.030 + legend_line_length + 0.005,
        box_y2,
        "Cross Entropy(val)",
        fontsize=10, fontweight='bold', color='black',
        ha='left', va='center'
    )

    fig.add_artist(Line2D(
        [harmonic_x - 0.030, harmonic_x - 0.030 + legend_line_length],
        [box_y2, box_y2],
        color='#2B5BD6', linestyle='--', linewidth=line_width,
        transform=fig.transFigure
    ))
    fig.text(
        harmonic_x - 0.030 + legend_line_length + 0.005,
        box_y2,
        "Harmonic(val)",
        fontsize=10, fontweight='bold', color='black',
        ha='left', va='center'
    )

    plt.savefig(save_path, bbox_inches='tight')
    print(f"图表已保存至: {save_path}")
    plt.close()

def generate_6task_data():
    return {
        'CNN': {
            'Cross Entropy(train)': np.array(
                [0.7152, 0.8144, 0.8376, 0.8498, 0.8586, 0.8645, 0.8687, 0.8719, 0.8733, 0.8757, 0.8777, 0.8791, 0.8803, 0.8821, 0.8832, 0.8844, 0.8851, 0.8861, 0.8866, 0.8875, 0.8889, 0.8892, 0.8906, 0.8906, 0.8915, 0.892, 0.8926, 0.8939, 0.8935, 0.8937, 0.8952, 0.8947]),
            'Cross Entropy(val)': np.array(
                [0.6879, 0.7489, 0.7987, 0.8001, 0.8065, 0.8181, 0.8146, 0.8081, 0.8248, 0.8247, 0.816, 0.8162, 0.8271, 0.8292, 0.8039, 0.8277, 0.817, 0.829, 0.8256, 0.8332, 0.82, 0.8374, 0.8319, 0.8352, 0.8363, 0.8247, 0.8063, 0.8361, 0.8073, 0.8188, 0.8177, 0.8262]),
            'Harmonic(train)': np.array(
                [0.6841, 0.7955, 0.8244, 0.8434, 0.8553, 0.8616, 0.8654, 0.8686, 0.8703, 0.8724, 0.8744, 0.8759, 0.8769, 0.8781, 0.8791, 0.8801, 0.8816, 0.8819, 0.8829, 0.8831, 0.8842, 0.8843, 0.8857, 0.8863, 0.8865, 0.8873, 0.8878, 0.8881, 0.889, 0.8888, 0.8898, 0.8902, 0.8905]),
            'Harmonic(val)': np.array(
                [0.6433, 0.7092, 0.7674, 0.7745, 0.795, 0.8166, 0.809, 0.8248, 0.8235, 0.8289, 0.821, 0.8281, 0.8223, 0.8343, 0.8363, 0.8375, 0.8328, 0.835, 0.8355, 0.8429, 0.8429, 0.8357, 0.8275, 0.8349, 0.84, 0.8438, 0.8247, 0.8424, 0.8368, 0.8263, 0.8375, 0.832, 0.8292])
        },
        'RNN': {
            'Cross Entropy(train)': np.array(
                [0.7622, 0.8318, 0.8558, 0.8652, 0.8713, 0.8749, 0.8769, 0.8803, 0.8824, 0.8851, 0.8871, 0.8877, 0.89, 0.8904, 0.8923, 0.8938, 0.895, 0.8962, 0.8965, 0.898, 0.8987, 0.8997, 0.9005, 0.9016, 0.9021, 0.9026, 0.9028, 0.9034, 0.9051, 0.9056, 0.9058, 0.9067, 0.9071, 0.9078, 0.9084]),
            'Cross Entropy(val)': np.array(
                [0.7435, 0.7307, 0.8106, 0.8135, 0.8251, 0.7821, 0.8058, 0.7924, 0.7799, 0.8225, 0.8307, 0.824, 0.8086, 0.8374, 0.7772, 0.8187, 0.8132, 0.8344, 0.8292, 0.8412, 0.8496, 0.8331, 0.8084, 0.8353, 0.8404, 0.8211, 0.8272, 0.8478, 0.8307, 0.844, 0.8278, 0.8348, 0.8405, 0.849, 0.8393]),
            'Harmonic(train)': np.array(
                [0.7907, 0.8439, 0.857, 0.8628, 0.8658, 0.8676, 0.8691, 0.8703, 0.8716, 0.873, 0.8748, 0.8752, 0.8756, 0.877, 0.877, 0.8782, 0.8792, 0.8792, 0.8806, 0.8808, 0.881, 0.8818, 0.8829, 0.8829, 0.8836, 0.8838, 0.8832, 0.884, 0.8845, 0.8851, 0.8852, 0.8855]),
            'Harmonic(val)': np.array(
                [0.7664, 0.7799, 0.8061, 0.8216, 0.8139, 0.8117, 0.8097, 0.7831, 0.8241, 0.8092, 0.8127, 0.829, 0.8261, 0.8191, 0.838, 0.8205, 0.8365, 0.8274, 0.8344, 0.7977, 0.8337, 0.8253, 0.8046, 0.8285, 0.8491, 0.8057, 0.8229, 0.8226, 0.8162, 0.7953, 0.8234, 0.8092])
        },
        'LSTM': {
            'Cross Entropy(train)': np.array(
                [0.7237, 0.8123, 0.8394, 0.8548, 0.8636, 0.8681, 0.8706, 0.8748, 0.8767, 0.8796, 0.8819, 0.8828, 0.886, 0.8864, 0.8889, 0.8894, 0.8909, 0.8915, 0.8927, 0.8939, 0.895, 0.8953, 0.8969, 0.8975, 0.8981, 0.8988, 0.8994, 0.9005]),
            'Cross Entropy(val)': np.array(
                [0.75, 0.7445, 0.7904, 0.7814, 0.7791, 0.8219, 0.8093, 0.7979, 0.8098, 0.8294, 0.834, 0.8153, 0.8094, 0.8124, 0.8193, 0.8446, 0.8309, 0.8267, 0.8359, 0.8323, 0.849, 0.831, 0.8421, 0.8367, 0.8417, 0.8404, 0.8334, 0.8267]),
            'Harmonic(train)': np.array(
                [0.7665, 0.8378, 0.8537, 0.863, 0.8689, 0.8726, 0.8749, 0.8773, 0.8798, 0.8809, 0.8832, 0.8843, 0.8854, 0.8869, 0.8879, 0.8881, 0.8901, 0.8907, 0.8919]),
            'Harmonic(val)': np.array(
                [0.776, 0.7999, 0.7944, 0.8334, 0.8382, 0.817, 0.8447, 0.838, 0.8486, 0.8383, 0.8454, 0.8549, 0.8376, 0.8439, 0.8473, 0.8488, 0.8261, 0.8283, 0.851])
        },
        'LSTM-KAN': {
            'Cross Entropy(train)': np.array(
                [0.7236, 0.8328, 0.8541, 0.8615, 0.8682, 0.8723, 0.8756, 0.8777, 0.8801, 0.8811, 0.8841, 0.8858, 0.8864, 0.8877, 0.89, 0.8913, 0.892, 0.8929, 0.8942, 0.8958, 0.896, 0.8977, 0.8983, 0.8982, 0.8995, 0.8999, 0.9012, 0.9016]),
            'Cross Entropy(val)': np.array(
                [0.7422, 0.6991, 0.8119, 0.8129, 0.8101, 0.8333, 0.8228, 0.7885, 0.8469, 0.8363, 0.8153, 0.8413, 0.8264, 0.8392, 0.8419, 0.8446, 0.8464, 0.8061, 0.8432, 0.8118, 0.8504, 0.8196, 0.8335, 0.8366, 0.8356, 0.807, 0.8317, 0.8246]),
            'Harmonic(train)': np.array(
                [0.7476, 0.8343, 0.8507, 0.8605, 0.8665, 0.8707, 0.8736, 0.8768, 0.8782, 0.8798, 0.8817, 0.8827, 0.8837, 0.8845, 0.886, 0.8868, 0.8879, 0.8882, 0.8889, 0.8902, 0.8906, 0.892, 0.8917, 0.8928, 0.8941, 0.8935, 0.8945, 0.8946, 0.8964, 0.8952, 0.8964, 0.898]),
            'Harmonic(val)': np.array(
                [0.7501, 0.8039, 0.8202, 0.8054, 0.8104, 0.8229, 0.7857, 0.8313, 0.8023, 0.8469, 0.8502, 0.835, 0.7916, 0.8388, 0.8314, 0.8501, 0.8334, 0.8456, 0.8403, 0.843, 0.8325, 0.8436, 0.8318, 0.8544, 0.8563, 0.851, 0.8413, 0.8527, 0.836, 0.8355, 0.8366, 0.8483])
        },
        'TCN': {
            'Cross Entropy(train)': np.array(
                [0.6998, 0.794, 0.8232, 0.8374, 0.849, 0.8555, 0.8634, 0.8659, 0.8708, 0.8735, 0.8772, 0.8795, 0.8808, 0.883, 0.8852, 0.8867, 0.8883, 0.8896, 0.8904, 0.8919, 0.8934, 0.8943, 0.895, 0.896, 0.8967, 0.8973, 0.8985]),
            'Cross Entropy(val)': np.array(
                [0.7075, 0.763, 0.7807, 0.795, 0.7896, 0.8153, 0.8149, 0.806, 0.8317, 0.791, 0.8395, 0.8056, 0.8136, 0.8143, 0.8255, 0.8443, 0.8437, 0.829, 0.8023, 0.8486, 0.8409, 0.8378, 0.8263, 0.8036, 0.8226, 0.8436, 0.8108]),
            'Harmonic(train)': np.array(
                [0.7211, 0.8153, 0.8381, 0.854, 0.8631, 0.8704, 0.8758, 0.8787, 0.8824, 0.8853, 0.8871, 0.8889, 0.8904, 0.8923, 0.8933, 0.8955, 0.8964, 0.8966, 0.8984, 0.8994, 0.9001, 0.9018, 0.9016, 0.9027, 0.9034, 0.9037, 0.9045, 0.9054, 0.9055, 0.9069, 0.9074, 0.9084, 0.9087, 0.9091, 0.9096]),
            'Harmonic(val)': np.array(
                [0.7474, 0.7948, 0.7817, 0.8181, 0.8314, 0.8238, 0.8391, 0.8488, 0.8487, 0.8251, 0.8153, 0.8309, 0.8489, 0.8495, 0.8225, 0.8442, 0.8136, 0.837, 0.853, 0.8393, 0.8525, 0.849, 0.8479, 0.8462, 0.8362, 0.8297, 0.8526, 0.8579, 0.8379, 0.8298, 0.8589, 0.8523, 0.8398, 0.8284, 0.8519])
        },
        'TCN-KAN': {
            'Cross Entropy(train)': np.array(
                [0.6707, 0.791, 0.8163, 0.8282, 0.8373, 0.8439, 0.8505, 0.8557, 0.8567, 0.863, 0.8645, 0.8668, 0.8697, 0.8724, 0.8733, 0.875, 0.8774, 0.8779, 0.8794, 0.8812, 0.8824, 0.8825, 0.8841, 0.8851, 0.8856, 0.8881, 0.8875, 0.8891, 0.8891, 0.8894, 0.8911, 0.8912, 0.891, 0.8923, 0.8932, 0.894]),
            'Cross Entropy(val)': np.array(
                [0.6868, 0.7664, 0.7839, 0.7927, 0.8011, 0.7877, 0.8137, 0.8173, 0.8077, 0.8194, 0.8193, 0.8002, 0.806, 0.8133, 0.8318, 0.8151, 0.8159, 0.8316, 0.8124, 0.8037, 0.8342, 0.8305, 0.8371, 0.8409, 0.8211, 0.8357, 0.8249, 0.8284, 0.8398, 0.8079, 0.8239, 0.8225, 0.821, 0.8382, 0.8312, 0.8328]),
            'Harmonic(train)': np.array(
                [0.6723, 0.791, 0.8211, 0.8352, 0.8427, 0.8499, 0.854, 0.8599, 0.8659, 0.8695, 0.8722, 0.8755, 0.8776, 0.8789, 0.8812, 0.8831, 0.8842, 0.8852, 0.887, 0.8879, 0.8895, 0.8899, 0.8907, 0.8928, 0.8924, 0.8937, 0.8946, 0.8954, 0.8962, 0.8963, 0.8972, 0.8981, 0.8987, 0.8994, 0.8989]),
            'Harmonic(val)': np.array(
                [0.7216, 0.7736, 0.7879, 0.8042, 0.7894, 0.7898, 0.8222, 0.8242, 0.8173, 0.8043, 0.8046, 0.8302, 0.8318, 0.8426, 0.8404, 0.8348, 0.834, 0.8419, 0.8119, 0.8273, 0.8256, 0.8396, 0.848, 0.8503, 0.8518, 0.8575, 0.8503, 0.8543, 0.8483, 0.8461, 0.8589, 0.8315, 0.8537, 0.8505, 0.8582])
        }
    }


if __name__ == "__main__":
    data_dict = generate_6task_data()
    plot_cev_comparison(data_dict, save_path="all_Acc.png")