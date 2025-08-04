import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from matplotlib.lines import Line2D

sns.set_style("white")
plt.rcParams.update({
    'font.family': 'Arial',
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
        'Cross Entropy(train)': {'color': '#D62F2B', 'linestyle': '-'},
        'Cross Entropy(val)': {'color': '#D62F2B', 'linestyle': '--'},
        'Harmonic(train)': {'color': '#2B5BD6', 'linestyle': '-'},
        'Harmonic(val)': {'color': '#2B5BD6', 'linestyle': '--'}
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
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_locator(plt.MaxNLocator(6))
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        x_ticks = np.arange(0, max_epochs, 5)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([f"{int(x)}" for x in x_ticks], rotation=45)
        ax.set_title(task, fontsize=10, pad=10, fontweight='bold')
        ax.grid(False)
        if i > 0:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Loss Curve", fontsize=10, labelpad=12)
            ax.yaxis.set_tick_params(labelsize=8)
        ax.xaxis.set_tick_params(labelsize=8)

    fig.text(0.5, 0.17, "Training Epoch", ha='center', fontsize=10)
    fig.text(0.01, 0.92, "(a)", fontsize=12, fontweight='bold', ha='left')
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
                [0.7240, 0.5193, 0.4609, 0.4290, 0.4066, 0.3898, 0.3794, 0.3706, 0.3650, 0.3582, 0.3532, 0.3477, 0.3453,
                 0.3413, 0.3378, 0.3332, 0.3317, 0.3285, 0.3270, 0.3243, 0.3215, 0.3205, 0.3174, 0.3165, 0.3143, 0.3130,
                 0.3115, 0.3085, 0.3074, 0.3058, 0.3049, 0.3043]),
            'Cross Entropy(val)': np.array(
                [0.7124, 0.6192, 0.5385, 0.5146, 0.5007, 0.4782, 0.4820, 0.4925, 0.4582, 0.4564, 0.4723, 0.4640, 0.4441,
                 0.4425, 0.4838, 0.4417, 0.4619, 0.4328, 0.4448, 0.4304, 0.4530, 0.4212, 0.4282, 0.4278, 0.4210, 0.4487,
                 0.4767, 0.4215, 0.4810, 0.4430, 0.4507, 0.4383]),
            'Harmonic(train)': np.array(
                [1.1693, 1.0328, 0.9129, 0.8164, 0.7351, 0.6640, 0.6547, 0.6071, 0.6012, 0.5903, 0.5936, 0.5810, 0.5811,
                 0.5797, 0.5614, 0.5591, 0.5616, 0.5732, 0.5618, 0.5502, 0.5538, 0.5556, 0.5657, 0.5573, 0.5534, 0.5475,
                 0.5859, 0.5487, 0.5553, 0.5676, 0.5584, 0.5622, 0.5737]
                ),
            'Harmonic(val)': np.array(
                [1.2707, 1.1182, 1.0271, 0.9583, 0.9051, 0.8685, 0.8412, 0.8226, 0.8084, 0.7976, 0.7883, 0.7809, 0.7749,
                 0.7690, 0.7654, 0.7601, 0.7556, 0.7529, 0.7492, 0.7469, 0.7441, 0.7418, 0.7395, 0.7380, 0.7359, 0.7341,
                 0.7324, 0.7306, 0.7293, 0.7280, 0.7270, 0.7261, 0.7246]
                )
        },
        'RNN': {
            'Cross Entropy(train)': np.array(
                [0.6375, 0.4729, 0.4077, 0.3797, 0.3646, 0.3532, 0.3462, 0.3386, 0.3316, 0.3252, 0.3193, 0.3158, 0.3114,
                 0.3087, 0.3049, 0.3013, 0.2975, 0.2957, 0.2932, 0.2914, 0.2883, 0.2861, 0.2841, 0.2820, 0.2807, 0.2786,
                 0.2779, 0.2767, 0.2739, 0.2721, 0.2709, 0.2693, 0.2686, 0.2670, 0.2655]),
            'Cross Entropy(val)': np.array(
                [0.6310, 0.6422, 0.4951, 0.4865, 0.4644, 0.5364, 0.4904, 0.5131, 0.5118, 0.4446, 0.4406, 0.4375, 0.4588,
                 0.4309, 0.5422, 0.4388, 0.4542, 0.4134, 0.4185, 0.4055, 0.4193, 0.4114, 0.4564, 0.4122, 0.4028, 0.4356,
                 0.4199, 0.3882, 0.4222, 0.4004, 0.4251, 0.4140, 0.4038, 0.3967, 0.4047]),
            'Harmonic(train)': np.array(
                [0.6679, 0.4759, 0.4360, 0.4158, 0.4038, 0.3963, 0.3909, 0.3867, 0.3833, 0.3791, 0.3756, 0.3738, 0.3716,
                 0.3689, 0.3679, 0.3657, 0.3633, 0.3623, 0.3603, 0.3586, 0.3580, 0.3554, 0.3535, 0.3529, 0.3523, 0.3501,
                 0.3503, 0.3486, 0.3477, 0.3461, 0.3457, 0.3448]),
            'Harmonic(val)': np.array(
                [0.6413, 0.5815, 0.5226, 0.4978, 0.5043, 0.5030, 0.4991, 0.5467, 0.4819, 0.4976, 0.4940, 0.4762, 0.4737,
                 0.4747, 0.4630, 0.4722, 0.4512, 0.4708, 0.4568, 0.5136, 0.4503, 0.4595, 0.5005, 0.4555, 0.4378, 0.4957,
                 0.4661, 0.4635, 0.4743, 0.5239, 0.4660, 0.4912])
        },
        'LSTM': {
            'Cross Entropy(train)': np.array(
                [0.6986, 0.5137, 0.4429, 0.4037, 0.3825, 0.3681, 0.3601, 0.3511, 0.3442, 0.3374, 0.3323, 0.3274, 0.3217,
                 0.3186, 0.3137, 0.3120, 0.3075, 0.3061, 0.3039, 0.3006, 0.2989, 0.2969, 0.2944, 0.2931, 0.2911, 0.2891,
                 0.2865, 0.2845]),
            'Cross Entropy(val)': np.array(
                [0.6352, 0.6068, 0.5279, 0.5376, 0.5450, 0.4590, 0.4860, 0.4899, 0.4747, 0.4413, 0.4283, 0.4558, 0.4665,
                 0.4567, 0.4421, 0.4158, 0.4219, 0.4281, 0.4155, 0.4222, 0.4000, 0.4291, 0.4116, 0.4154, 0.4001, 0.4010,
                 0.4148, 0.4381]),
            'Harmonic(train)': np.array(
                [0.6755, 0.4965, 0.4468, 0.4203, 0.4034, 0.3928, 0.3849, 0.3766, 0.3723, 0.3677, 0.3618, 0.3584, 0.3556,
                 0.3526, 0.3484, 0.3476, 0.3441, 0.3420, 0.3402]),
            'Harmonic(val)': np.array(
                [0.6298, 0.5614, 0.5527, 0.4880, 0.4668, 0.4918, 0.4522, 0.4569, 0.4367, 0.4395, 0.4323, 0.4220, 0.4423,
                 0.4267, 0.4281, 0.4259, 0.4585, 0.4542, 0.4236])
        },
        'LSTM-KAN': {
            'Cross Entropy(train)': np.array(
                [0.7068, 0.4605, 0.4044, 0.383, 0.3655, 0.3551, 0.3466, 0.3395, 0.3348, 0.3305, 0.3243, 0.3189, 0.3176,
                 0.3124, 0.3083, 0.3055, 0.3041, 0.3009, 0.2987, 0.2949, 0.2936, 0.2915, 0.2887, 0.2879, 0.2864, 0.284,
                 0.2821, 0.2805]),
            'Cross Entropy(val)': np.array(
                [0.6424, 0.7347, 0.4889, 0.4887, 0.4716, 0.4371, 0.4477, 0.4905, 0.4131, 0.4221, 0.4484, 0.4131, 0.4267,
                 0.4121, 0.4095, 0.3985, 0.4036, 0.469, 0.4026, 0.453, 0.393, 0.4352, 0.4228, 0.4192, 0.4202, 0.475,
                 0.426, 0.4349]),
            'Harmonic(train)': np.array(
                [0.7087, 0.5006, 0.4492, 0.4194, 0.4011, 0.3883, 0.3777, 0.37, 0.3634, 0.3601, 0.3548, 0.352, 0.348,
                 0.3453, 0.3428, 0.3395, 0.3378, 0.3351, 0.3333, 0.3315, 0.3292, 0.3272, 0.3258, 0.3239, 0.321, 0.3208,
                 0.319, 0.3184, 0.3156, 0.3154, 0.3133, 0.311]),
            'Harmonic(val)': np.array(
                [0.6688, 0.5541, 0.5142, 0.5261, 0.519, 0.4834, 0.5677, 0.4645, 0.5148, 0.4387, 0.4297, 0.4406, 0.5445,
                 0.4307, 0.4541, 0.4227, 0.455, 0.4301, 0.4364, 0.426, 0.4497, 0.4222, 0.4573, 0.4169, 0.4088, 0.4157,
                 0.4398, 0.4156, 0.4563, 0.4429, 0.4426, 0.4257])
        },
        'TCN': {
            'Cross Entropy(train)': np.array(
                [0.7392, 0.5372, 0.4688, 0.4327, 0.4082, 0.3899, 0.3749, 0.3657, 0.3565, 0.3485, 0.3421, 0.3374, 0.3323,
                 0.3278, 0.3226, 0.3183, 0.3155, 0.3125, 0.3103, 0.3085, 0.3038, 0.3017, 0.2999, 0.2977, 0.2956, 0.2941,
                 0.2925]),
            'Cross Entropy(val)': np.array(
                [0.7127, 0.5987, 0.5476, 0.5113, 0.5114, 0.4759, 0.4857, 0.4855, 0.4365, 0.4968, 0.4330, 0.4776, 0.4523,
                 0.4595, 0.4418, 0.4157, 0.4125, 0.4314, 0.4747, 0.4029, 0.4083, 0.4105, 0.4294, 0.4872, 0.4317, 0.4057,
                 0.4598]),
            'Harmonic(train)': np.array(
                [0.7771, 0.5384, 0.4754, 0.4371, 0.4159, 0.3986, 0.386, 0.3787, 0.3697, 0.3612, 0.3594, 0.3538, 0.3495,
                 0.3442, 0.3405, 0.3372, 0.3343, 0.3327, 0.3299, 0.3278, 0.3250, 0.3221, 0.3212, 0.3192, 0.3173, 0.3149,
                 0.3140, 0.3120, 0.3097, 0.3080, 0.3066, 0.3042, 0.3027, 0.3016, 0.3000]),
            'Harmonic(val)': np.array(
                [0.6834, 0.5811, 0.6207, 0.5101, 0.4836, 0.499, 0.4603, 0.4589, 0.4522, 0.4934, 0.4914, 0.4595, 0.4321,
                 0.4300, 0.4895, 0.4487, 0.5069, 0.4473, 0.4382, 0.4415, 0.4285, 0.4335, 0.4338, 0.4365, 0.4550, 0.4699,
                 0.4276, 0.4139, 0.4422, 0.4678, 0.4209, 0.4253, 0.4473, 0.4779, 0.4336])
        },
        'TCN-KAN': {
            'Cross Entropy(train)': np.array(
                [0.7967, 0.5448, 0.4844, 0.4539, 0.4330, 0.4157, 0.4017, 0.3913, 0.3848, 0.3730, 0.3674, 0.3637, 0.3558,
                 0.3508, 0.3477, 0.3436, 0.3391, 0.3374, 0.3335, 0.3301, 0.3270, 0.3249, 0.3217, 0.3192, 0.3177, 0.3138,
                 0.3136, 0.3108, 0.3094, 0.3079, 0.3064, 0.3034, 0.3037, 0.3012, 0.2990, 0.2980]),
            'Cross Entropy(val)': np.array(
                [0.7471, 0.5981, 0.5550, 0.5323, 0.5084, 0.5503, 0.4759, 0.4716, 0.4747, 0.4798, 0.4639, 0.4840, 0.4694,
                 0.4608, 0.4346, 0.4548, 0.4606, 0.4308, 0.4536, 0.4764, 0.4178, 0.4289, 0.4349, 0.4121, 0.4337, 0.4252,
                 0.4336, 0.4201, 0.4097, 0.4738, 0.4305, 0.4369, 0.4343, 0.4129, 0.4248, 0.4123]),
            'Harmonic(train)': np.array(
                [0.8567, 0.5891, 0.5156, 0.4794, 0.4617, 0.4448, 0.4314, 0.4200, 0.4061, 0.3994, 0.3919, 0.3858, 0.3799,
                 0.3761, 0.3722, 0.3656, 0.3637, 0.3596, 0.3561, 0.3530, 0.3506, 0.3478, 0.3461, 0.3429, 0.3420, 0.3400,
                 0.3380, 0.3346, 0.3340, 0.3321, 0.3313, 0.3292, 0.3271, 0.3254, 0.3258]),
            'Harmonic(val)': np.array(
                [0.7596, 0.6167, 0.5872, 0.5443, 0.5654, 0.5600, 0.4987, 0.5000, 0.4952, 0.5244, 0.5245, 0.4695, 0.4681,
                 0.4448, 0.4469, 0.4519, 0.4544, 0.4393, 0.4871, 0.4734, 0.4697, 0.4383, 0.4335, 0.4305, 0.4336, 0.4165,
                 0.4278, 0.4164, 0.4299, 0.4361, 0.4174, 0.4565, 0.4321, 0.4221, 0.4170])
        }
    }

if __name__ == "__main__":
    data_dict = generate_6task_data()
    plot_cev_comparison(data_dict, save_path="all_loss.png")