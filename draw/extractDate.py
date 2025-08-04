def extract_train_loss(file_path):
    train_Acc_list = []
    Val_Acc_list = []
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            line = line.strip()
            if line:
                if "Train Acc: " in line:
                    loss_str = line.split("Train Acc: ")[1].split(",")[0]
                    train_Acc_list.append(float(loss_str))

                if "Val Acc: " in line:
                    loss_str = line.split("Val Acc: ")[1].split(",")[0]
                    Val_Acc_list.append(float(loss_str))
    return train_Acc_list,Val_Acc_list


file_path = "C:/Users/27910/OneDrive/Desktop/数据/TCN_KAN_HL.txt"
train_Acc_data,val_Acc_data = extract_train_loss(file_path)
print(train_Acc_data)
print(val_Acc_data)