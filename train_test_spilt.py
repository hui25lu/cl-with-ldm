# import os
# import random
# import shutil

# def split_data(data_path, output_path, test_ratio=0.2, shuffle=True):
#     """
#     随机划分训练集和测试集，并将数据分别存放到 train/ 和 test/ 文件夹。

#     参数：
#     - data_path: str, 原始数据集路径（假设数据按类别存放在子文件夹）
#     - output_path: str, 训练集和测试集的存放路径
#     - test_ratio: float, 测试集比例（例如 0.2 表示 20% 测试集）
#     - shuffle: bool, 是否随机打乱数据

#     结果：
#     - 训练数据存放于 `output_path/train/`
#     - 测试数据存放于 `output_path/test/`
#     """
#     train_path = os.path.join(output_path, "train")
#     test_path = os.path.join(output_path, "test")
    
#     # 创建 train 和 test 目录
#     os.makedirs(train_path, exist_ok=True)
#     os.makedirs(test_path, exist_ok=True)

#     # 遍历数据目录
#     for class_name in sorted(os.listdir(data_path)):
#         class_dir = os.path.join(data_path, class_name)
#         if not os.path.isdir(class_dir):
#             continue  # 跳过非文件夹项
        
#         # 获取该类别下所有图片
#         image_files = [f for f in os.listdir(class_dir) if f.lower().endswith(('jpg', 'png', 'jpeg'))]
        
#         if shuffle:
#             random.shuffle(image_files)  # 打乱图片顺序

#         num_test = int(len(image_files) * test_ratio)  # 计算测试集数量
        
#         class_train_path = os.path.join(train_path, class_name)
#         class_test_path = os.path.join(test_path, class_name)
#         os.makedirs(class_train_path, exist_ok=True)
#         os.makedirs(class_test_path, exist_ok=True)

#         # 处理训练集和测试集
#         for i, img in enumerate(image_files):
#             src_path = os.path.join(class_dir, img)
#             dst_path = os.path.join(class_test_path if i < num_test else class_train_path, img)
#             shutil.copy2(src_path, dst_path)  # 复制文件

#     print(f"数据集划分完成！训练集存放在: {train_path}")
#     print(f"测试集存放在: {test_path}")

# # 使用示例
# split_data(data_path="data/ucmerced/train", test_ratio=0.1, shuffle=True)


import os
import random
import shutil

def split_data(data_path, output_path, test_ratio=0.2, val_ratio=0.1, shuffle=True):
    """
    随机划分训练集、验证集和测试集，并将数据分别存放到 train/、val/ 和 test/ 文件夹。

    参数：
    - data_path: str, 原始数据集路径（假设数据按类别存放在子文件夹）
    - output_path: str, 训练集、验证集和测试集的存放路径
    - test_ratio: float, 测试集比例（例如 0.2 表示 20% 测试集）
    - val_ratio: float, 验证集比例（例如 0.1 表示 10% 验证集）
    - shuffle: bool, 是否随机打乱数据

    结果：
    - 训练数据存放于 `output_path/train/`
    - 验证数据存放于 `output_path/val/`
    - 测试数据存放于 `output_path/test/`
    """
    train_path = os.path.join(output_path, "train")
    val_path = os.path.join(output_path, "val")
    test_path = os.path.join(output_path, "test")
    
    # 创建 train、val 和 test 目录
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(val_path, exist_ok=True)
    os.makedirs(test_path, exist_ok=True)

    # 遍历数据目录
    for class_name in sorted(os.listdir(data_path)):
        class_dir = os.path.join(data_path, class_name)
        if not os.path.isdir(class_dir):
            continue  # 跳过非文件夹项
        
        # 获取该类别下所有图片
        image_files = [f for f in os.listdir(class_dir) if f.lower().endswith(('jpg', 'png', 'jpeg', 'tif'))]
        
        if shuffle:
            random.shuffle(image_files)  # 打乱图片顺序

        num_test = int(len(image_files) * test_ratio)  # 计算测试集数量
        num_val = int(len(image_files) * val_ratio)  # 计算验证集数量
        
        class_train_path = os.path.join(train_path, class_name)
        class_val_path = os.path.join(val_path, class_name)
        class_test_path = os.path.join(test_path, class_name)
        os.makedirs(class_train_path, exist_ok=True)
        os.makedirs(class_val_path, exist_ok=True)
        os.makedirs(class_test_path, exist_ok=True)

        # 处理训练集、验证集和测试集
        for i, img in enumerate(image_files):
            src_path = os.path.join(class_dir, img)
            if i < num_test:
                dst_path = os.path.join(class_test_path, img)
            elif i < num_test + num_val:
                dst_path = os.path.join(class_val_path, img)
            else:
                dst_path = os.path.join(class_train_path, img)
            shutil.move(src_path, dst_path)  # 移动文件

    print(f"数据集划分完成！")
    print(f"训练集存放在: {train_path}")
    print(f"验证集存放在: {val_path}")
    print(f"测试集存放在: {test_path}")

# 使用示例
split_data(data_path="data/ucmerced/train11", output_path="data/ucmerced", test_ratio=0.1, val_ratio=0.1, shuffle=True)
