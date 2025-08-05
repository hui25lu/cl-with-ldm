import os
from PIL import Image
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms

class CLBaseDataset(Dataset):
    def __init__(self,
                 data_root=None,  # 数据集路径
                 mode="train",  # 模式："train" 或 "test"
                 task_id=None,  # 当前任务 ID
                 num_classes_per_task=None,  # 每个任务的类别数
                 generated_data_root=None,  # 生成数据的根路径，仅在 "train" 模式下使用
                 transform=None):
        """
        初始化基础数据集。

        Args:
            data_root (str): 数据集的根路径。
            mode (str): 模式，"train" 或 "test"。
            task_id (int): 当前任务的 ID，从1开始。
            num_classes_per_task (int): 每个任务的类别数。
            generated_data_root (str): 生成数据的根路径，仅在 "train" 模式下使用。
            transform (callable, optional): 图像转换函数。
        """
        assert mode in ["train", "test","val"], "mode 参数必须是 'train' 或 'test'"
        self.data_root = data_root
        self.mode = mode
        self.task_id = task_id
        self.num_classes_per_task = num_classes_per_task
        self.generated_data_root = generated_data_root
        self.transform = transform

        # 加载真实数据
        self.image_paths = []
        self.labels = []
        self.class_to_idx = {}
        
        for root, dirs, files in os.walk(data_root):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif','tif')):
                    rel_path = os.path.relpath(os.path.join(root, file), data_root)
                    self.image_paths.append(rel_path)
                    
                    # 假设类别是文件路径的上一级目录名
                    class_label = os.path.basename(os.path.dirname(rel_path))
                    self.labels.append(class_label)

        # 创建类别到整数的映射
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(sorted(set(self.labels)))}
        self.integer_labels = [self.class_to_idx[label] for label in self.labels]

        # 根据模式加载数据
        if mode == "train":
            # 筛选当前任务的类别
            end_class = task_id * num_classes_per_task
            start_class = end_class - num_classes_per_task
            self.current_task_classes = list(range(start_class, end_class))
            self.current_task_image_paths = [
                os.path.join(self.data_root, path) for path, label in zip(self.image_paths, self.integer_labels) if label in self.current_task_classes
            ]
            self.current_task_labels = [
                label for label in self.integer_labels if label in self.current_task_classes
            ]
            self.current_task_class_to_idx = {key: value for key, value in self.class_to_idx.items() if value in self.current_task_classes}

            # 加载之前任务的生成数据
            self.generated_image_paths = []
            self.generated_labels = []
            self.generated_class_to_idx = {}
            if generated_data_root is not None:
                prev_task_dir = os.path.join(generated_data_root, f"samples_util_task_{task_id - 1}")
                for root, dirs, files in os.walk(prev_task_dir):
                    for file in files:
                        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tif')):
                            rel_path = os.path.join(root, file)
                            self.generated_image_paths.append(rel_path)
                            
                            # 假设类别是文件路径的上一级目录名
                            class_label = os.path.basename(os.path.dirname(rel_path))
                            self.generated_labels.append(self.class_to_idx[class_label])
                            
                self.generated_class_to_idx = {key: value for key, value in self.class_to_idx.items() if value in set(self.generated_labels)}
                            

            # 合并真实数据和生成数据
            self.all_image_paths = self.current_task_image_paths + self.generated_image_paths
            self.all_labels = self.current_task_labels + self.generated_labels
            self.all_class_to_idx = {**self.current_task_class_to_idx, **self.generated_class_to_idx}

        elif mode == "test" or mode == "val":
            # 筛选前 i 个任务的类别
            start_class = 0
            end_class = task_id * num_classes_per_task
            self.selected_classes = list(range(start_class, end_class))
            self.all_image_paths = [
                os.path.join(self.data_root, path) for path, label in zip(self.image_paths, self.integer_labels) if label in self.selected_classes
            ]
            self.all_labels = [
                label for label in self.integer_labels if label in self.selected_classes
            ]
            self.all_class_to_idx = {key:value for key, value in self.class_to_idx.items() if value in self.selected_classes}

        # 更新数据集长度和标签
        self._length = len(self.all_image_paths)

        
    def __len__(self):
        return self._length

    def __getitem__(self, index):
        image_path = self.all_image_paths[index]
        label = self.all_labels[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label
    

class TrainDataset(CLBaseDataset):
    def __init__(self, **kwargs):
        super().__init__(mode="train", **kwargs)

class ValidationDataset(CLBaseDataset):
    def __init__(self, **kwargs):
        super().__init__(mode="val", generated_data_root=None, **kwargs)


# ucm_dataset = ValidationDataset(
#     data_root="/data3/zbh/CL/data/ucmerced/val",
#     task_id=1,
#     num_classes_per_task=7,
#     transform=None
# )
# ucm_train_dataset = TrainDataset(
#     data_root="/data3/zbh/CL/data/ucmerced/train",
#     task_id=1,
#     num_classes_per_task=7,
#     generated_data_root="/data3/zbh/CL/ucmerced_generated",
#     transform=None
# )