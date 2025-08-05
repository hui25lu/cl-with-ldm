import os
from PIL import Image
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms

class BaseDataset(Dataset):
    def __init__(self,
                 data_root=None,  # 数据集路径
                 mode="train",  # 模式："train" 或 "test"
                 task_id=None,  # 当前任务 ID
                 num_classes_per_task=None,  # 每个任务的类别数
                 generated_data_root=None,  # 生成数据的根路径，仅在 "train" 模式下使用
                 size=None,  # 图像大小
                 interpolation="bicubic",  # 插值方式
                 flip_p=0.5):  # 随机水平翻转概率
        """
        初始化基础数据集。

        Args:
            data_root (str): 数据集的根路径。
            mode (str): 模式，"train" 或 "test"。
            task_id (int): 当前任务的 ID，从1开始。
            num_classes_per_task (int): 每个任务的类别数。
            generated_data_root (str): 生成数据的根路径，仅在 "train" 模式下使用。
            size (int, optional): 图像大小。如果为 None，则不调整大小。
            interpolation (str, optional): 插值方式，默认为 "bicubic"。
            flip_p (float, optional): 随机水平翻转的概率，默认为 0.5。
        """
        assert mode in ["train", "test","val"], "mode 参数必须是 'train' 或 'test'"
        self.data_root = data_root
        self.mode = mode
        self.task_id = task_id
        self.num_classes_per_task = num_classes_per_task
        self.generated_data_root = generated_data_root

        # 加载真实数据
        self.image_paths = []
        self.class_labels = []
        for root, dirs, files in os.walk(data_root):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif','tif')):
                    rel_path = os.path.relpath(os.path.join(root, file), data_root)
                    self.image_paths.append(rel_path)
                    
                    # 假设类别是文件路径的上一级目录名
                    class_label = os.path.basename(os.path.dirname(rel_path))
                    self.class_labels.append(class_label)

        # 创建类别到整数的映射
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(sorted(set(self.class_labels)))}
        self.integer_labels = [self.class_to_idx[label] for label in self.class_labels]

        # 根据模式加载数据
        if mode == "train":
            # 筛选当前任务的类别
            end_class = task_id * num_classes_per_task
            start_class = end_class - num_classes_per_task
            self.current_task_classes = list(range(start_class, end_class))
            self.current_task_image_paths = [
                path for path, label in zip(self.image_paths, self.integer_labels) if label in self.current_task_classes
            ]
            self.current_task_labels = [
                label for label in self.integer_labels if label in self.current_task_classes
            ]

            # 加载之前任务的生成数据
            self.generated_image_paths = []
            self.generated_labels = []
            if generated_data_root is not None:
                prev_task_dir = os.path.join(generated_data_root, f"samples_util_task_{task_id - 1}")
                for root, dirs, files in os.walk(prev_task_dir):
                    for file in files:
                        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tif')):
                            rel_path = os.path.relpath(os.path.join(root, file), prev_task_dir)
                            self.generated_image_paths.append(rel_path)
                            
                            # 假设类别是文件路径的上一级目录名
                            class_label = os.path.basename(os.path.dirname(rel_path))
                            self.generated_labels.append(self.class_to_idx[class_label])

            # 合并真实数据和生成数据
            self.all_image_paths = self.current_task_image_paths + self.generated_image_paths
            self.all_labels = self.current_task_labels + self.generated_labels

        elif mode == "test" or mode == "val":
            # 筛选前 i 个任务的类别
            start_class = 0
            end_class = task_id * num_classes_per_task
            self.selected_classes = list(range(start_class, end_class))
            self.all_image_paths = [
                path for path, label in zip(self.image_paths, self.integer_labels) if label in self.selected_classes
            ]
            self.all_labels = [
                label for label in self.integer_labels if label in self.selected_classes
            ]

        # 更新数据集长度和标签
        self._length = len(self.all_image_paths)
        if mode == "train":
            self.labels = {
                "relative_file_path_": self.all_image_paths,
                "file_path_": [
                    os.path.join(data_root, p) if p in self.current_task_image_paths else os.path.join(self.generated_data_root, f"samples_util_task_{self.task_id - 1}", p)
                    for p in self.all_image_paths
                ],
                "class_label": self.all_labels,
            }
        elif mode in ["test", "val"]:
            self.labels = {
                "relative_file_path_": self.all_image_paths,
                "file_path_": [os.path.join(data_root, p) for p in self.all_image_paths],
                "class_label": self.all_labels,
            }


        # 图像处理
        self.size = size
        self.interpolation = {
            "bilinear": Image.BILINEAR,
            "bicubic": Image.BICUBIC,
            "lanczos": Image.LANCZOS,
        }[interpolation]
        self.flip = transforms.RandomHorizontalFlip(p=flip_p if mode == "train" else 0.0)

    def __len__(self):
        return self._length

    def __getitem__(self, i):
        example = dict((k, self.labels[k][i]) for k in self.labels)
        image = Image.open(example["file_path_"])
        if not image.mode == "RGB":
            image = image.convert("RGB")

        img = np.array(image).astype(np.uint8)
        crop = min(img.shape[0], img.shape[1])
        h, w = img.shape[0], img.shape[1]
        img = img[(h - crop) // 2:(h + crop) // 2, (w - crop) // 2:(w + crop) // 2]
        image = Image.fromarray(img)

        if self.size is not None:
            image = image.resize((self.size, self.size), resample=self.interpolation)

        image = self.flip(image)
        image = np.array(image).astype(np.uint8)
        example["image"] = (image / 127.5 - 1.0).astype(np.float32)
        return example
    

class TrainDataset(BaseDataset):
    def __init__(self, **kwargs):
        super().__init__(mode="train",interpolation="bicubic", flip_p=0.5, **kwargs)

class ValidationDataset(BaseDataset):
    def __init__(self, **kwargs):
        super().__init__(mode="val",interpolation="bicubic", flip_p=0.5, generated_data_root=None, **kwargs)

# ucm_dataset = ValidationDataset(
#     data_root="/data3/zbh/CL/data/ucmerced/val",
#     task_id=1,
#     num_classes_per_task=7,
#     size=256,
# )