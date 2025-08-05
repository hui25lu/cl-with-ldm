import torch
from torchvision import datasets
from torch.utils.data import Subset

# 数据集划分函数
def split_dataset(dataset: datasets.ImageFolder, num_tasks: int) -> list[Subset]:
    """
    split_dataset 根据任务数对总数据集进行划分, 得到每个子任务的数据集

    Args:
        dataset (datasets.ImageFolder): 总数据集
        num_tasks (int): 任务数

    Returns:
        list[Subset]: 子任务数据集列表
    """
    labels = torch.tensor(dataset.targets)
    classes = torch.arange(len(dataset.classes))

    class_indices: dict[int, list[int]] = {
        int(i): torch.where(labels == i)[0].tolist() for i in classes
    }

    tasks = []
    groups = torch.chunk(classes, chunks=num_tasks)
    for g in groups:
        tasks_indices = sum([class_indices[int(i)] for i in g], [])
        tasks.append(Subset(dataset, tasks_indices))

    return tasks