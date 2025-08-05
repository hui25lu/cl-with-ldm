'''
循环读取每个训练好的classifier，并依次在已经见过的所有的数据集上进行测试，获取每个分类器在每个数据集上的分类精度，F1等指标。
1、写一个单个任务在单个数据集上的测试函数；
2、循环获取第i个任务训练好的classifier model
3、获取前i个数据集的test dataset（j<i）
4、循环使用第i个任务训练好的classifier model在第j个test dataset上进行测试，并获取指标
评价指标的表格：
acc:
   task     1      2      3      4       5
model1     xxx
model2     xxx    xxx
model3     xxx    xxx    xxx
model4     xxx    xxx    xxx    xxx
model5     xxx    xxx    xxx    xxx     xxx

confusion matrices for each class in each task
precision、recall、F1 for each class in each task:方便观察每个训练好的模型在各个类别上的表现变化

precision/recall/F1:
                      task1(下面的class1, ..., classn是任务1中的类别)
            class1   class2  ...  classn
model1       xxx      xxx    ...   xxx
model2       xxx      xxx    ...   xxx
model3       xxx      xxx    ...   xxx
model4       xxx      xxx    ...   xxx

                      task2(下面的class1, ..., classn是任务2中的类别)
            class1   class2  ...  classn
model1        /        /     ...    /      
model2       xxx      xxx    ...   xxx
model3       xxx      xxx    ...   xxx
model4       xxx      xxx    ...   xxx

                      task3(下面的class1, ..., classn是任务3中的类别)
            class1   class2  ...  classn
model1        /        /     ...    /      
model2        /        /     ...    /   
model3       xxx      xxx    ...   xxx
model4       xxx      xxx    ...   xxx

'''

import torch
from torch.utils.data import DataLoader, Subset, ConcatDataset
from torchvision import datasets, transforms
from torch import nn, optim
import copy
import argparse

import os
import torchvision.transforms as T
from PIL import Image

from classifier.model import AlexNet,ResNet
model_urls = {
    'alexnet': 'https://download.pytorch.org/models/alexnet-owt-4df8aa71.pth',
}
try:
    from torch.hub import load_state_dict_from_url
except ImportError:
    from torch.utils.model_zoo import load_url as load_state_dict_from_url

# 动态扩展主模型的输出层
def expand_model_output(model, new_num_classes):
    old_num_classes = model.model[-1].out_features
    new_fc = nn.Linear(model.model[-2].out_features, new_num_classes)
    
    # 保留旧类别的权重
    with torch.no_grad():
        new_fc.weight[:old_num_classes] = model.model[-1].weight
        new_fc.bias[:old_num_classes] = model.model[-1].bias
    
    model.model[-1] = new_fc
    print(f"Expanded model output layer to {new_num_classes} classes.")
    return model

def test_model(model, data, checkpoint_path, batch_size=32):
    # Define device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load dataset
    test_loader = DataLoader(data, batch_size=batch_size, shuffle=False)

    # Load checkpoint
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()

    # Test the model
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    
    return accuracy
    # print(f"Accuracy of the model on the test dataset: {accuracy:.2f}%")

# 定义主模型（分类器）
def MainModel(pretrained=False, progress=True, num_classes=1000):
    model = AlexNet()
    if pretrained:
        state_dict = load_state_dict_from_url(model_urls['alexnet'],
                                            progress=progress)
        model.load_state_dict(state_dict)
    num_class = num_classes
    model.classifier[6] = nn.Linear(4096, num_class)
    return model

# 数据集划分函数
def split_dataset(dataset, num_tasks):
    class_indices = {i: [] for i in range(len(dataset.classes))}
    for idx, (_, label) in enumerate(dataset):
        class_indices[label].append(idx)
    
    tasks = []
    classes_per_task = len(dataset.classes) // num_tasks
    for i in range(num_tasks):
        task_indices = []
        for c in range(i * classes_per_task, (i + 1) * classes_per_task):
            task_indices.extend(class_indices[c])
        tasks.append(Subset(dataset, task_indices))
    return tasks

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test a classification model")
    parser.add_argument("--model", type=str, required=True, help="Model name: alexnet or resnet")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the test dataset directory")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the model checkpoint")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for testing")
    args = parser.parse_args()
    
    num_tasks = 3
    num_classes = 21
    num_classes_per_task = num_classes // num_tasks
    
    batch_size = 8
    
    # 初始化主模型和生成器
    main_model = MainModel(pretrained=True, progress=True, num_classes=num_classes_per_task)
    
    # 主函数不同任务保存路径
    output_dir = "results"
    best_model_path = os.path.join(output_dir, "clssifier_best_models")
    
    test_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    test_dataset = datasets.ImageFolder(root='./data/test', transform=test_transform)
    test_tasks = split_dataset(test_dataset, num_tasks)
    
    for task_id in range(num_tasks):
        print(f"Testing with model {task_id + 1}")
        # 更新主模型的类别数
        current_num_classes += num_classes_per_task
        
        # 获取当前任务的模型结构，根据任务id更新
        if task_id > 0:
            main_model = expand_model_output(main_model, current_num_classes)
        # 获取当前任务的模型checkpoint路径
        current_main_model_checkpoint = os.path.join(best_model_path,f"best_model_{task_id}.pth")
            
        # 获取当前任务的测试数据文件夹路径
        datas = test_tasks[:task_id + 1]
        
        # 对于第i个模型，在前i个数据集上测试
        for i in range(task_id + 1):
            print(f"Testing on dataset {i + 1} with {task_id+1}th model")
            data = datas[i]
            test_model(main_model, data, current_main_model_checkpoint, batch_size)