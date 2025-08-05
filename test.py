from torchvision.models import alexnet
import torch
import torch.nn as nn
from torchvision import transforms

import os
import numpy as np
import pandas as pd
import argparse

from main import MainModel
from cldataset import ValidationDataset

@torch.no_grad()
def test(task_id, model, dloader, device, save_dir):
    
    correct = 0
    total = 0
    cn_matrix = np.zeros((len(dloader.dataset.all_class_to_idx.values()), len(dloader.dataset.all_class_to_idx.values())), dtype=int)
    with torch.no_grad():
        for images, labels in dloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # 计算每个类别的混淆矩阵
            for t, p in zip(labels.view(-1), predicted.view(-1)):
                cn_matrix[t.long(), p.long()] += 1
    
    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")
    print("Confusion Matrix:")
    # 打印混淆矩阵
    print(cn_matrix)

    # 将混淆矩阵保存到文本文件
    txt_path = os.path.join(save_dir, "cn_metrics.txt")
    with open(txt_path, "w") as txt_file:
        txt_file.write("Confusion Matrix:\n")
        np.savetxt(txt_file, cn_matrix, fmt="%d")
    print(f"Confusion matrix saved to {txt_path}.")

    # 将混淆矩阵保存到Excel文件
    excel_path = os.path.join(save_dir, "cn_metrics.xlsx")
    if not os.path.exists(excel_path):  
        # 如果文件不存在，则创建一个新的Excel文件
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
             # 创建一个默认的空工作表
            pd.DataFrame().to_excel(writer, sheet_name="Default")

    # 从model_ckpt中提取任务相关信息
    task_info = f"model_{task_id}_test_util_task{task_id}"  # 假设文件名格式为 "aid_task_1and2and3and4and5and6_real_mainmodel.pth"
    sheet_name = "_".join(task_info)  # 动态生成子表名称

    # 将混淆矩阵转换为DataFrame
    df = pd.DataFrame(cn_matrix, 
                      index=[f"True_{cls}" for cls in dloader.dataset.all_classes_to_idx.keys()], 
                      columns=[f"Pred_{cls}" for cls in dloader.dataset.all_classes_to_idx.keys()])

    # 保存到Excel文件
    with pd.ExcelWriter(excel_path, mode="a", engine="openpyxl", if_sheet_exists="replace") as writer:
        df.to_excel(writer, sheet_name=sheet_name)

    print(f"Confusion matrix saved to {excel_path} in sheet {sheet_name}.")

def get_parser():
    parser = argparse.ArgumentParser(description="Test a model on a dataset.")
    parser.add_argument("--data_name", type=str, default='ucmerced', choices=['ucmerced','nwpu','aid'], help="Name of test dataset")
    parser.add_argument("--start_task", type=int, default=1, help="Start task for testing")
    parser.add_argument("--end_task", type=int, default=2, help="Start task for testing")
    
    
@torch.no_grad()
def cl_test(num_tasks, num_classes_per_task,data_name,device,start_task=-1,end_task=-1):
    """对持续学习中的任务进行测试。
    num_tasks (int): 任务总数。
    num_classes_per_task (int): 每个任务的类别数。
    data_name (str): 数据集名称，支持 'ucmerced', 'nwpu', 'aid'。
    device (torch.device): 设备（CPU 或 GPU）。
    start_task (int): 开始测试的任务编号，默认为 -1，即开始任务编号会设置为1。
    end_task (int): 结束测试的任务编号，默认为-1,即在所有的任务上测试。如果不需要测试到最后一个任务，注意在设置时不要超过num_tasks。
    """
    save_dir=f"{data_name}_output/test_results"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
           
    
    if start_task == -1 and end_task == -1:
        start_task = 1
        end_task = num_tasks
    elif start_task == -1 or end_task != -1:
        start_task = 1
    elif start_task != -1 and end_task == -1:
        end_task = num_tasks
         
    for task_id in range(start_task,end_task+1):
        print(f"Testing on Task {task_id}")

        # =========== 加载模型 ===========
        current_num_classes = num_classes_per_task * task_id
        current_main_model = MainModel(pretrained=True, progress=True, num_classes=current_num_classes).to(device)
        model_ckpt = f"{data_name}_output/classifier_model_for_task_{task_id}/main_model_epoch_100.pth"
        checkpoint = torch.load(model_ckpt, map_location=device)
        current_main_model.load_state_dict(checkpoint['model_state_dict'])
        current_main_model.eval()
        print(f"Loaded model from {model_ckpt}")
        
        # =========== 加载数据集 ===========
        test_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
        test_dataset = ValidationDataset(
            data_root=f"/data3/zbh/CL/data/{data_name}/test",
            task_id=task_id,
            num_classes_per_task=num_classes_per_task,
            transform=test_transform
        )
        
        test_dataloader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=8,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        
        # =========== 测试模型 ===========
        test(task_id=task_id, model=current_main_model, dloader=test_dataloader, device=device, save_dir=save_dir)

        
        
if __name__ == "__main__":
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    args = get_parser()
    
    if args.data_name == "ucmerced":
        num_tasks, num_classes = 3, 21
    elif args.data_name == "nwpu":
        num_tasks, num_classes = 5, 45
    elif args.data_name == "aid":
        num_tasks, num_classes = 6, 30 
    num_classes_per_task = int(num_classes // num_tasks)
    
    cl_test(num_tasks=num_tasks, num_classes_per_task=num_classes_per_task,data_name=args.data_name, device=device, start_task=args.start_task, end_task=args.end_task)
    print("Testing completed.")
