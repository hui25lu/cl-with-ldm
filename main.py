"""
生成式持续学习训练代码

    @Time    : 2025/07/17
    @Author  : zbh
    @File    : main.py
    @IDE     : VsCode
    @Copyright Copyright zbh (c) 2025 with GNU Public License V3.0
"""

# Standard Library
import os
import copy
import argparse
from typing import Any

# Third-Party Library
from PIL import Image
from omegaconf import OmegaConf
from pytorch_lightning.trainer import Trainer

# Torch Library
import torch
from torch import nn, optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset, ConcatDataset

import torchvision.transforms as T
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import torch.nn.functional as F

try:
    from torch.hub import load_state_dict_from_url
except ImportError:
    from torch.utils.model_zoo import load_url as load_state_dict_from_url

# My Library
from classifier.model import AlexNet, ResNet
from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler
from ldm.train_ldm import train_generator_with_replay
from sample import sample_and_save_images
from cldataset import TrainDataset, ValidationDataset

# def parse_args():
#     parser = argparse.ArgumentParser(description="Train models and generators")
#     parser.add_argument("--num_tasks", type=int, default=3, help="Number of tasks for CL setting")
#     parser.add_argument("--num_classes", type=int, default=21, help="Total number of classes for CL setting")
#     parser.add_argument("--output_dir", type=int, default=32, help="save path for results")
    
#     parser.add_argument("--classifier_main_epochs", type=int, default=50, help="Number of training epochs for classifier")
    
#     parser.add_argument("--batch_size", type=int, default=32, help="Batch size for testing")
#     parser.add_argument("--num_samples_per_class", type=int, default=100, help="num_samples_per_class for sampling data")
    
#     return parser.parse_args()


def get_parser() -> argparse.ArgumentParser:
    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ("yes", "true", "t", "y", "1"):
            return True
        elif v.lower() in ("no", "false", "f", "n", "0"):
            return False
        else:
            raise argparse.ArgumentTypeError("Boolean value expected.")

    parser = argparse.ArgumentParser(description="Train models and generators")

    parser.add_argument("--cl_num_tasks", type=int, default=3, help="Number of tasks for CL setting")
    parser.add_argument("--cl_num_classes", type=int, default=21, help="Total number of classes for CL setting")
    parser.add_argument("--cl_output_dir", type=str, default="outputs", help="save path for results")
    
    parser.add_argument("--classifier_main_epochs", type=int, default=50, help="Number of training epochs for classifier")
    parser.add_argument("--classifier_batch_size", type=int, default=32, help="Batch size for testing")
    
    
    # parser.add_argument("--data_dir", type=str, required=True, help="任务数据集路径")
    parser.add_argument("--n_samples_per_class", type=int, default=500, help="每个类别生成的样本数量")
    parser.add_argument("--top_k", type=int, default=50, help="筛选前topk样本数量")

    
    parser.add_argument(
        "-n",
        "--name",
        type=str,
        const=True,
        default="",
        nargs="?",
        help="postfix for logdir",
    )
    parser.add_argument(
        "-r",
        "--resume",
        type=str,
        const=True,
        default="",
        nargs="?",
        help="resume from logdir or checkpoint in logdir",
    )
    parser.add_argument(
        "-b",
        "--base",
        nargs="*",
        metavar="base_config.yaml",
        help="paths to base configs. Loaded from left-to-right. "
        "Parameters can be overwritten or added with command-line options of the form `--key value`.",
        default=list(),
    )
    parser.add_argument(
        "-t",
        "--train",
        type=str2bool,
        const=True,
        default=False,
        nargs="?",
        help="train",
    )
    parser.add_argument(
        "--no-test",
        type=str2bool,
        const=True,
        default=False,
        nargs="?",
        help="disable test",
    )
    parser.add_argument(
        "-p", "--project", help="name of new or path to existing project"
    )
    parser.add_argument(
        "-d",
        "--debug",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="enable post-mortem debugging",
    )
    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=23,
        help="seed for seed_everything",
    )
    parser.add_argument(
        "-f",
        "--postfix",
        type=str,
        default="",
        help="post-postfix for default name",
    )
    parser.add_argument(
        "-l",
        "--logdir",
        type=str,
        default="logs",
        help="directory for logging dat shit",
    )
    parser.add_argument(
        "--scale_lr",
        type=str2bool,
        nargs="?",
        const=True,
        default=True,
        help="scale base-lr by ngpu * batch_size * n_accumulate",
    )
    
    # 添加 Trainer 的参数
    parser = Trainer.add_argparse_args(parser)

    return parser



# 动态扩展主模型的输出层
@torch.no_grad()
def expand_model_output(
    model: AlexNet, new_num_classes: int
) -> AlexNet:
    """
    expand_model_output 在持续学习学习新任务前扩展分类器的分类头

    Args:
        model (AlexNet | nn.Module): 分类网络
        new_num_classes (int): 新的类别

    Returns:
        AlexNet | nn.Module: 扩展分类头后的网络
    """
    old_fc: nn.Linear = model.classifier[-1]

    new_fc = nn.Linear(old_fc.in_features, new_num_classes)

    # fc.weight: [out_features, in_feature]
    new_fc.weight.data[: old_fc.out_features,] = old_fc.weight.data
    # fc.bias: [out_features]
    new_fc.bias.data[: old_fc.out_features] = old_fc.bias.data

    model.classifier[-1] = new_fc

    print(f"Expanded model output layer to {new_num_classes} classes.")
    return model



# 定义主模型（分类器）
def MainModel(pretrained=False, progress=True, num_classes=1000) -> AlexNet:
    """
    MainModel 获取主模型, 其实就是一个分类网络

    Args:
        pretrained (bool, optional): 是否加载预训练参数
        progress (bool, optional): 下载参数时是否显示进度条
        num_classes (int, optional): 分类层最终输出的类别数

    Returns:
        AlexNet | nn.Module: 分类网络, 目前是 AlexNet
    """
    model: AlexNet = AlexNet()
    if pretrained:
        state_dict = load_state_dict_from_url(model_urls["alexnet"], progress=progress)
        model.load_state_dict(state_dict)
    num_class = num_classes
    model.classifier[6] = nn.Linear(4096, num_class)
    return model


# 定义生成器模型
def Generator_and_Data(num_class, task_id, data_name):
    ldm_config = OmegaConf.load("ldm/config/latent-diffusion/cin-ldm-vq-f8.yaml")
    ldm_config.model.params.cond_stage_config.params.n_classes = num_class
    model = instantiate_from_config(ldm_config.model)
    
    # 更新关于data的配置
    if data_name == "ucmerced":
        ldm_config.data.params.train.params.data_root = "/data3/zbh/CL/data/ucmerced/train"
        ldm_config.data.params.train.params.num_classes_per_task = 7
        ldm_config.data.params.validation.params.data_root = "/data3/zbh/CL/data/ucmerced/val"
        ldm_config.data.params.validation.params.num_classes_per_task = 7
        if task_id == 1:
            ldm_config.data.params.train.params.generated_data_root = None
        else:
            ldm_config.data.params.train.params.generated_data_root = "/data3/zbh/CL/ucmerced_generated"
    elif data_name == "aid":
        ldm_config.data.params.train.params.data_root = "/data3/zbh/CL/data/aid/train"
        ldm_config.data.params.train.params.num_classes_per_task = 5
        ldm_config.data.params.validation.params.data_root = "/data3/zbh/CL/data/aid/val"
        ldm_config.data.params.validation.params.num_classes_per_task = 5
        if task_id == 1:
            ldm_config.data.params.train.params.generated_data_root = None
        else:
            ldm_config.data.params.train.params.generated_data_root = "/data3/zbh/CL/aid_generated"
    elif data_name == "nwpu":
        ldm_config.data.params.train.params.data_root = "/data3/zbh/CL/data/nwpu/train"
        ldm_config.data.params.train.params.num_classes_per_task = 9
        ldm_config.data.params.validation.params.data_root = "/data3/zbh/CL/data/nwpu/val"
        ldm_config.data.params.validation.params.num_classes_per_task = 9
        if task_id == 1:
            ldm_config.data.params.train.params.generated_data_root = None
        else:
            ldm_config.data.params.train.params.generated_data_root = "/data3/zbh/CL/nwpu_generated"
        
    ldm_config.data.params.train.params.task_id = task_id
    ldm_config.data.params.train.params.size = 256
    ldm_config.data.params.validation.params.task_id = task_id
    ldm_config.data.params.validation.params.size = 256
    data = instantiate_from_config(ldm_config.data)
    
    return model, data


# 主模型训练
def train_main_model(
    model: AlexNet,
    optimizer,
    criterion,
    scheduler,
    train_dataloader,
    val_dataloader,
    n_epochs,
    task_id,
    outputs_dir,
):

    model.device = next(model.parameters()).device
    
    # 检查是否存在之前的模型文件夹
    start_epoch = 0
    model_path = os.path.join(outputs_dir, f"classifier_model_for_task_{task_id}")
    if os.path.exists(model_path):
        # 获取最后一个epoch的模型文件
        model_files = [f for f in os.listdir(model_path) if f.startswith("main_model_epoch_")]
        if model_files:
            model_files.sort(key=lambda x: int(x.split("_")[-1].split(".")[0]))
            last_model_file = model_files[-1]
            checkpoint = torch.load(os.path.join(model_path, last_model_file))
            model.load_state_dict(checkpoint["model_state_dict"])
            start_epoch = checkpoint["epoch"] + 1
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            print(f"Resumed training from {last_model_file}")

    for epoch in range(start_epoch,n_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_dataloader:
            images, labels = images.to(model.device), labels.to(model.device)

            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)

            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            

            running_loss += loss.item()
        print(
            f"Epoch [{epoch + 1}/{n_epochs}], Loss: {running_loss / len(train_dataloader):.4f}"
        )

        # 使用验证集验证损失的下降
        if val_dataloader is not None:
            model.eval()
            best_loss = 100.0
            val_loss = 0.0
            correct = 0
            total = 0
            with torch.no_grad():
                for images, labels in val_dataloader:
                    images, labels = images.to(model.device), labels.to(model.device)
                    outputs = model(images)
                    _, predicted = torch.max(outputs, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
                    loss = criterion(outputs, labels)

                    val_loss += loss.item()
            val_loss /= len(val_dataloader)
            accuracy = 100 * correct / total
            print(f"Validation Loss: {val_loss:.4f}, Accuracy: {accuracy:.2f}%")
            
            # 调整学习率
            if scheduler is not None:
                scheduler.step(accuracy)


            if val_loss < best_loss:
                best_loss = val_loss
                print(f"Best model at epoch {epoch + 1} with val_loss {best_loss:.4f}")
                best_model_path = os.path.join(outputs_dir, f"classifier_best_models_for_task_{task_id}")
                if not os.path.exists(best_model_path):
                    os.makedirs(best_model_path, exist_ok=True)
                # 保存最优模型
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                    },
                    os.path.join(best_model_path, f"best_model_{task_id}.pth"),
                )

        save_model_path = os.path.join(outputs_dir, f"classifier_model_for_task_{task_id}")
        if not os.path.exists(save_model_path):
            os.makedirs(save_model_path, exist_ok=True)
        if (epoch + 1) % 10 == 0 or (epoch + 1) == n_epochs:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                },
                os.path.join(
                    save_model_path, f"main_model_epoch_{epoch + 1}.pth"
                ),
            )



if __name__ == "__main__":

    args = get_parser().parse_args()

    parser = get_parser()
    diff_opt, diff_unknown = parser.parse_known_args()
    
    num_tasks = args.cl_num_tasks
    num_classes = args.cl_num_classes
    num_classes_per_task = num_classes // num_tasks
    main_epochs = args.classifier_main_epochs
    device = torch.device(f"cuda:0" if torch.cuda.is_available() else "cpu")

    model_urls = {
        "alexnet": "https://download.pytorch.org/models/alexnet-owt-4df8aa71.pth",
    }

    output_dir = args.cl_output_dir

    # ============================================================================

    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # 数据加载和划分
    train_transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
    )

    test_transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
    )

    # 初始化主模型和生成器
    init_main_model: AlexNet = MainModel(
        pretrained=True, progress=True, num_classes=num_classes_per_task
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    # 持续学习循环
    init_num_classes = num_classes_per_task  # 初始任务主模型的类别数
    

    # =========== 持续学习 ===========
    for task_id in range(1,num_tasks+1):
        print(f"Training on Task {task_id}")

        # =========== 准备学习新任务 ===========
        current_num_classes = init_num_classes
        if task_id >= 2:
            # 更新当前任务的类别数
            current_num_classes = task_id * num_classes_per_task
            pre_main_model = expand_model_output(init_main_model, current_num_classes-num_classes_per_task)
            pre_checkpoint = torch.load(
                os.path.join(output_dir, f"classifier_model_for_task_{task_id-1}/main_model_epoch_{main_epochs}.pth")
            )
            pre_main_model.load_state_dict(pre_checkpoint["model_state_dict"])
            current_main_model = expand_model_output(pre_main_model, current_num_classes).to(device)
            train_dataset = TrainDataset(
                data_root=f"/data3/zbh/CL/data/{args.name}/train",
                task_id=task_id,
                num_classes_per_task=num_classes_per_task,
                generated_data_root=f"/data3/zbh/CL/{args.name}_generated",
                transform=train_transform
            )
        else:
            current_main_model = init_main_model.to(device)
            train_dataset = TrainDataset(
                data_root=f"/data3/zbh/CL/data/{args.name}/train",
                task_id=task_id,
                num_classes_per_task=num_classes_per_task,
                generated_data_root=None,
                transform=train_transform
            )
        
        val_dataset = ValidationDataset(
            data_root=f"/data3/zbh/CL/data/{args.name}/val",
            task_id=task_id,
            num_classes_per_task=num_classes_per_task,
            transform=test_transform
        )
        
        test_dataset = ValidationDataset(
            data_root=f"/data3/zbh/CL/data/{args.name}/test",
            task_id=task_id,
            num_classes_per_task=num_classes_per_task,
            transform=test_transform
        )
        all_train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True)

        all_val_dataloader = DataLoader(val_dataset, batch_size=64, shuffle=True)

        all_test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=True)

        # =========== 学习新任务 ===========
        
        main_optimizer = optim.Adam(current_main_model.parameters(), lr=0.00001)

        # 初始化学习率调度器
        scheduler = ReduceLROnPlateau(
            main_optimizer, mode="max", factor=0.3, patience=5, verbose=True
        )

        # 1. 训练分类模型
        train_main_model(
            current_main_model,
            main_optimizer,
            criterion,
            scheduler,
            all_train_dataloader,
            all_val_dataloader,
            main_epochs,
            task_id,
            output_dir,
        )

        # 2. 训练生成模型
        # 训练生成器，结合旧任务生成的数据
        # 重新初始化生成器
        diff_opt.resume_from_checkpoint = None
        if os.path.exists(os.path.join(output_dir, f"ldm_checkpoints_for_task_{task_id}")):
            diff_opt.resume_from_checkpoint = os.path.join(output_dir, f"ldm_checkpoints_for_task_{task_id}/now_{args.name}/checkpoints/last.ckpt")
        diff_opt.logdir = os.path.join(output_dir, f"ldm_checkpoints_for_task_{task_id}")
        generator, data = Generator_and_Data(num_class=current_num_classes, task_id=task_id, data_name=args.name)
        train_generator_with_replay(diff_opt, diff_unknown, generator, data)


        # 采样并保存生成的数据
        # 每个类别生成 100 个样本
        if not os.path.exists(f"{args.name}_generated/samples_util_task_{task_id}"):
            sample_and_save_images(
                ldm_model=generator, 
                model_ckpt_path=os.path.join(args.cl_output_dir, f"ldm_checkpoints_for_task_{task_id}/now_{args.name}/checkpoints/last.ckpt"),
                class_idx=val_dataset.all_class_to_idx, 
                main_model_path=os.path.join(args.cl_output_dir, f"classifier_model_for_task_{task_id}/main_model_epoch_100.pth"), 
                sample_dir=f"{args.name}_generated/samples_util_task_{task_id}",
                n_samples_per_class=args.n_samples_per_class, 
                top_k=args.top_k
            )

        # 测试模型
        
