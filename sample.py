import torch
from omegaconf import OmegaConf
import numpy as np 
from tqdm import tqdm
from collections import defaultdict
from typing import Dict, List, Tuple
from PIL import Image
from einops import rearrange
from torchvision.utils import make_grid
from torchvision.utils import save_image
import torch.nn.functional as F
from torchvision.models import alexnet
from torchvision import transforms
import argparse

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "6"

from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler

# 解析命令行参数
def parse_args():
    parser = argparse.ArgumentParser(description="运行采样和筛选图像的脚本")
    parser.add_argument("--model_config_path", type=str, required=True, help="模型配置文件路径")
    parser.add_argument("--model_ckpt_path", type=str, required=True, help="模型权重文件路径")
    parser.add_argument("--data_dir", type=str, required=True, help="任务数据集路径")
    parser.add_argument("--main_model_path", type=str, required=True, help="主分类模型权重路径")
    parser.add_argument("--output_dir", type=str, required=True, help="筛选后图像的保存路径")
    parser.add_argument("--n_samples_per_class", type=int, default=500, help="每个类别生成的样本数量")
    parser.add_argument("--top_k", type=int, default=500, help="筛选前topk样本数量")
    return parser.parse_args()


def load_model_from_config(model, ckpt):
    print(f"Loading model from {ckpt}")
    pl_sd = torch.load(ckpt)#, map_location="cpu")
    sd = pl_sd["state_dict"]
    m, u = model.load_state_dict(sd, strict=False)
    model.cuda()
    model.eval()
    return model


def get_model(model, model_ckpt_path):
    model = load_model_from_config(model, model_ckpt_path)
    return model


def filter_images_topk_true(
    model: torch.nn.Module,
    samples_dict: Dict[int, List[torch.Tensor]],
    device: str,
    confidence_threshold: float = 0.9,
    batch_size: int = 32,
    top_k: int = 90  # 每个类别保留的样本数量
) -> Dict[int, List[torch.Tensor]]:
    """
    使用场景分类模型筛选生成图像，仅保留分类正确且概率最高的样本。
    如果符合条件的样本不足 top_k，则从原始样本中按照概率最大准则补充。
    """
    # 确保模型在评估模式并转移到指定设备
    model.to(device)
    model.eval()
    
    # 结果字典：保存符合要求的图像
    filtered_results = {class_key: [] for class_key in samples_dict.keys()}
    
    print(f"开始分类筛选{sum(len(imgs) for imgs in samples_dict.values())}张图像...")
    
    # 遍历每个目标类别
    for target_class, img_list in samples_dict.items():
        # 按批次处理当前类别的所有图像
        all_class_samples = []  # 用于存储当前类别的所有符合条件的样本
        all_probs = []  # 用于存储所有样本的概率和索引
        for i in tqdm(range(0, len(img_list[0]), batch_size), 
                     desc=f"筛选'{target_class}'图像"):
            batch = img_list[0][i:i+batch_size].to(device)
            
            # 模型推理
            with torch.no_grad():
                logits = model(batch)
                probs = F.softmax(logits, dim=1)
                
                # 获取每个样本的最高概率和对应的索引
                max_probs, max_indices = torch.max(probs, dim=1)
            
            # 筛选符合条件的图像
            for j, (prob, idx) in enumerate(zip(max_probs, max_indices)):
                # 保存所有样本的概率和索引
                all_probs.append((batch[j].cpu(), prob.item(), idx.item()))
                # 检查分类是否匹配且置信度达标
                if idx.item() == target_class and prob.item() >= confidence_threshold:
                    # 保存符合条件的图像及其置信度
                    all_class_samples.append((batch[j].cpu(), prob.item()))
        
        # 对符合条件的样本按置信度排序，并保留前 top_k 个
        all_class_samples = sorted(all_class_samples, key=lambda x: x[1], reverse=True)[:top_k]
        filtered_results[target_class] = [sample[0] for sample in all_class_samples]
        
        # 如果符合条件的样本不足 top_k，从原始样本中按照概率最大准则补充
        if len(filtered_results[target_class]) < top_k:
            remaining_count = top_k - len(filtered_results[target_class])
            # 从所有样本中筛选未被选中的样本
            unused_samples = [
                (img, prob, idx) for img, prob, idx in all_probs
                if idx == target_class and not any(torch.equal(img, existing_img) for existing_img in filtered_results[target_class])
            ]
            # 按概率从高到低排序
            unused_samples = sorted(unused_samples, key=lambda x: x[1], reverse=True)
            # 补充样本
            for img, prob, idx in unused_samples[:remaining_count]:
                filtered_results[target_class].append(img)
    
    # 打印筛选结果
    total_input = sum(len(imgs[0]) for imgs in samples_dict.values())
    total_output = sum(len(imgs) for imgs in filtered_results.values())
    print(f"筛选完成！原始图像: {total_input}，保留图像: {total_output}，保留率: {(total_output/total_input)*100:.2f}%")
    
    return filtered_results

def filter_images_topk(
    model: torch.nn.Module,
    samples_dict: Dict[int, List[torch.Tensor]],
    device: str,
    class_to_index, 
    output_dir,
    confidence_threshold: float = 0.9,
    batch_size: int = 32,
    top_k: int = 90
) -> Dict[int, List[torch.Tensor]]:
    """
    使用场景分类模型筛选生成图像，仅保留分类正确且概率最高的样本。
    如果符合条件的样本不足 top_k，则从原始样本中按照概率最大准则补充。
    """
    # 确保模型在评估模式并转移到指定设备
    model.to(device)
    model.eval()
    
    # 结果字典：保存符合要求的图像
    filtered_results = {class_key: [] for class_key in samples_dict.keys()}
    
    print(f"开始分类筛选{sum(len(imgs) for imgs in samples_dict.values())}张图像...")
    
    # 遍历每个目标类别
    for target_class, img_list in samples_dict.items():
        # 按批次处理当前类别的所有图像
        all_class_samples = []  # 用于存储当前类别的所有符合条件的样本
        all_probs = []  # 用于存储所有样本的概率和索引
        for i in tqdm(range(0, len(img_list[0]), batch_size), 
                     desc=f"筛选'{target_class}'图像"):
            batch = img_list[0][i:i+batch_size].to(device)
            
            # 模型推理
            with torch.no_grad():
                logits = model(batch)
                probs = F.softmax(logits, dim=1)
                
                class_probs = probs[:, target_class]  # 获取目标类别的概率
                
            
            # 筛选符合条件的图像
            for j, prob in enumerate(class_probs):
                # 保存所有样本的概率和索引
                # all_probs.append((batch[j].cpu(), prob.item(), j))
                # 保存符合条件的图像及其置信度
                all_class_samples.append((batch[j].cpu(), prob.item()))
        
        # 对符合条件的样本按置信度排序，并保留前 top_k 个
        all_class_samples = sorted(all_class_samples, key=lambda x: x[1], reverse=True)[:top_k]
        
        class_name = [k for k, v in class_to_index.items() if v == target_class][0]
        class_dir = os.path.join(output_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)
        
        for i, img_tensor in enumerate(all_class_samples):
            image_path = os.path.join(class_dir, f"{class_name}_{i}.png")
            save_image(img_tensor[0], image_path)
        
        
    #     filtered_results[target_class] = [sample[0] for sample in all_class_samples]
        
    
    # # 打印筛选结果
    # total_input = sum(len(imgs[0]) for imgs in samples_dict.values())
    # total_output = sum(len(imgs) for imgs in filtered_results.values())
    # print(f"筛选完成！原始图像: {total_input}，保留图像: {total_output}，保留率: {(total_output/total_input)*100:.2f}%")
    
    # return filtered_results


def filter_images_by_classification(
    model: torch.nn.Module,
    samples_dict: Dict[str, List[torch.Tensor]],
    device: str,
    confidence_threshold: float = 0.9,
    batch_size: int = 32
) -> Dict[str, List[Tuple[torch.Tensor, float]]]:
    """
    使用场景分类模型筛选生成图像，仅保留分类正确的样本
    
    参数:
        model: 训练好的PyTorch分类模型
        samples_dict: 采样样本字典 {类别名: [图像tensor, ...]}
        class_to_idx: 类别名称到索引的映射字典
        confidence_threshold: 置信度阈值 (默认0.9)
        device: 计算设备 (默认自动检测GPU)
        batch_size: 批量处理大小 (默认32)
    
    返回:
        筛选后的字典 {类别名: [(图像tensor, 置信度), ...]}
    """
    # 确保模型在评估模式并转移到指定设备
    model.to(device)
    model.eval()
    
    # 结果字典：保存符合要求的图像和置信度
    filtered_results = defaultdict(list)
    
    # 预处理转换 (根据模型训练时使用的预处理)
    preprocess = transforms.Compose(
        transforms.Normalize(mean=[0.5, 0.5, 0.5], 
                          std=[0.5, 0.5, 0.5])  # ImageNet标准化
    )
    
    print(f"开始分类筛选{sum(len(imgs) for imgs in samples_dict.values())}张图像...")
    
    # 遍历每个目标类别
    for target_class, img_list in samples_dict.items():  
        # 初始化每个类别的键为一个空列表
        if target_class not in filtered_results:
            filtered_results[target_class] = []
     
        # 按批次处理当前类别的所有图像
        for i in tqdm(range(0, len(img_list), batch_size), 
                     desc=f"筛选'{target_class}'图像"):
            batch = img_list[0][i:i+batch_size]
            
            batch = (batch - 0.5) / 0.5
            
            # 模型推理
            with torch.no_grad():
                logits = model(batch)
                probs = F.softmax(logits, dim=1)
                
                # 获取每个样本的最高概率和对应的索引
                max_probs, max_indices = torch.max(probs, dim=1)
                
            # 将结果移回CPU进行处理
            max_probs = max_probs.cpu()
            max_indices = max_indices.cpu()
            
            # 筛选符合条件的图像
            for j, (prob, idx) in enumerate(zip(max_probs, max_indices)):
                # 检查分类是否匹配且置信度达标
                if idx.item() == target_class and prob.item() >= confidence_threshold:
                    # 保存原始图像和置信度
                    filtered_results[target_class].append((batch[j].cpu(), prob.item()))
    
    # 计算并打印筛选结果
    # total_input = sum(len(imgs[0]) for imgs in samples_dict.values())
    # total_output = sum(len(imgs[0]) for imgs in filtered_results.values())
    # print(f"筛选完成！原始图像: {total_input}，保留图像: {total_output}，保留率: {(total_output/total_input)*100:.2f}%")
    
    return dict(filtered_results)

@torch.no_grad()
def sample_and_save_images(ldm_model, model_ckpt_path, class_idx, main_model_path, sample_dir, n_samples_per_class=500, top_k=500):

    os.makedirs(sample_dir, exist_ok=True)
    # model_config_path = r"configs/latent-diffusion/cin-ldm-vq-f8_ucmerced_task_1and2.yaml"
    # model_ckpt_path = r"ucmerced_task_1and2/2025-07-16T14-54-27_cin-ldm-vq-f8_ucmerced_task_1and2/checkpoints/last.ckpt"
    # sample_dir = "ucmerced_task_1and2_select_samples"
    
    model = get_model(ldm_model, model_ckpt_path)
    sampler = DDIMSampler(model)


    ddim_steps = 100
    ddim_eta = 1.0


    # 建立一个字典，key是类别，value是samples列表
    # all_samples = dict((cls, []) for cls in list(class_idx.values()))

    main_model = alexnet(pretrained=True, progress=True)
    main_model.classifier[6] = torch.nn.Linear(main_model.classifier[6].in_features, len(class_idx.keys()))
    # main_model_path = "ucmered_task_1and2_real_mainmodel/model_100.pth"
    checkpoint = torch.load(main_model_path)
    main_model.load_state_dict(checkpoint["model_state_dict"])

    with torch.no_grad():
        with model.ema_scope():
            for class_label in range(len(class_idx.keys())):
                all_samples = dict([(class_label,[])])
                print(f"rendering {n_samples_per_class} examples of class '{class_label}' in {ddim_steps} steps.")
                n_batchs = n_samples_per_class / 20
                x_samples_ddim = torch.empty([n_samples_per_class, 3, 256, 256]).to(model.device)
                for i in range(int(n_batchs)):
                    xc = torch.tensor(20*[class_label])
                    c = model.get_learned_conditioning({model.cond_stage_key: xc.to(model.device)})
                    
                    samples_ddim, _ = sampler.sample(S=ddim_steps,
                                                    conditioning=c,
                                                    batch_size=20,
                                                    shape=[4, 32, 32],
                                                    verbose=False,
                                                    eta=ddim_eta)

                    x_sample_ddim = model.decode_first_stage(samples_ddim)
                    x_sample_ddim = torch.clamp((x_sample_ddim+1.0)/2.0, 
                                                min=0.0, max=1.0)
                    x_samples_ddim[i*20:i*20+20,:,:,:] = x_sample_ddim
                all_samples[class_label].append(x_samples_ddim)
            
            # filter_images = filter_images_by_classification(main_model, all_samples, model.device, confidence_threshold=0.9, batch_size=32)
                filter_images_topk(main_model, all_samples, model.device, confidence_threshold=0.9, batch_size=32,top_k=top_k, class_to_index=class_idx, output_dir=sample_dir)
            # filter_images = filter_images_topk(main_model, all_samples, model.device, confidence_threshold=0.9, batch_size=32,top_k=args.top_k)
            
            # for class_key, images in filter_images.items():
            #     class_name = [k for k, v in class_to_index.items() if v == class_key][0]
            #     class_dir = os.path.join(sample_dir, class_name)
            #     os.makedirs(class_dir, exist_ok=True)
                
            #     for i, img_tensor in enumerate(images):
            #         image_path = os.path.join(class_dir, f"{class_name}_{i}.png")
            #         save_image(img_tensor, image_path)

            print(f"所有筛选后的图像已保存到目录: {sample_dir}")
            
            # for class_key, tensor_batch in all_samples.items():
            #     # 确保张量是 (90, 3, 256, 256) 的形状
            #     assert tensor_batch[0].shape == (n_samples_per_class, 3, 256, 256), f"Unexpected shape: {tensor_batch.shape}"
                
            #     # 获取当前class_key代表的类别名，这个时候class_keys是一个整数索引,且是字典中的values,应该是从value找key
            #     class_name = [k for k, v in class_to_index.items() if v == class_key][0]
            #     sample_dir = os.path.join(sample_dir, class_name)
            #     if not os.path.exists(sample_dir):
            #         os.makedirs(sample_dir, exist_ok=True)
            #     # 遍历每个张量 (90 个图像)
            #     for j, image_tensor in enumerate(tensor_batch[0]):
            #         # 定义保存路径
            #         image_path = os.path.join(sample_dir, f"{class_name}_{j}.png")
                    
            #         # 保存图像
            #         save_image(image_tensor, image_path)
            
            
            
            
            
# @torch.no_grad()
# def sample_and_save(
#     generator,
#     main_model,
#     num_samples_per_class,
#     num_select_samples_per_class,
#     num_classes,
#     ddim_steps,
#     ddim_eta,
#     save_dir="./sampled_data",
# ):
#     """
#     使用生成器采样数据并以 ImageFolder 格式保存。

#     Args:
#         generator (nn.Module): 生成器模型。
#         task_id (int): 当前任务的 ID。
#         num_samples_per_class (int): 每个类别生成的样本数量。
#         num_classes (int): 当前任务的类别数。
#         save_dir (str): 保存采样数据的根目录。
#     """
#     generator.eval()  # 设置生成器为评估模式
#     sampler = DDIMSampler(generator)
#     os.makedirs(save_dir, exist_ok=True)  # 创建保存目录


#     with generator.ema_scope():
#         for class_id in range(num_classes):
#             # 遍历每个类别
#             all_samples_per_class = torch.empty(num_samples_per_class, 3, 256, 256)
#             all_probs_per_class = torch.empty(num_samples_per_class, dtype=torch.float32)
            
#             class_dir = os.path.join(save_dir, f"all_samples/class_{class_id}")  #这里应该将类别名称设置为具体类的名称，而不应该是class_id
#             os.makedirs(class_dir, exist_ok=True)
            
#             select_class_dir = os.path.join(save_dir, f"select_samples/class_{class_id}")
#             if not os.path.exists(select_class_dir):
#                 os.makedirs(select_class_dir, exist_ok=True)
            
#             print(
#                 f"rendering {num_samples_per_class} examples of class '{class_id}' in {ddim_steps} steps."
#             )
            
#             for i in range(num_samples_per_class // 20):
#                 xc = torch.tensor(20 * [class_id])
#                 c = generator.get_learned_conditioning(
#                     {generator.cond_stage_key: xc.to(generator.device)}
#                 )

#                 samples_ddim, _ = sampler.sample(
#                     S=ddim_steps,
#                     conditioning=c,
#                     batch_size=20,
#                     shape=[4, 32, 32],
#                     verbose=False,
#                     eta=ddim_eta,
#                 )

#                 x_samples_ddim = generator.decode_first_stage(samples_ddim)
#                 x_samples_ddim = torch.clamp(
#                     (x_samples_ddim + 1.0) / 2.0, min=0.0, max=1.0
#                 )
#                 all_samples_per_class[i*20:(i+1)*20,:,:,:] = x_samples_ddim
                
#                 probs = main_model(x_samples_ddim)
#                 all_probs_per_class[i*20:(i+1)*20] = F.softmax(probs, dim=1)[:, class_id]


#             # 保存all_samples_per_class中的样本
#             for j, sample in enumerate(all_samples_per_class):
#                 sample_path = os.path.join(class_dir, f"sample_{j}.pt")  #样本的名称也应该是具体类的名称，而不应该是sample_{j}.pt
#                 torch.save(sample.cpu(), sample_path)
                

#             # 筛选 top-k 样本
#             topk_indices = torch.topk(all_probs_per_class, k=num_select_samples_per_class, largest=True).indices
#             selected_samples = all_samples_per_class[topk_indices]

#             # 保存筛选后的样本
#             for j, sample in enumerate(selected_samples):
#                 sample_path = os.path.join(select_class_dir, f"sample_{j}.pt")
#                 torch.save(sample.cpu(), sample_path)

#     print(f"Sampled data saved to {save_dir}")