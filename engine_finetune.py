
# # --------------------------------------------------------
# import math
# import sys
# import torch
# # 新增导入（必须添加在文件头部）
# import numpy as np
# import util.misc as misc
# import util.lr_sched as lr_sched
# from typing import Iterable, Optional
# from timm.data import Mixup
# from timm.utils import accuracy
# from sklearn.metrics import f1_score
# from GradCam import GradCAM
# import os
# import matplotlib.pyplot as plt
# from sklearn.metrics import f1_score, confusion_matrix
# # 训练一轮
# def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
#                     data_loader: Iterable, optimizer: torch.optim.Optimizer,
#                     device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
#                     mixup_fn: Optional[Mixup] = None, log_writer=None,
#                     args=None):
    
#     model.train(True)
#     metric_logger = misc.MetricLogger(delimiter="  ") # 初始化一个日志类并指定分隔符
#     metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}')) 
#     header = 'Epoch: [{}]'.format(epoch)
#     print_freq = 20

#     # 初始化存储容器
#     all_preds = []
#     all_targets = []

#     accum_iter = args.accum_iter # 梯度累计次数
#     optimizer.zero_grad() # 优化器归零

#     if log_writer is not None:#日志写入器不为空
#         print('log_dir: {}'.format(log_writer.log_dir))#打印日志写入位置的信息

#     for data_iter_step, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

#         # 进行梯度累积时，根据当前的迭代步数和周期数动态调整学习率。
#         # data_iter_step指已经迭代的轮次，accum_iter是设置好的累计梯度轮数，accum_iter默认为1，也就是说每次迭代厚都会更新lr(学习率)
#         if data_iter_step % accum_iter == 0:
#             lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)#调用函数动态更新学习率

#         samples = samples.to(device, non_blocking=True)
#         targets = targets.to(device, non_blocking=True)
        
#         frames = samples[:, 0, :, :, :]  # 获取峰值帧 #32 3 224 224
#         flows = samples[:, 1, :, :, :]   # 获取光流图 #32 3 224 224

#         with torch.amp.autocast(args.device):
#             outputs = model.forward(frames,flows)
#             loss = criterion(outputs, targets)
#         loss_value = loss.item()
#         loss /= accum_iter
#         loss_scaler(loss, optimizer, clip_grad=max_norm,
#                     parameters=model.parameters(), create_graph=False,
#                     update_grad=(data_iter_step + 1) % accum_iter == 0)
#         if (data_iter_step + 1) % accum_iter == 0:
#             optimizer.zero_grad()

#         torch.cuda.synchronize()

#         metric_logger.update(loss=loss_value)
#         min_lr = 10.
#         max_lr = 0.
#         for group in optimizer.param_groups:
#             min_lr = min(min_lr, group["lr"])
#             max_lr = max(max_lr, group["lr"])

#         metric_logger.update(lr=max_lr)

#         loss_value_reduce = misc.all_reduce_mean(loss_value)
#         if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
#             """ 
#             We use epoch_1000x as the x-axis in tensorboard.
#             This calibrates different curves when batch size changes.
#             """
#             epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
#             log_writer.add_scalar('loss', loss_value_reduce, epoch_1000x)
#             log_writer.add_scalar('lr', max_lr, epoch_1000x)
#     print("Averaged stats:", metric_logger)

#     #返回metric_logger.meters()记录的指标及其对应的全局平均值
#     return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

# #绘制混淆矩阵
# def plot_confusion_matrix(cm,
#                           class_names,
#                           save_path=None,
#                           normalize=False,
#                           title='Confusion Matrix'):
#     """
#     cm: numpy.ndarray, shape [num_classes, num_classes]
#     class_names: 类别名称列表
#     save_path: 保存路径，如 'output/confusion_matrix.png'
#     normalize: 是否按行归一化
#     """
#     cm_to_show = cm.astype(np.float64)

#     if normalize:
#         row_sum = cm_to_show.sum(axis=1, keepdims=True)
#         row_sum[row_sum == 0] = 1.0
#         cm_to_show = cm_to_show / row_sum

#     fig, ax = plt.subplots(figsize=(8, 6))
#     im = ax.imshow(cm_to_show, interpolation='nearest', cmap=plt.cm.Blues)
#     ax.figure.colorbar(im, ax=ax)

#     ax.set(
#         xticks=np.arange(len(class_names)),
#         yticks=np.arange(len(class_names)),
#         xticklabels=class_names,
#         yticklabels=class_names,
#         title=title,
#         ylabel='True label',
#         xlabel='Predicted label'
#     )

#     plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

#     thresh = cm_to_show.max() / 2.0 if cm_to_show.size > 0 else 0.5
#     value_format = '.2f' if normalize else 'd'

#     for i in range(cm_to_show.shape[0]):
#         for j in range(cm_to_show.shape[1]):
#             text_value = format(cm_to_show[i, j], value_format)
#             ax.text(
#                 j, i, text_value,
#                 ha="center", va="center",
#                 color="white" if cm_to_show[i, j] > thresh else "black"
#             )

#     fig.tight_layout()

#     if save_path is not None:
#         save_dir = os.path.dirname(save_path)
#         if save_dir != "":
#             os.makedirs(save_dir, exist_ok=True)
#         plt.savefig(save_path, dpi=300, bbox_inches='tight')
#         print(f"Confusion matrix saved to: {save_path}")

#     plt.close(fig)

# @torch.no_grad()
# def evaluate(data_loader, model, device,args):
#     # 初始化存储容器
#     all_preds = []
#     all_targets = []    
#     criterion = torch.nn.CrossEntropyLoss()

#     metric_logger = misc.MetricLogger(delimiter="  ")
#     header = 'Test:'

#     # switch to evaluation mode
#     model.eval()

#     for batch in metric_logger.log_every(data_loader, 10, header):
#         images = batch[0]#获取当前批次的输入图像。
#         target = batch[-1]#获取当前批次的目标标签，假设标签是批次中的最后一项。
#         images = images.to(device, non_blocking=True)
#         target = target.to(device, non_blocking=True)

#         frames = images[:, 0, :, :, :]  # 获取峰值帧
#         flows = images[:, 1, :, :, :]   # 获取光流图

#         # compute output
#         with torch.amp.autocast('cuda'):
#             output = model(frames,flows)
#             loss = criterion(output, target)

#         model.eval()                

#         preds = torch.argmax(output, dim=1)
#         # 收集每一个batch的预测值和真实标签,epoch结束后来计算当前epoch的F1
#         all_preds.append(preds.detach().cpu().numpy())
#         all_targets.append(target.detach().cpu().numpy())    
        
#         acc1,_ = accuracy(output, target, topk=(1, 5))
        
#         batch_size = images.shape[0]
#         metric_logger.update(loss=loss.item())
#         metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
        

#     # gather the stats from all processes
#     metric_logger.synchronize_between_processes()
#     if len(all_preds) > 0 and len(all_targets) > 0:
#         all_preds_np = np.concatenate(all_preds)
#         all_targets_np = np.concatenate(all_targets)

#         #计算F1分数并保存到metric_logger中
#         f1 = f1_score(all_targets_np, all_preds_np, average='macro')
#         metric_logger.meters['testF1'].update(f1,n=1)
#         #计算每个类别的准确率并记录        
#         correct_counts = np.zeros(args.nb_classes)  # 每个类别预测正确的样本数
#         total_counts = np.zeros(args.nb_classes)    # 每个类别的总样本数
#         # 遍历所有样本
#         for pred, target in zip(all_preds_np, all_targets_np):
#             total_counts[target] += 1  # 更新当前类别的总样本数
#             if pred == target:
#                 correct_counts[target] += 1  # 更新当前类别预测正确的样本数
#         # 计算每个类别的准确率并写入到metric_logger中
#         class_accuracies = correct_counts / total_counts
#         for class_id in range(args.nb_classes):
#             metric_logger.meters[f'Class_{class_id}'].update(class_accuracies[class_id],n=1)
    
#     print("Test Averaged stats:", metric_logger)
#     return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------
import os
import math
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt

import util.misc as misc
import util.lr_sched as lr_sched

from typing import Iterable, Optional
from timm.data import Mixup
from timm.utils import accuracy
from sklearn.metrics import f1_score, confusion_matrix
from GradCam import GradCAM


def plot_confusion_matrix_normalized(cm,
                                     class_names,
                                     save_path=None,
                                     title='Normalized Confusion Matrix'):
    """
    只绘制并保存归一化混淆矩阵
    cm: numpy.ndarray, shape [num_classes, num_classes]
    class_names: 类别名称列表
    save_path: 保存路径
    """
    cm = cm.astype(np.float64)
    row_sum = cm.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    cm_norm = cm / row_sum

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm_norm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel='True label',
        xlabel='Predicted label'
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm_norm.max() / 2.0 if cm_norm.size > 0 else 0.5
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            ax.text(
                j, i, f"{cm_norm[i, j]:.2f}",
                ha="center", va="center",
                color="white" if cm_norm[i, j] > thresh else "black"
            )

    fig.tight_layout()

    if save_path is not None:
        save_dir = os.path.dirname(save_path)
        if save_dir != "":
            os.makedirs(save_dir, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Normalized confusion matrix saved to: {save_path}")

    plt.close(fig)


# 训练一轮
def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    mixup_fn: Optional[Mixup] = None, log_writer=None,
                    args=None):

    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    accum_iter = args.accum_iter
    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        # 梯度累积时，动态调整学习率
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(
                optimizer,
                data_iter_step / len(data_loader) + epoch,
                args
            )

        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        frames = samples[:, 0, :, :, :]  # 峰值帧
        flows = samples[:, 1, :, :, :]   # 光流图

        with torch.amp.autocast(args.device):
            outputs = model.forward(frames, flows)
            loss = criterion(outputs, targets)

        loss_value = loss.item()
        loss /= accum_iter

        loss_scaler(
            loss, optimizer, clip_grad=max_norm,
            parameters=model.parameters(), create_graph=False,
            update_grad=(data_iter_step + 1) % accum_iter == 0
        )

        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)

        min_lr = 10.
        max_lr = 0.
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])

        metric_logger.update(lr=max_lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """
            We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', max_lr, epoch_1000x)

    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


import os
import numpy as np
import torch
from sklearn.metrics import f1_score, confusion_matrix
import util.misc as misc
# from util.accuracy import accuracy  # 假设你原本有导入
# from util.plots import plot_confusion_matrix_normalized # 假设你原本有导入

@torch.no_grad()
def evaluate(data_loader, model, device, args, epoch=None, class_names=None, save_cm=True, test_speaker=None):
    all_preds = []
    all_targets = []
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Test:'

    model.eval()

    for batch in metric_logger.log_every(data_loader, 10, header):
        images = batch[0]
        target = batch[-1]

        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        frames = images[:, 0, :, :, :]
        flows = images[:, 1, :, :, :]

        with torch.amp.autocast('cuda'):
            output = model(frames, flows)
            loss = criterion(output, target)

        preds = torch.argmax(output, dim=1)

        all_preds.append(preds.detach().cpu().numpy())
        all_targets.append(target.detach().cpu().numpy())

        # 假设 accuracy 是你自定义或引用的函数
        acc1, _ = accuracy(output, target, topk=(1, 5))

        batch_size = images.shape[0]
        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)

    metric_logger.synchronize_between_processes()

    if len(all_preds) > 0 and len(all_targets) > 0:
        all_preds_np = np.concatenate(all_preds)
        all_targets_np = np.concatenate(all_targets)

        # F1
        f1 = f1_score(all_targets_np, all_preds_np, average='macro')
        metric_logger.meters['testF1'].update(f1, n=1)

        # 每个类别准确率
        correct_counts = np.zeros(args.nb_classes)
        total_counts = np.zeros(args.nb_classes)

        for pred, target in zip(all_preds_np, all_targets_np):
            total_counts[target] += 1
            if pred == target:
                correct_counts[target] += 1

        class_accuracies = correct_counts / np.clip(total_counts, a_min=1, a_max=None)
        for class_id in range(args.nb_classes):
            metric_logger.meters[f'Class_{class_id}'].update(class_accuracies[class_id], n=1)

        # 混淆矩阵
        cm = confusion_matrix(
            all_targets_np,
            all_preds_np,
            labels=np.arange(args.nb_classes)
        )

        print("Confusion Matrix:")
        print(cm)

        # 默认类别名
        if class_names is None:
            class_names = [f"Class_{i}" for i in range(args.nb_classes)]

        # --- 修改这里的保存逻辑 ---
        if save_cm:
            print(f" ---> [Debug] 准备保存混淆矩阵, 当前 test_speaker 变量为: {test_speaker}")
            # 基础输出目录
            base_output_dir = args.output_dir if hasattr(args, 'output_dir') else '.'
            
            # 如果传入了 test_speaker，则为其创建一个子文件夹 (如: fold_zhangsan)
            if test_speaker is not None:
                output_dir = os.path.join(base_output_dir, f'fold_{test_speaker}')
            else:
                output_dir = base_output_dir
                
            os.makedirs(output_dir, exist_ok=True)

            # 动态生成文件名
            if epoch is None:
                file_name = 'confusion_matrix_norm.png'
            else:
                file_name = f'confusion_matrix_norm_epoch_{epoch:03d}.png'
                
            cm_norm_save_path = os.path.join(output_dir, file_name)

            plot_confusion_matrix_normalized(
                cm=cm,
                class_names=class_names,
                save_path=cm_norm_save_path,
                title=f'Normalized CM (Speaker: {test_speaker})' if test_speaker else 'Normalized Confusion Matrix'
            )

    print("Test Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}