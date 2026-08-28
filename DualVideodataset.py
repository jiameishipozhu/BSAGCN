import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import random
import torchvision.transforms as transforms  # 确保导入了 transforms

class DualVideoDataset(Dataset):
    def __init__(self, frame_dir, flow_dir, transform_frame=None, transform_flow=None, nb_classes=4):
        """
        :param frame_dir: 存放峰值帧的目录  /train/frames
        :param flow_dir: 存放光流图的目录   /train/flows
        :param transform_frame: 可选的转换操作    transform_frame
        :param transform_flow: 可选的转换操作    transform_flow
        :classes :进行的是几分类操作
        """
        super().__init__()
        self.frame_dir = frame_dir
        self.flow_dir = flow_dir
        self.transform_frame = transform_frame
        self.transform_flow = transform_flow
        
        # 获取类别和索引的映射字典
        self.classes = os.listdir(frame_dir)
        # 1. 先确保目录存在
        if not os.path.exists(frame_dir):
            raise FileNotFoundError(f"frame_dir 不存在: {frame_dir}")

        # 2. 获取类别
        self.classes = os.listdir(frame_dir)
        print(f"Debug: classes = {self.classes}")

        # 3. 明确设置 class_to_idx
        self.class_to_idx = {"angry": 0, "fear": 1, "happy": 2,
                             "neutral": 3, "sad": 4, "surprise": 5}
        print(f"Debug: class_to_idx = {self.class_to_idx}")

        # 4. 检查映射是否匹配
        for cls in self.classes:
            if cls not in self.class_to_idx:
                print(f"警告: 类别 '{cls}' 不在 class_to_idx 中")
                
        if  nb_classes == 4:
            self.class_to_idx = {"1peace": 0, "2cry": 1, "3pain1": 2, "4pain2": 3}
        elif nb_classes == 3:
            self.class_to_idx = {"1peace": 0, "2cry": 1, "3pain1": 2, "4pain2": 2}
        elif nb_classes == 2:
            self.class_to_idx = {"1peace": 0, "2cry": 0, "3pain1": 1, "4pain2": 1}
        else:
            print("类别的数量错误，必须是2，3，4中的某一个！")


        # 初始化一个用来存储所有数据的列表
        self.data = []

        # 构建数据列表，数据格式:  峰值帧路径,光流图路径,索引标签
        for class_name in self.classes:
            class_path_frames = os.path.join(frame_dir, class_name)
            class_path_flows = os.path.join(flow_dir, class_name)
            frame_files = os.listdir(class_path_frames)
            
            for frame_file in frame_files:
                # 跑vfenp打开这个注释
                # flow_file = frame_file  # 光流和峰值帧的名字相同
                # 跑babypainyuyin打开这个注释
                flow_file = frame_file.replace("spectrogram","mfcc")
                self.data.append((os.path.join(class_path_frames, frame_file),
                                  os.path.join(class_path_flows, flow_file), 
                                  self.class_to_idx[class_name]))  # 使用索引作为标签

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """
        idx：表示要取数据集中的第几个样本
        """
        frame_path, flow_path, label = self.data[idx]
        
        # 加载图像
        frame = Image.open(frame_path).convert('RGB') #跑babyPain视频库用这个
        flow = Image.open(flow_path).convert('RGB')  # 跑babyPain视频库用这个
        
        # 设置随机种子
        random_seed = random.randint(0, 99999)
        random.seed(random_seed)

        # 应用随机水平翻转
        if random.random() < 0.5:  # 50% 的概率进行翻转
            frame = transforms.functional.hflip(frame)
            flow = transforms.functional.hflip(flow)

        # 应用转换
        if self.transform_frame:
            frame = self.transform_frame(frame)
        if self.transform_flow:
            flow = self.transform_flow(flow)

        # 将图像和标签打包为一个样本
        samples = torch.stack((frame, flow))  # 将两个样本堆叠在一起
        targets = label  # 标签仍然是整数

        return samples, targets  # 返回格式为 (samples, targets)