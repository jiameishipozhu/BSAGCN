import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import random
import torchvision.transforms as transforms

class DualStreamDataset(Dataset):
    def __init__(self, data_path, transform_mel=None, transform_mfcc=None, nb_classes=6, test_speaker=None, mode='train'):
        """
        适用于 LOSO 策略的双流特征数据集
        :param data_path: 合并后的数据集根目录 (应包含 casia_mel 和 casia_mfcc 文件夹)
        :param transform_mel: casia_mel 的转换操作
        :param transform_mfcc: casia_mfcc 的转换操作
        :param nb_classes: 类别数量 (CASIA 默认为 6)
        :param test_speaker: 当前作为测试集的说话人名称 (如 'zhangsan')
        :param mode: 'train' 或 'val'，用于控制数据划分和数据增强
        """
        super().__init__()
        self.mel_dir = os.path.join(data_path, 'casia_mel')
        self.mfcc_dir = os.path.join(data_path, 'casia_mfcc')
        self.transform_mel = transform_mel
        self.transform_mfcc = transform_mfcc
        self.test_speaker = test_speaker
        self.mode = mode
        
        # 确保目录存在
        if not os.path.exists(self.mel_dir) or not os.path.exists(self.mfcc_dir):
            raise FileNotFoundError(f"特征目录不存在，请检查 {data_path} 下是否包含 casia_mel 和 casia_mfcc")

        # 针对 CASIA 数据集的固定 6 分类映射字典
        self.class_to_idx = {
            "angry": 0, 
            "fear": 1, 
            "happy": 2,
            "neutral": 3, 
            "sad": 4, 
            "surprise": 5
        }
        
        if nb_classes != 6:
            print(f"⚠️ 警告: 当前指定的 nb_classes={nb_classes}，但使用的数据集是默认 6 分类的 CASIA。")

        # 初始化存储列表
        self.data = []
        self._filter_samples()

    def _filter_samples(self):
        """
        遍历所有图片，并根据说话人和 mode (train/val) 动态划分数据集
        """
        classes = os.listdir(self.mel_dir)
        
        for class_name in classes:
            if class_name not in self.class_to_idx:
                continue
                
            class_path_mel = os.path.join(self.mel_dir, class_name)
            class_path_mfcc = os.path.join(self.mfcc_dir, class_name)
            
            if not os.path.isdir(class_path_mel):
                continue
                
            mel_files = os.listdir(class_path_mel)
            
            for file_name in mel_files:
                if not file_name.endswith('.png'):
                    continue
                
                # 假设文件命名格式为: 说话人_编号.png
                speaker_id = file_name.split('_')[0]
                
                # LOSO 核心逻辑判定
                is_test_speaker = (speaker_id == self.test_speaker)
                
                # 训练模式排查测试者，验证模式只保留测试者
                if (self.mode == 'train' and not is_test_speaker) or \
                   (self.mode == 'val' and is_test_speaker):
                    
                    mel_path = os.path.join(class_path_mel, file_name)
                    # CASIA中 mel 和 mfcc 的图片名称通常是一一对应且相同的
                    mfcc_path = os.path.join(class_path_mfcc, file_name)
                    
                    if os.path.exists(mfcc_path):
                        self.data.append((mel_path, mfcc_path, self.class_to_idx[class_name]))
                    else:
                        print(f"⚠️ 找不到对应的 MFCC 文件: {mfcc_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """
        获取单个样本，返回格式为 (samples, targets)
        其中 samples 是经过 torch.stack 堆叠的 (mel, mfcc) 张量
        """
        mel_path, mfcc_path, label = self.data[idx]
        
        # 加载图像为 3 通道 (适配 ViT)
        mel_img = Image.open(mel_path).convert('RGB')
        mfcc_img = Image.open(mfcc_path).convert('RGB')
        
        # 同步的数据增强：仅在训练模式下进行随机翻转
        if self.mode == 'train':
            random_seed = random.randint(0, 99999)
            random.seed(random_seed)
            if random.random() < 0.5:
                mel_img = transforms.functional.hflip(mel_img)
                mfcc_img = transforms.functional.hflip(mfcc_img)

        # 应用 Transform (转 Tensor 及 Normalize)
        if self.transform_mel:
            mel_img = self.transform_mel(mel_img)
        if self.transform_mfcc:
            mfcc_img = self.transform_mfcc(mfcc_img)

        # 将双流特征堆叠在一个 Tensor 中
        # 如果 transform 后形状为 [3, H, W]，stack 后为 [2, 3, H, W]
        samples = torch.stack((mel_img, mfcc_img))
        targets = label

        return samples, targets