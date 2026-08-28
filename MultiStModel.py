import torch
import torch.nn as nn
import torch.nn.functional as F
from GCN import AdjacencyMatrixLayer,GCNLayer
from BiLevelAttention import BiLevelRoutingAttention_nchw
class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)  # 第一层
        self.relu = nn.ReLU6()                           # 激活函数
        self.fc2 = nn.Linear(hidden_size, num_classes) # 第二层

    def forward(self, x):
        out = self.fc1(x)   # 通过第一层
        out = self.relu(out) # 激活
        out = self.fc2(out)  # 通过输出层
        return out


class CrossAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        # 线性变换层，用于将输入转换为Q, K, V
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        
        # 输出线性层
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, query, key_value, key_padding_mask=None):
        """
        Args:
            query: 查询张量 [B, D]
            key_value: 键值张量 [B, D]
            key_padding_mask: 用于屏蔽无效位置的掩码 [B] (可选)
        Returns:
            输出张量 [B, D]
        """
        # 检查输入维度
        assert query.dim() == 2, f"query should be 2D tensor, got {query.dim()}D"
        assert key_value.dim() == 2, f"key_value should be 2D tensor, got {key_value.dim()}D"
        
        B, D = query.size()
        
        # 线性变换得到Q, K, V
        q = self.q_proj(query)  # [B, D]
        k = self.k_proj(key_value)  # [B, D]
        v = self.v_proj(key_value)  # [B, D]
        
        # 改变维度：拆分为多头 [B, num_heads, head_dim]
        q = q.view(B, self.num_heads, self.head_dim)  # [B, num_heads, head_dim]
        k = k.view(B, self.num_heads, self.head_dim)  # [B, num_heads, head_dim]
        v = v.view(B, self.num_heads, self.head_dim)  # [B, num_heads, head_dim]
        
        # 计算注意力分数: [B, num_heads, num_heads]
        attn_scores = torch.einsum('bhd,bhd->bh', q, k) / (self.head_dim**0.5)
        
        # 应用mask（如果提供）
        if key_padding_mask is not None:
            # 将key_padding_mask扩展为与注意力分数相同的形状
            # key_padding_mask形状：[B] -> [B, num_heads]
            mask = key_padding_mask.unsqueeze(1).expand(-1, self.num_heads)
            # 在mask为True的位置（需要被掩盖）填充一个非常小的数
            attn_scores = attn_scores.masked_fill(mask, -1e9)
        
        attn_weights = F.softmax(attn_scores, dim=-1)  # [B, num_heads]
        attn_weights = self.dropout(attn_weights)
        
        # 加权和：attn_weights [B, num_heads] * v [B, num_heads, head_dim] -> [B, num_heads, head_dim]
        output = torch.einsum('bh,bhd->bhd', attn_weights, v)
        
        # 合并多头 [B, num_heads, head_dim] -> [B, embed_dim]
        output = output.reshape(B, self.embed_dim)
        
        # 线性变换
        output = self.out_proj(output)
        
        return output

class DualStreamNet(nn.Module):
    def __init__(self,model_1,model_2,args):
        super().__init__()
        self.model_1 = model_1
        self.model_2 = model_2

        self.atten1 = CrossAttention(768,6,0.5)
        self.atten2 = CrossAttention(768,6,0.5)

        self.LayerNorm = nn.LayerNorm(768*2,1e-5,False)
        # self.LayerNorm = nn.LayerNorm(1024,1e-5,False)
        self.mlp1 = MLP(768*2,192,args.nb_classes)
        # self.mlp = MLP(1024,512,args.nb_classes)
        
        
    def forward(self,frames,flows):
        #print("frames shape:", frames.shape)  # (batch_size, C, H, W) ?
        #print("flows shape:", flows.shape)    # (batch_size, C, H, W) ?        
        #两路MAE的输出
        output1 = self.model_1(frames)
        output2 = self.model_2(flows)
        # output1 = min_max_normalize(output1)
        # output2 = min_max_normalize(output2)
        # out1 = self.atten1(output1,output2)
        # out2 = self.atten2(output2,output1)
        
        output = self.LayerNorm(torch.concat((output1,output2),dim=-1))#层归一化 
        output = min_max_normalize(output)
        output = self.mlp1(output)
        z_score_normalize(output)
        return output

def min_max_normalize(tensor):
    return (tensor - tensor.min()) / (tensor.max() - tensor.min())
def z_score_normalize(tensor):
    return (tensor - tensor.mean()) / tensor.std()