import torch
import torch.nn as nn
import torch.nn.functional as F
import math
#   归一化邻接矩阵层
class AdjacencyMatrixLayer(nn.Module):
    def __init__(self):
        super(AdjacencyMatrixLayer, self).__init__()

    def forward(self, x):
        # x: 输入向量，形状为 (N, D)，N 是样本数量，D 是特征维度

        # 计算邻接矩阵（使用余弦相似度或简单的邻接关系）
        # 这里我们使用简单的欧几里得距离作为相似度
        similarity_matrix = torch.cdist(x, x, p=2)
        
        # 生成邻接矩阵（阈值化）
        adjacency_matrix = (similarity_matrix < 1.0).float()  # 使用阈值1.0，形成邻接关系

        # 计算度矩阵 D
        degree_matrix = adjacency_matrix.sum(dim=1)  # 计算每个节点的度

        # 归一化度矩阵 D^(-1/2)
        degree_matrix_inv_sqrt = degree_matrix.pow(-0.5)  # D^(-1/2)

        # 生成归一化邻接矩阵
        normalized_adjacency = degree_matrix_inv_sqrt.view(-1, 1) * adjacency_matrix * degree_matrix_inv_sqrt.view(1, -1)

        return normalized_adjacency

class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GCNLayer, self).__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features)) 

    def forward(self, adjacency, features):
        # 计算归一化的邻接矩阵
        degree_matrix = adjacency.sum(dim=1)
        degree_matrix_inv_sqrt = degree_matrix.pow(-0.5)
        degree_matrix_inv_sqrt[degree_matrix_inv_sqrt == float('inf')] = 0  # 避免除以零
        adjacency = degree_matrix_inv_sqrt.view(-1, 1) * adjacency * degree_matrix_inv_sqrt.view(1, -1)

        # GCN 更新
        out = torch.matmul(adjacency, features)
        out = torch.matmul(out, self.weight)
        return out