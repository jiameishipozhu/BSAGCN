import torch
import torch.nn as nn
import torch.nn.functional as F
from GCN import AdjacencyMatrixLayer, GCNLayer
from BiLevelAttention import BiLevelRoutingAttention_nchw


# =========================
# 基础 MLP
# =========================
class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.5):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x


# =========================
# 主模型
# =========================
class DualModel(nn.Module):
    def __init__(self, model_frame, model_flow, args):
        super().__init__()

        # backbone
        self.model_frame = model_frame
        self.model_flow = model_flow

        # adjacency
        self.adj_frame = AdjacencyMatrixLayer()
        self.adj_flow = AdjacencyMatrixLayer()

        # GCN（各自模态，不再交叉）
        self.gcn_frame = GCNLayer(768, 384)
        self.gcn_flow = GCNLayer(768, 384)

        # channel projection for attention
        self.channel_proj = nn.Sequential(
            nn.Conv2d(4, 384, kernel_size=1),
            nn.GELU(),
        )

        # attention
        self.attention = BiLevelRoutingAttention_nchw(
            dim=384,
            num_heads=8,
            n_win=5,
            topk=3,
            side_dwconv=0,
            auto_pad=False,
            attn_backend="torch",
        )

        # normalization
        self.attn_norm = nn.BatchNorm2d(384)
        self.fusion_norm = nn.LayerNorm(768 * 2 + 384)

        # classifier
        self.classifier = MLP(
            in_dim=192,
            hidden_dim=384,
            out_dim=args.nb_classes,
            dropout=0.5,
        )

    # =========================
    # attention fusion
    # =========================
    def attention_fusion(self, gcn1, gcn2, gcn3, gcn4):
        """
        feat_frame / feat_flow: [B, 384]
        """
        B, C = gcn1.shape

        # 动态 reshape（避免硬编码）
        H, W = 16, 24
        feat = torch.stack([gcn1, gcn2, gcn3, gcn4], dim=1)  # [B, 2, C]
        feat = feat.view(B, 4, H, W)


        feat = self.channel_proj(feat)          # [B, 384, H, W]
        feat = self.attn_norm(feat)
        feat = self.attention(feat)             # [B, 384, H, W]

        # 全局池化
        feat = feat.mean(dim=[2, 3])             # [B, 384]

        return feat

    # =========================
    # forward
    # =========================
    def forward(self, frames, flows):
        # backbone
        feat_frame = self.model_frame(frames)    # [B, 768]
        feat_flow = self.model_flow(flows)       # [B, 768]

        # adjacency
        adj_frame = self.adj_frame(feat_frame)
        adj_flow = self.adj_flow(feat_flow)

        # GCN
        gcn1 = self.gcn_frame(adj_frame, feat_flow).flatten(1)  # [B, 384]
        gcn2 = self.gcn_flow(adj_flow, feat_frame).flatten(1)      # [B, 384]
        gcn3 = self.gcn_frame(adj_frame, feat_frame).flatten(1)
        gcn4 = self.gcn_frame(adj_flow, feat_flow).flatten(1)
        # attention fusion
        attn_feat = self.attention_fusion(gcn1, gcn2, gcn3, gcn4)        # [B, 192]

        # classifier
        out = self.classifier(attn_feat)

        return out
