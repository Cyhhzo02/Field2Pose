"""Dense canonical coordinate prediction."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class NOCS_Predictor(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.bins_num = cfg.bins_num
        self.dim = cfg.dim
        bin_width = 1 / self.bins_num
        half_bin_width = bin_width / 2
        bins_center = torch.linspace(start=-0.5, end=0.5 - bin_width, steps=self.bins_num).view(self.bins_num, 1)
        self.register_buffer('bins_center', bins_center + half_bin_width, persistent=False)
        self.nocs_mlp = nn.Sequential(nn.Conv1d(self.dim * 2, 512, 1), nn.BatchNorm1d(512), nn.ReLU(), nn.Conv1d(512, 512, 1), nn.BatchNorm1d(512), nn.ReLU(), nn.Conv1d(512, self.dim, 1), nn.BatchNorm1d(self.dim))
        self.self_attn_layer = SelfAttnLayer(cfg.AttnLayer)
        self.atten_mlp = nn.Sequential(nn.Conv1d(self.dim, 512, 1), nn.ReLU(), nn.Conv1d(512, 512, 1), nn.ReLU(), nn.Conv1d(512, 3 * self.bins_num, 1))
        self.pos_enc = nn.Sequential(nn.Conv1d(3, 64, 1), nn.ReLU(), nn.Conv1d(64, 128, 1), nn.ReLU(), nn.Conv1d(128, self.dim, 1))
        self.size_estimator = nn.Sequential(nn.Linear(self.dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 3))
        self.score_estimator = nn.Sequential(nn.Linear(self.dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1), nn.Sigmoid())

    def forward(self, kpt_3d, kpt_feature):
        b, kpt_num, _ = kpt_feature.shape
        kpt_pos_emb = self.pos_enc(kpt_3d.transpose(1, 2)).transpose(1, 2)
        kpt_feature = self.nocs_mlp(torch.cat([kpt_feature, kpt_pos_emb], dim=2).transpose(1, 2)).transpose(1, 2)
        kpt_feature = self.self_attn_layer(kpt_feature)
        attn = self.atten_mlp(kpt_feature.transpose(1, 2))
        attn = attn.view(b, 3, self.bins_num, kpt_num).contiguous()
        attn = F.softmax(attn, dim=2)
        attn = attn.permute(0, 3, 1, 2)
        kpt_nocs = torch.matmul(attn, self.bins_center).squeeze(-1)
        return kpt_nocs, kpt_feature

class SelfAttnBlock(nn.Module):

    def __init__(self, d_model=256, num_heads=4, dim_ffn=256, dropout=0.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout, inplace=False)
        self.dropout2 = nn.Dropout(dropout, inplace=False)
        self.ffn = nn.Sequential(nn.Linear(d_model, dim_ffn), nn.ReLU(), nn.Dropout(dropout, inplace=False), nn.Linear(dim_ffn, d_model))

    def forward(self, kpt_query):
        kpt_query2 = self.norm1(kpt_query)
        (kpt_query2, _) = self.self_attn(kpt_query2, kpt_query2, value=kpt_query2, need_weights=False, average_attn_weights=False)
        kpt_query = kpt_query + self.dropout1(kpt_query2)
        kpt_query2 = self.norm2(kpt_query)
        kpt_query2 = self.ffn(kpt_query2)
        kpt_query = kpt_query + self.dropout2(kpt_query2)
        return kpt_query

class SelfAttnLayer(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.block_num = cfg.block_num
        self.d_model = cfg.d_model
        self.num_head = cfg.num_head
        self.dim_ffn = cfg.dim_ffn
        self.attn_blocks = nn.ModuleList()
        for i in range(self.block_num):
            self.attn_blocks.append(SelfAttnBlock(d_model=self.d_model, num_heads=self.num_head, dim_ffn=self.dim_ffn, dropout=0.0))

    def forward(self, batch_kpt_query):
        for block in self.attn_blocks:
            batch_kpt_query = block(batch_kpt_query)
        return batch_kpt_query
