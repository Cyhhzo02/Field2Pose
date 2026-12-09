"""Semantic canonical field and observation-to-field attention."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.rotation_utils import Ortho6d2Mat

class SemanticPriorBank(nn.Module):

    def __init__(self, prior_path):
        super().__init__()
        bank = torch.load(prior_path, map_location='cpu')
        self.register_buffer('prior_pos', bank['prior_pos'].float())
        self.register_buffer('prior_sem', F.normalize(bank['prior_sem'].float(), dim=-1))
        self.register_buffer('prior_rho', bank['prior_rho'].float())

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        for name in ('prior_pos', 'prior_sem', 'prior_rho'):
            key = prefix + name
            if key not in state_dict:
                state_dict[key] = getattr(self, name).detach()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def forward(self, cls):
        cls = cls.reshape(-1).long()
        return {'pos': self.prior_pos[cls], 'sem': self.prior_sem[cls], 'rho': self.prior_rho[cls]}

def _gather_tokens(tokens, idx):
    return torch.gather(tokens, 1, idx.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))

def _uniform_sample_idx(batch_size, point_num, seed_num, device):
    seed_num = min(int(seed_num), int(point_num))
    idx = torch.linspace(0, point_num - 1, seed_num, device=device).long()
    return idx.unsqueeze(0).expand(batch_size, -1).contiguous()

def farthest_point_sample_idx(xyz, seed_num):
    (b, n, _) = xyz.shape
    seed_num = min(int(seed_num), int(n))
    idx = torch.zeros(b, seed_num, dtype=torch.long, device=xyz.device)
    dist = torch.full((b, n), 10000000000.0, dtype=xyz.dtype, device=xyz.device)
    batch_idx = torch.arange(b, dtype=torch.long, device=xyz.device)
    center = xyz.mean(dim=1, keepdim=True)
    farthest = torch.norm(xyz - center, dim=-1).max(dim=1)[1]
    for i in range(seed_num):
        idx[:, i] = farthest
        seed_xyz = xyz[batch_idx, farthest].view(b, 1, 3)
        new_dist = torch.sum((xyz - seed_xyz) ** 2, dim=-1)
        dist = torch.minimum(dist, new_dist)
        farthest = dist.max(dim=1)[1]
    return idx

class SeededPointSelfAttention(nn.Module):

    def __init__(self, dim=256, num_heads=4, seed_num=256):
        super().__init__()
        self.seed_num = int(seed_num)
        self.point_norm = nn.LayerNorm(dim)
        self.seed_query_norm = nn.LayerNorm(dim)
        self.seed_res_norm = nn.LayerNorm(dim)
        self.point_query_norm = nn.LayerNorm(dim)
        self.point_res_norm = nn.LayerNorm(dim)
        self.seed_from_point = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.point_from_seed = nn.MultiheadAttention(dim, num_heads, batch_first=True)

    def forward(self, point_feat, seed_idx):
        point_norm = self.point_norm(point_feat)
        seed_feat = _gather_tokens(point_feat, seed_idx)
        seed_query = self.seed_query_norm(seed_feat)
        (seed_ctx, _) = self.seed_from_point(seed_query, point_norm, point_norm, need_weights=False)
        seed_feat = self.seed_res_norm(seed_feat + seed_ctx)
        point_query = self.point_query_norm(point_feat)
        (point_ctx, _) = self.point_from_seed(point_query, seed_feat, seed_feat, need_weights=False)
        return self.point_res_norm(point_feat + point_ctx)

class _PointPriorCrossAttentionLayer(nn.Module):

    def __init__(self, dim=256, num_heads=4, ffn_dim=512, point_self_attn=False, point_self_attn_seed_num=256, point_self_attn_heads=None, rho_bias_scale=1.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError('dim must be divisible by num_heads')
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** (-0.5)
        self.rho_bias_scale = float(rho_bias_scale)
        self.point_self_attn_heads = num_heads if point_self_attn_heads is None else int(point_self_attn_heads)
        if point_self_attn and dim % self.point_self_attn_heads != 0:
            raise ValueError('dim must be divisible by point_self_attn_heads')
        self.point_context = SeededPointSelfAttention(dim=dim, num_heads=self.point_self_attn_heads, seed_num=point_self_attn_seed_num) if point_self_attn else None
        self.point_norm = nn.LayerNorm(dim)
        self.prior_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.ReLU(), nn.Linear(ffn_dim, dim))
        self.ffn_norm = nn.LayerNorm(dim)

    def _split_heads(self, x):
        (b, n, _) = x.shape
        return x.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, point_feat, prior_feat, prior_rho, seed_idx=None):
        if self.point_context is not None:
            if seed_idx is None:
                seed_idx = _uniform_sample_idx(point_feat.shape[0], point_feat.shape[1], self.point_context.seed_num, point_feat.device)
            point_feat = self.point_context(point_feat, seed_idx)
        point_norm = self.point_norm(point_feat)
        prior_norm = self.prior_norm(prior_feat)
        prior_value_norm = self.prior_norm(prior_feat)
        q = self._split_heads(self.q_proj(point_norm))
        k = self._split_heads(self.k_proj(prior_norm))
        v = self._split_heads(self.v_proj(prior_value_norm))
        logits = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        if self.rho_bias_scale != 0.0:
            logits = logits + self.rho_bias_scale * torch.log(
                prior_rho[:, None, None, :].clamp_min(1e-6)
            )
        attn_heads = F.softmax(logits, dim=-1)
        context = torch.matmul(attn_heads, v)
        context = context.transpose(1, 2).contiguous().view(point_feat.shape[0], point_feat.shape[1], self.dim)
        context = self.out_proj(context)
        point_feat = self.attn_norm(point_feat + context)
        point_feat = self.ffn_norm(point_feat + self.ffn(point_feat))
        return (point_feat, attn_heads.mean(dim=1))

class SemanticPointPriorAttention(nn.Module):

    def __init__(self, dim=256, num_layers=3, num_heads=4, ffn_dim=512, point_self_attn=False, point_self_attn_seed_num=256, point_self_attn_heads=None, rho_bias_scale=1.0):
        super().__init__()
        self.point_self_attn = bool(point_self_attn)
        self.point_self_attn_seed_num = int(point_self_attn_seed_num)
        self.layers = nn.ModuleList([_PointPriorCrossAttentionLayer(dim=dim, num_heads=num_heads, ffn_dim=ffn_dim, point_self_attn=self.point_self_attn, point_self_attn_seed_num=self.point_self_attn_seed_num, point_self_attn_heads=point_self_attn_heads, rho_bias_scale=rho_bias_scale) for _ in range(num_layers)])

    def forward(self, point_feat, prior_feat, prior_rho, point_xyz=None):
        attn = None
        seed_idx = None
        if self.point_self_attn:
            (b, n, _) = point_feat.shape
            if point_xyz is None:
                seed_idx = _uniform_sample_idx(b, n, self.point_self_attn_seed_num, point_feat.device)
            else:
                seed_idx = farthest_point_sample_idx(point_xyz.detach(), self.point_self_attn_seed_num)
        for layer in self.layers:
            point_feat, attn = layer(
                point_feat, prior_feat, prior_rho, seed_idx=seed_idx
            )
        return point_feat, attn


class SemanticOnlyPoseEstimator(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.dim = int(getattr(cfg, 'dim', 256))
        self.sem_dim = int(getattr(cfg, 'sem_dim', 128))
        self.use_nocs_refined_feature = bool(getattr(cfg, 'use_nocs_refined_feature', False))
        self.use_prior_coord = bool(getattr(cfg, 'use_prior_coord', False))
        self.pts_mlp = nn.Sequential(nn.Conv1d(3, 64, 1), nn.ReLU(), nn.Conv1d(64, 64, 1), nn.ReLU())
        self.point_feat_mlp = nn.Sequential(nn.Conv1d(self.dim, 128, 1), nn.ReLU())
        self.context_mlp = nn.Sequential(nn.Conv1d(self.dim, 128, 1), nn.ReLU())
        self.sem_mlp = nn.Sequential(nn.Conv1d(self.sem_dim, 128, 1), nn.ReLU())
        self.nocs_mlp = nn.Sequential(nn.Conv1d(3, 32, 1), nn.ReLU(), nn.Conv1d(32, 64, 1), nn.ReLU())
        if self.use_nocs_refined_feature:
            self.nocs_feature_mlp = nn.Sequential(nn.Conv1d(self.dim, 128, 1), nn.ReLU())
        if self.use_prior_coord:
            self.prior_coord_mlp = nn.Sequential(nn.Conv1d(3, 32, 1), nn.ReLU(), nn.Conv1d(32, 64, 1), nn.ReLU())
        fusion_dim = 64 + 128 + 128 + 128 + 64 + (128 if self.use_nocs_refined_feature else 0) + (64 if self.use_prior_coord else 0)
        self.fusion_mlp = nn.Sequential(nn.Conv1d(fusion_dim, 512, 1), nn.ReLU(), nn.Conv1d(512, 512, 1), nn.ReLU())
        self.global_mlp = nn.Sequential(nn.Linear(512 + self.dim, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU())
        self.rotation_estimator = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 6))
        self.translation_estimator = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 3))
        self.size_estimator = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 3))

    def forward(self, pts, point_feat, sem_context, pred_sem, *, pred_nocs, nocs_feature, prior_coord):
        pts_feat = self.pts_mlp(pts.transpose(1, 2))
        point_feat = self.point_feat_mlp(point_feat.transpose(1, 2))
        context_feat = self.context_mlp(sem_context.transpose(1, 2))
        sem_feat = self.sem_mlp(pred_sem.transpose(1, 2))
        nocs_feat = self.nocs_mlp(pred_nocs.transpose(1, 2))
        fusion_inputs = [pts_feat, point_feat, context_feat, sem_feat, nocs_feat]
        if self.use_nocs_refined_feature:
            if nocs_feature is None:
                refined_feat = pts_feat.new_zeros(pts_feat.shape[0], 128, pts_feat.shape[2])
            else:
                refined_feat = self.nocs_feature_mlp(nocs_feature.transpose(1, 2))
            fusion_inputs.append(refined_feat)
        if self.use_prior_coord:
            if prior_coord is None:
                prior_coord_feat = pts_feat.new_zeros(pts_feat.shape[0], 64, pts_feat.shape[2])
            else:
                prior_coord_feat = self.prior_coord_mlp(prior_coord.transpose(1, 2))
            fusion_inputs.append(prior_coord_feat)
        fused = self.fusion_mlp(torch.cat(fusion_inputs, dim=1))
        pooled_feat = fused.mean(dim=2)
        camera_feature = pooled_feat.new_zeros(pooled_feat.shape[0], self.dim)
        global_feat = self.global_mlp(torch.cat([pooled_feat, camera_feature], dim=1))
        rot = self.rotation_estimator(global_feat)
        r = Ortho6d2Mat(rot[:, :3].contiguous(), rot[:, 3:].contiguous()).view(-1, 3, 3)
        t = self.translation_estimator(global_feat)
        s = self.size_estimator(global_feat)
        return r, t, s, {
            "fused_feature": fused.transpose(1, 2),
            "global_feature": global_feat,
        }


def query_semantic_prior(x, prior_pos, prior_sem, prior_rho, knn_k=8, tau=0.03, return_attn=True):
    (b, n, _) = x.shape
    k_total = prior_pos.shape[1]
    c = prior_sem.shape[-1]
    k = min(int(knn_k), k_total)
    dist = torch.cdist(x, prior_pos, p=2)
    (top_dist, top_idx) = torch.topk(dist, k=k, dim=-1, largest=False)
    rho_all = prior_rho.unsqueeze(1).expand(-1, n, -1)
    rho_knn = torch.gather(rho_all, 2, top_idx)
    weight = torch.exp(-top_dist ** 2 / max(float(tau), 1e-08)) * rho_knn
    weight = weight / weight.sum(dim=-1, keepdim=True).clamp_min(1e-06)
    sem_all = prior_sem.unsqueeze(1).expand(-1, n, -1, -1)
    sem_knn = torch.gather(sem_all, 2, top_idx.unsqueeze(-1).expand(-1, -1, -1, c))
    sem_gt = (sem_knn * weight.unsqueeze(-1)).sum(dim=2)
    sem_gt = F.normalize(sem_gt, dim=-1)
    rho_gt = (rho_knn * weight).sum(dim=-1)
    attn_gt = None
    if return_attn:
        attn_gt = torch.zeros(b, n, k_total, dtype=x.dtype, device=x.device)
        attn_gt.scatter_(2, top_idx, weight)
    return (sem_gt, rho_gt, attn_gt)
