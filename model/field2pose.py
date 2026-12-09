"""RGB-D feature encoding, semantic canonical field retrieval and pose recovery."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from model.backbone import build_rgb_encoder, projected_patch_map
from model.point_encoder import PointNet2MSG
from model.nocs import NOCS_Predictor
from model.pose import SemanticCanonicalRelationRefiner
from model.semantic_field import SemanticPointPriorAttention, SemanticPriorBank
from utils.data_utils import generate_augmentation

class Field2Pose(nn.Module):

    def __init__(self, cfg, *, dino_repo, pretrained_rgb=False):
        super().__init__()
        self.cfg = cfg
        sem_cfg = cfg.semantic_prior
        self.sem_dim = int(getattr(sem_cfg, 'sem_dim', 128))
        self.proj_dim = int(getattr(sem_cfg, 'proj_dim', 256))
        self.cross_attn_layers = int(getattr(sem_cfg, 'cross_attn_layers', 3))
        self.cross_attn_heads = int(getattr(sem_cfg, 'cross_attn_heads', 4))
        self.cross_attn_ffn_dim = int(getattr(sem_cfg, 'cross_attn_ffn_dim', 512))
        self.point_self_attn = bool(getattr(sem_cfg, 'point_self_attn', False))
        self.point_self_attn_seed_num = int(getattr(sem_cfg, 'point_self_attn_seed_num', 256))
        self.point_self_attn_heads = int(getattr(sem_cfg, 'point_self_attn_heads', self.cross_attn_heads))
        self.rho_bias_scale = float(getattr(sem_cfg, 'rho_bias_scale', 1.0))
        self.point_pos_frame = str(getattr(sem_cfg, 'point_pos_frame', 'camera_raw')).lower()
        if self.point_pos_frame not in {'camera_raw', 'centered_augmented'}:
            raise ValueError('semantic_prior.point_pos_frame must be camera_raw or centered_augmented')
        hybrid_cfg = getattr(cfg, 'hybrid_nocs', None)
        self.detach_nocs_for_pose = bool(getattr(hybrid_cfg, 'detach_nocs_for_pose', True))
        self.use_nocs_refined_feature = cfg.SemanticPoseEstimator.use_nocs_refined_feature
        self.detach_nocs_feature_for_pose = bool(getattr(hybrid_cfg, 'detach_nocs_feature_for_pose', True))
        self.use_prior_coord_for_nocs = bool(getattr(hybrid_cfg, 'use_prior_coord_for_nocs', False))
        self.detach_prior_coord_for_nocs = bool(getattr(hybrid_cfg, 'detach_prior_coord_for_nocs', True))
        self.detach_prior_coord_for_pose = bool(getattr(hybrid_cfg, 'detach_prior_coord_for_pose', True))
        self.rgb_layers = tuple(getattr(cfg, 'rgb_layers', ()))
        (self.rgb_extractor, self.feature_mlp) = build_rgb_encoder(dino_repo, self.rgb_layers, pretrained=pretrained_rgb)
        self.pts_extractor = PointNet2MSG(
            radii_list=[[0.01, 0.02], [0.02, 0.04], [0.04, 0.08], [0.08, 0.16]],
            skip_near_origin=getattr(cfg, "pointnet2_skip_near_origin", True),
        )
        self.pos_emb = nn.Sequential(nn.Conv1d(3, 128, 1), nn.ReLU(), nn.Conv1d(128, 128, 1))
        self.point_fuse_mlp = nn.Sequential(nn.Conv1d(384, self.proj_dim, 1), nn.ReLU(), nn.Conv1d(self.proj_dim, self.proj_dim, 1), nn.ReLU(), nn.Conv1d(self.proj_dim, self.proj_dim, 1))
        self.semantic_prior_bank = SemanticPriorBank(sem_cfg.path)
        self.prior_sem_proj = nn.Sequential(nn.Conv1d(self.sem_dim, self.proj_dim, 1), nn.ReLU(), nn.Conv1d(self.proj_dim, self.proj_dim, 1))
        self.prior_pos_emb = nn.Sequential(nn.Conv1d(3, 128, 1), nn.ReLU(), nn.Conv1d(128, self.proj_dim, 1))
        self.kpt_3d_pos_emb = nn.Sequential(nn.Linear(3, 128), nn.ReLU(), nn.Linear(128, self.proj_dim))
        self.sem_point_prior_attn = SemanticPointPriorAttention(dim=self.proj_dim, num_layers=self.cross_attn_layers, num_heads=self.cross_attn_heads, ffn_dim=self.cross_attn_ffn_dim, point_self_attn=self.point_self_attn, point_self_attn_seed_num=self.point_self_attn_seed_num, point_self_attn_heads=self.point_self_attn_heads, rho_bias_scale=self.rho_bias_scale)
        self.point_sem_head = nn.Sequential(nn.Linear(self.proj_dim, self.proj_dim), nn.ReLU(), nn.Linear(self.proj_dim, self.sem_dim))
        self.point_conf_head = nn.Sequential(nn.Linear(self.proj_dim, self.proj_dim), nn.ReLU(), nn.Linear(self.proj_dim, 1), nn.Sigmoid())
        nocs_input_dim = self.proj_dim * 3
        if self.use_prior_coord_for_nocs:
            self.nocs_prior_coord_emb = nn.Sequential(nn.Linear(3, 128), nn.ReLU(), nn.Linear(128, self.proj_dim))
            nocs_input_dim += self.proj_dim
        self.nocs_feature_fuse = nn.Sequential(nn.Linear(nocs_input_dim, self.proj_dim), nn.ReLU(), nn.Linear(self.proj_dim, self.proj_dim))
        self.nocs_head = NOCS_Predictor(cfg.NOCS_Predictor)
        self.estimator = SemanticCanonicalRelationRefiner(cfg.SemanticPoseEstimator)
        if self.cfg.norm:
            self.pts_norm = nn.LayerNorm(128)
            self.rgb_norm = nn.LayerNorm(128)
            self.prior_norm = nn.LayerNorm(self.proj_dim)

    def _extract_dino_rgb_local(self, rgb, choose):
        if self.rgb_layers:
            rgb_map = projected_patch_map(self.rgb_extractor, self.feature_mlp, rgb, self.rgb_layers)
            index = choose.unsqueeze(1).expand(-1, rgb_map.shape[1], -1)
            return torch.gather(rgb_map.flatten(2), 2, index).contiguous()
        b = rgb.shape[0]
        dino_feature = self.rgb_extractor.forward_features(rgb)['x_prenorm'][:, 1:]
        f_dim = dino_feature.shape[-1]
        num_patches = int(dino_feature.shape[1] ** 0.5)
        dino_feature = dino_feature.reshape(b, num_patches, num_patches, f_dim).permute(0, 3, 1, 2)
        dino_feature = F.interpolate(dino_feature, size=(num_patches * 14, num_patches * 14), mode='bilinear', align_corners=False)
        dino_feature = dino_feature.reshape(b, f_dim, -1)
        rgb_local = self.feature_mlp(dino_feature)
        d = rgb_local.size(1)
        choose = choose.unsqueeze(1).repeat(1, d, 1)
        return torch.gather(rgb_local, 2, choose).contiguous()


    def forward(self, inputs, epoch=None):
        observed = inputs["pts"]
        center = observed.mean(dim=1, keepdim=True)
        pts = observed - center
        rgb_feature = self._extract_dino_rgb_local(inputs["rgb"], inputs["choose"])
        if self.training:
            delta_r, delta_t, delta_s = generate_augmentation(len(pts), pts.device)
            pts = (pts - delta_t) / delta_s.unsqueeze(2) @ delta_r

        position = observed if self.point_pos_frame == "camera_raw" else pts
        position_feature = self.pos_emb(position.transpose(1, 2))
        point_feature = self.pts_extractor(pts)

        prior_bank = self.semantic_prior_bank(inputs["category_label"].reshape(-1))
        prior = prior_bank["pos"].to(pts)
        prior_sem = prior_bank["sem"].to(pts)
        prior_rho = prior_bank["rho"].to(pts)
        prior_feature = (
            self.prior_sem_proj(prior_sem.transpose(1, 2)).transpose(1, 2)
            + self.prior_pos_emb(prior.transpose(1, 2)).transpose(1, 2)
        )
        if self.cfg.norm:
            rgb_feature = self.rgb_norm(rgb_feature.transpose(1, 2)).transpose(1, 2)
            point_feature = self.pts_norm(point_feature.transpose(1, 2)).transpose(1, 2)
            prior_feature = self.prior_norm(prior_feature)

        fused = self.point_fuse_mlp(
            torch.cat([point_feature, rgb_feature, position_feature], dim=1)
        ).transpose(1, 2)
        context, attention = self.sem_point_prior_attn(
            fused, prior_feature, prior_rho, point_xyz=pts
        )
        prior_coord = torch.bmm(attention, prior)
        point_semantic = self.point_sem_head(context)

        nocs_inputs = [fused, context, self.kpt_3d_pos_emb(pts.detach())]
        if self.use_prior_coord_for_nocs:
            coord = prior_coord.detach() if self.detach_prior_coord_for_nocs else prior_coord
            nocs_inputs.append(self.nocs_prior_coord_emb(coord))
        nocs_feature = self.nocs_feature_fuse(torch.cat(nocs_inputs, dim=-1))
        nocs, nocs_feature = self.nocs_head(pts, nocs_feature)
        if not self.use_nocs_refined_feature:
            nocs_feature = None
        elif self.detach_nocs_feature_for_pose:
            nocs_feature = nocs_feature.detach()

        rotation, translation, size, aux = self.estimator(
            pts, fused, context, point_semantic,
            pred_nocs=nocs.detach() if self.detach_nocs_for_pose else nocs,
            nocs_feature=nocs_feature,
            prior_coord=prior_coord.detach() if self.detach_prior_coord_for_pose else prior_coord,
            point_prior_attn=attention, prior_rho=prior_rho, prior_pos=prior,
        )
        base_rotation, base_t, base_size = aux.pop("reference_pose")
        if self.training:
            pts = pts @ delta_r.transpose(1, 2) * delta_s.unsqueeze(2) + delta_t
            translation = delta_t.squeeze(1) + delta_s * torch.bmm(
                delta_r, translation.unsqueeze(2)
            ).squeeze(2)
            base_t = delta_t.squeeze(1) + delta_s * torch.bmm(
                delta_r, base_t.unsqueeze(2)
            ).squeeze(2)
            rotation, base_rotation = delta_r @ rotation, delta_r @ base_rotation
            size, base_size = size * delta_s, base_size * delta_s
        return {
            "pred_rotation": rotation,
            "pred_translation": translation + center.squeeze(1),
            "pred_size": size,
            "pred_rotation_base": base_rotation,
            "pred_translation_base": base_t + center.squeeze(1),
            "pred_size_base": base_size,
            "pred_kpt_3d": pts + center,
            "pred_kpt_nocs": nocs,
            "category_label": inputs["category_label"],
            "pred_point_sem": point_semantic,
            "point_prior_attn": attention,
            "prior_pos": prior,
            "prior_sem": prior_sem,
            "prior_rho": prior_rho,
            **aux,
        }
