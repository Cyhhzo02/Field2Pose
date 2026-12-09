"""Semantic correspondence projection and weighted similarity pose estimation."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from model.semantic_field import SemanticOnlyPoseEstimator
from utils.rotation_utils import Ortho6d2Mat

def _gradient_scale(value: torch.Tensor, scale: float) -> torch.Tensor:
    scale = float(scale)
    if scale < 0.0 or scale > 1.0:
        raise ValueError('gradient scale must lie in [0, 1]')
    return value.detach() + scale * (value - value.detach())

def _gather_neighbors(value: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    if value.dim() != 3 or index.dim() != 3:
        raise ValueError('neighbor gather expects [B,N,C] and [B,N,K]')
    batch = torch.arange(value.shape[0], device=value.device)[:, None, None]
    return value[batch, index]

def solve_weighted_similarity_correspondences(canonical: torch.Tensor, observed: torch.Tensor, weight: torch.Tensor, scale_min: float=0.001, scale_max: float=1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if canonical.dim() != 3 or canonical.shape[-1] != 3:
        raise ValueError('canonical must have shape [B,K,3]')
    if observed.shape != canonical.shape:
        raise ValueError('observed and canonical shapes must match')
    if weight.shape != canonical.shape[:2]:
        raise ValueError('weight must have shape [B,K]')
    if not 0.0 < float(scale_min) < float(scale_max):
        raise ValueError('geometric scale bounds must satisfy 0 < min < max')
    output_dtype = observed.dtype
    canonical_work = canonical.float()
    observed_work = observed.float()
    weight_work = torch.nan_to_num(weight.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(1e-08)
    normalized_weight = weight_work / weight_work.sum(dim=1, keepdim=True).clamp_min(1e-08)
    canonical_mean = (canonical_work * normalized_weight.unsqueeze(-1)).sum(dim=1)
    observed_mean = (observed_work * normalized_weight.unsqueeze(-1)).sum(dim=1)
    canonical_centered = canonical_work - canonical_mean.unsqueeze(1)
    observed_centered = observed_work - observed_mean.unsqueeze(1)
    covariance = torch.einsum('bki,bkj,bk->bij', canonical_centered, observed_centered, normalized_weight)
    (u, singular_value, vh) = torch.linalg.svd(covariance, full_matrices=False)
    orientation_matrix = torch.matmul(u, vh)
    first, second, third = orientation_matrix.unbind(dim=-2)
    orientation = (first * torch.cross(second, third, dim=-1)).sum(dim=-1)
    correction_diagonal = torch.ones_like(singular_value)
    correction_diagonal[:, -1] = torch.where(orientation < 0.0, -torch.ones_like(orientation), torch.ones_like(orientation)).detach()
    canonical_to_observed = torch.matmul(torch.matmul(u, torch.diag_embed(correction_diagonal)), vh)
    rotated_canonical = torch.matmul(canonical_centered, canonical_to_observed)
    scale_denominator = (normalized_weight * canonical_centered.square().sum(dim=-1)).sum(dim=1).clamp_min(1e-08)
    scale_numerator = (normalized_weight * (rotated_canonical * observed_centered).sum(dim=-1)).sum(dim=1)
    unclamped_scale = torch.nan_to_num(scale_numerator / scale_denominator, nan=float(scale_min), posinf=float(scale_max), neginf=float(scale_min))
    scale = unclamped_scale.clamp(min=float(scale_min), max=float(scale_max))
    translation = observed_mean - scale.unsqueeze(-1) * torch.matmul(canonical_mean.unsqueeze(1), canonical_to_observed).squeeze(1)
    rotation = canonical_to_observed.transpose(1, 2)
    return rotation.to(output_dtype), translation.to(output_dtype), scale.to(output_dtype)

class SemanticCanonicalRelationRefiner(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.base = SemanticOnlyPoseEstimator(cfg)
        self.knn = int(getattr(cfg, 'relation_knn', 16))
        self.edge_dim = int(getattr(cfg, 'relation_edge_dim', 256))
        self.point_dim = int(getattr(cfg, 'relation_point_dim', 512))
        self.feature_dim = int(getattr(cfg, 'relation_feature_dim', 128))
        self.nocs_grad_scale = float(getattr(cfg, 'relation_nocs_grad_scale', 0.1))
        self.prior_grad_scale = float(getattr(cfg, 'relation_prior_grad_scale', 0.25))
        self.support_grad_scale = float(getattr(cfg, 'relation_support_grad_scale', 0.1))
        self.base_rotation_grad_scale = float(getattr(cfg, 'relation_base_rotation_grad_scale', 0.0))
        self.base_feature_grad_scale = float(getattr(cfg, 'relation_base_feature_grad_scale', 1.0))
        self.point_support_floor = float(getattr(cfg, 'relation_point_support_floor', 0.1))
        self.point_support_evidence_grad_scale = float(getattr(cfg, 'relation_point_support_evidence_grad_scale', 0.0))
        self.point_support_pose_grad_scale = float(getattr(cfg, 'relation_point_support_pose_grad_scale', 0.1))
        self.keypoint_num = int(getattr(cfg, 'relation_keypoint_num', 24))
        self.keypoint_assignment_power = float(getattr(cfg, 'relation_keypoint_assignment_power', 1.0))
        self.keypoint_local_neighbors = int(getattr(cfg, 'relation_keypoint_local_neighbors', 32))
        self.keypoint_geometry_temperature = float(getattr(cfg, 'relation_keypoint_geometry_temperature', 1.0))
        self.keypoint_rho_floor = float(getattr(cfg, 'relation_keypoint_rho_floor', 0.05))
        self.semantic_input_dim = int(getattr(cfg, 'dim', 256))
        self.final_pose_source = str(getattr(cfg, 'relation_final_pose_source', 'relation')).lower()
        self.rotation_fusion_min = float(getattr(cfg, 'relation_rotation_fusion_min', 0.05))
        self.rotation_fusion_max = float(getattr(cfg, 'relation_rotation_fusion_max', 0.95))
        configured_rotation_fusion_initial_alpha = getattr(cfg, 'relation_rotation_fusion_initial_alpha', None)
        self.rotation_fusion_initial_alpha = 0.5 * (self.rotation_fusion_min + self.rotation_fusion_max) if configured_rotation_fusion_initial_alpha is None else float(configured_rotation_fusion_initial_alpha)
        self.geometric_direct_aspect_hidden_dim = int(getattr(cfg, 'relation_geometric_direct_aspect_hidden_dim', 128))
        self.geometric_direct_aspect_log_scale = float(getattr(cfg, 'relation_geometric_direct_aspect_log_scale', 0.5))
        self.geometric_scale_min = float(getattr(cfg, 'relation_geometric_scale_min', 0.004))
        self.geometric_scale_max = float(getattr(cfg, 'relation_geometric_scale_max', 0.6))
        self.geometric_weight_floor = float(getattr(cfg, 'relation_geometric_weight_floor', 0.1))
        self.base_detach_nocs = bool(getattr(cfg, 'relation_base_detach_nocs', True))
        self.base_detach_prior = bool(getattr(cfg, 'relation_base_detach_prior', True))
        if self.knn <= 0:
            raise ValueError('relation_knn must be positive')
        if self.edge_dim <= 0 or self.point_dim <= 0 or self.feature_dim <= 0:
            raise ValueError('SCRR feature dimensions must be positive')
        if self.point_support_floor <= 0.0 or self.point_support_floor > 1.0:
            raise ValueError('relation_point_support_floor must lie in (0, 1]')
        if self.keypoint_num < 4:
            raise ValueError('relation_keypoint_num must be at least four')
        if self.keypoint_assignment_power <= 0.0:
            raise ValueError('relation_keypoint_assignment_power must be positive')
        if self.keypoint_local_neighbors < 2:
            raise ValueError('relation_keypoint_local_neighbors must be at least two')
        if self.keypoint_geometry_temperature <= 0.0:
            raise ValueError('relation_keypoint_geometry_temperature must be positive')
        if self.keypoint_rho_floor < 0.0 or self.keypoint_rho_floor > 1.0:
            raise ValueError('relation_keypoint_rho_floor must lie in [0, 1]')
        for (name, value) in (('relation_point_support_evidence_grad_scale', self.point_support_evidence_grad_scale), ('relation_point_support_pose_grad_scale', self.point_support_pose_grad_scale)):
            if value < 0.0 or value > 1.0:
                raise ValueError('{} must lie in [0, 1]'.format(name))
        if self.final_pose_source not in {'relation', 'learned_rotation_fusion'}:
            raise ValueError('unsupported relation_final_pose_source: {}'.format(self.final_pose_source))
        if not 0.0 <= self.rotation_fusion_min < self.rotation_fusion_max <= 1.0:
            raise ValueError('rotation fusion bounds must satisfy 0 <= min < max <= 1')
        if not self.rotation_fusion_min < self.rotation_fusion_initial_alpha < self.rotation_fusion_max:
            raise ValueError('rotation fusion initial alpha must lie strictly inside the configured fusion bounds')
        if self.geometric_direct_aspect_hidden_dim <= 0:
            raise ValueError('relation_geometric_direct_aspect_hidden_dim must be positive')
        if self.geometric_direct_aspect_log_scale <= 0.0:
            raise ValueError('relation_geometric_direct_aspect_log_scale must be positive')
        if not 0.0 < self.geometric_scale_min < self.geometric_scale_max:
            raise ValueError('geometric scale bounds must satisfy 0 < min < max')
        if not 0.0 < self.geometric_weight_floor <= 1.0:
            raise ValueError('relation_geometric_weight_floor must lie in (0, 1]')
        self.base_feature_proj = nn.Sequential(nn.Linear(512, self.feature_dim), nn.LayerNorm(self.feature_dim), nn.ReLU(inplace=True))
        support_dim = self.feature_dim
        self.point_support_semantic_proj = nn.Sequential(nn.Linear(self.semantic_input_dim, support_dim), nn.LayerNorm(support_dim), nn.ReLU(inplace=True))
        self.point_support_field_delta_emb = nn.Sequential(nn.Linear(3, support_dim), nn.ReLU(inplace=True), nn.Linear(support_dim, support_dim))
        self.point_support_pose_delta_emb = nn.Sequential(nn.Linear(3, support_dim), nn.ReLU(inplace=True), nn.Linear(support_dim, support_dim))
        self.point_support_stat_emb = nn.Sequential(nn.Linear(3, support_dim // 2), nn.ReLU(inplace=True), nn.Linear(support_dim // 2, support_dim))
        self.point_support_fuse = nn.Sequential(nn.LayerNorm(support_dim), nn.Linear(support_dim, support_dim), nn.GELU(), nn.Linear(support_dim, support_dim // 2), nn.GELU())
        self.point_support_head = nn.Linear(support_dim // 2, 1)
        nn.init.zeros_(self.point_support_head.weight)
        nn.init.zeros_(self.point_support_head.bias)
        relation_geometry_dim = 25
        edge_input_dim = relation_geometry_dim + 2 * self.feature_dim + 4
        self.edge_encoder = nn.Sequential(nn.Linear(edge_input_dim, self.edge_dim), nn.LayerNorm(self.edge_dim), nn.ReLU(inplace=True), nn.Linear(self.edge_dim, self.edge_dim), nn.LayerNorm(self.edge_dim), nn.ReLU(inplace=True))
        self.edge_quality = nn.Sequential(nn.Linear(self.edge_dim, self.edge_dim // 2), nn.LayerNorm(self.edge_dim // 2), nn.ReLU(inplace=True), nn.Linear(self.edge_dim // 2, 1))
        point_relation_input_dim = 2 * self.edge_dim + 2 + 512 + 1
        self.point_relation_fuse = nn.Sequential(nn.Linear(point_relation_input_dim, self.point_dim), nn.LayerNorm(self.point_dim), nn.ReLU(inplace=True), nn.Linear(self.point_dim, self.point_dim), nn.LayerNorm(self.point_dim), nn.ReLU(inplace=True))
        self.local_global_fuse = nn.Sequential(nn.Linear(3 * self.point_dim, self.point_dim), nn.LayerNorm(self.point_dim), nn.ReLU(inplace=True), nn.Linear(self.point_dim, self.point_dim), nn.LayerNorm(self.point_dim), nn.ReLU(inplace=True))
        pose_input_dim = 2 * self.point_dim + 512
        self.pose_fuse = nn.Sequential(nn.Linear(pose_input_dim, self.point_dim), nn.LayerNorm(self.point_dim), nn.ReLU(inplace=True), nn.Linear(self.point_dim, 256), nn.ReLU(inplace=True))
        self.geometric_weight = nn.Linear(self.point_dim, 1)
        nn.init.zeros_(self.geometric_weight.weight)
        nn.init.zeros_(self.geometric_weight.bias)
        self.geometric_direct_aspect = nn.Sequential(nn.LayerNorm(2 * self.point_dim), nn.Linear(2 * self.point_dim, self.geometric_direct_aspect_hidden_dim), nn.GELU(), nn.Linear(self.geometric_direct_aspect_hidden_dim, 3))
        nn.init.zeros_(self.geometric_direct_aspect[-1].weight)
        nn.init.zeros_(self.geometric_direct_aspect[-1].bias)
        self.rotation_fusion_gate = None
        if self.final_pose_source == 'learned_rotation_fusion':
            rotation_fusion_input_dim = 256
            self.rotation_fusion_gate = nn.Linear(rotation_fusion_input_dim, 1)
            nn.init.zeros_(self.rotation_fusion_gate.weight)
            normalized_initial_alpha = (self.rotation_fusion_initial_alpha - self.rotation_fusion_min) / (self.rotation_fusion_max - self.rotation_fusion_min)
            initial_logit = math.log(normalized_initial_alpha / (1.0 - normalized_initial_alpha))
            nn.init.constant_(self.rotation_fusion_gate.bias, initial_logit)

    @staticmethod
    def _support_statistics(point_prior_attn: torch.Tensor, prior_rho: torch.Tensor) -> torch.Tensor:
        probability = point_prior_attn.clamp_min(1e-08)
        token_num = max(2, int(probability.shape[-1]))
        entropy = -(probability * probability.log()).sum(dim=-1)
        entropy = entropy / probability.new_tensor(float(token_num)).log()
        expected_rho = (probability * prior_rho.unsqueeze(1).to(probability.dtype)).sum(dim=-1)
        return torch.stack((1.0 - entropy, expected_rho), dim=-1)

    @staticmethod
    def _camera_to_canonical(xyz: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        size_norm = torch.linalg.norm(size, dim=-1, keepdim=True).clamp_min(1e-06)
        return (xyz - translation.unsqueeze(1)) / size_norm.unsqueeze(1) @ rotation

    def _observed_anchor_indices(self, pts: torch.Tensor, reliability: torch.Tensor) -> torch.Tensor:
        if pts.dim() != 3 or pts.shape[-1] != 3:
            raise ValueError('pts must have shape [B,N,3]')
        if reliability.shape != pts.shape[:2]:
            raise ValueError('anchor reliability must have shape [B,N]')
        (batch_size, point_num, _) = pts.shape
        anchor_num = min(self.keypoint_num, int(point_num))
        with torch.no_grad():
            xyz = pts.detach().float()
            score_reliability = reliability.detach().float().clamp_min(0.0)
            score_reliability = score_reliability / score_reliability.amax(dim=1, keepdim=True).clamp_min(1e-06)
            score_reliability = self.keypoint_rho_floor + (1.0 - self.keypoint_rho_floor) * score_reliability
            center = (xyz * score_reliability.unsqueeze(-1)).sum(dim=1, keepdim=True) / score_reliability.sum(dim=1, keepdim=True).clamp_min(1e-06).unsqueeze(-1)
            distance = (xyz - center).square().sum(dim=-1)
            farthest = (distance * score_reliability).argmax(dim=1)
            minimum_distance = torch.full_like(distance, float('inf'))
            selected = torch.zeros(batch_size, point_num, dtype=torch.bool, device=pts.device)
            index = torch.empty(batch_size, anchor_num, dtype=torch.long, device=pts.device)
            batch = torch.arange(batch_size, device=pts.device)
            for anchor_id in range(anchor_num):
                index[:, anchor_id] = farthest
                selected[batch, farthest] = True
                chosen = xyz[batch, farthest].unsqueeze(1)
                new_distance = (xyz - chosen).square().sum(dim=-1)
                minimum_distance = torch.minimum(minimum_distance, new_distance)
                score = minimum_distance * score_reliability
                score = score.masked_fill(selected, -1.0)
                farthest = score.argmax(dim=1)
        return index

    def _project_semantic_keypoints(
        self, pts, nocs, prior_coord, fused_feature, support, point_prior_attn,
        prior_pos, prior_rho, projection_support,
    ):
        (batch_size, point_num, _) = pts.shape
        if point_prior_attn.shape[:2] != (batch_size, point_num):
            raise ValueError('point_prior_attn and pts shapes disagree')
        if point_prior_attn.shape[-1] != prior_pos.shape[1]:
            raise ValueError('SCF token count and attention width disagree')
        point_semantic_confidence = self._support_statistics(point_prior_attn, prior_rho)[..., 0]
        anchor_reliability = 0.5 + 0.5 * point_semantic_confidence
        anchor_reliability = anchor_reliability * projection_support
        anchor_index = self._observed_anchor_indices(pts, anchor_reliability)
        batch = torch.arange(batch_size, device=pts.device)[:, None]
        anchor_camera = pts[batch, anchor_index]
        local_num = min(self.keypoint_local_neighbors, point_num)
        with torch.no_grad():
            (local_distance, local_index) = torch.cdist(anchor_camera.detach().float(), pts.detach().float()).topk(k=local_num, dim=-1, largest=False)
        neighbor_attention = _gather_neighbors(point_prior_attn.clamp_min(1e-08), local_index)
        anchor_attention = point_prior_attn[batch, anchor_index].clamp_min(1e-08)
        semantic_similarity = F.cosine_similarity(neighbor_attention, anchor_attention.unsqueeze(2), dim=-1, eps=1e-06).clamp_min(0.0001).pow(self.keypoint_assignment_power)
        local_scale = local_distance[..., -1:].clamp_min(1e-06)
        normalized_distance = local_distance / (self.keypoint_geometry_temperature * local_scale)
        geometry_kernel = torch.exp(-0.5 * normalized_distance.square())
        raw_weight = geometry_kernel.to(pts.dtype) * semantic_similarity
        local_support = _gather_neighbors(projection_support.unsqueeze(-1), local_index).squeeze(-1)
        raw_weight = raw_weight * local_support
        weight = raw_weight / raw_weight.sum(dim=-1, keepdim=True).clamp_min(1e-08)

        def pool(value: torch.Tensor) -> torch.Tensor:
            if value.shape[:2] != (batch_size, point_num):
                raise ValueError('SFKP value and point shapes disagree')
            neighbor_value = _gather_neighbors(value, local_index)
            return (weight.unsqueeze(-1) * neighbor_value).sum(dim=2)

        keypoint_camera = pool(pts)
        keypoint_nocs = pool(nocs)
        keypoint_prior = pool(prior_coord)
        keypoint_feature = pool(fused_feature)
        keypoint_support = pool(support)
        keypoint_attention = pool(point_prior_attn.clamp_min(1e-08))
        expected_rho = (keypoint_attention * prior_rho.unsqueeze(1).to(keypoint_attention.dtype)).sum(dim=-1).clamp(0.0, 1.0)

        keypoint_support = torch.stack((
            keypoint_support[..., 0],
            keypoint_support[..., 1] * (
                self.keypoint_rho_floor + (1.0 - self.keypoint_rho_floor) * expected_rho
            ),
        ), dim=-1)
        return (
            keypoint_camera, keypoint_nocs, keypoint_prior, keypoint_feature,
            keypoint_support, pool(projection_support.unsqueeze(-1)),
        )

    def _knn_index(self, xyz: torch.Tensor) -> torch.Tensor:
        point_num = int(xyz.shape[1])
        if point_num < 2:
            raise ValueError('SCRR requires at least two observed points')
        neighbor_num = min(self.knn, point_num - 1)
        with torch.no_grad():
            distance = torch.cdist(xyz.detach().float(), xyz.detach().float(), p=2)
            index = distance.topk(k=neighbor_num + 1, dim=-1, largest=False).indices[..., 1:]
        return index

    @staticmethod
    def _edge_geometry(observed_edge: torch.Tensor, nocs_edge: torch.Tensor, prior_edge: torch.Tensor, base_rotation: torch.Tensor) -> torch.Tensor:
        observed_base = torch.einsum('bnki,bij->bnkj', observed_edge, base_rotation)
        observed_length = torch.linalg.norm(observed_base, dim=-1, keepdim=True).clamp_min(1e-06)
        nocs_length = torch.linalg.norm(nocs_edge, dim=-1, keepdim=True).clamp_min(1e-06)
        prior_length = torch.linalg.norm(prior_edge, dim=-1, keepdim=True).clamp_min(1e-06)
        observed_direction = observed_base / observed_length
        nocs_direction = nocs_edge / nocs_length
        prior_direction = prior_edge / prior_length
        nocs_error = observed_direction - nocs_direction
        prior_error = observed_direction - prior_direction
        nocs_cross = torch.cross(observed_direction, nocs_direction, dim=-1)
        prior_cross = torch.cross(observed_direction, prior_direction, dim=-1)
        nocs_dot = (observed_direction * nocs_direction).sum(dim=-1, keepdim=True)
        prior_dot = (observed_direction * prior_direction).sum(dim=-1, keepdim=True)
        observed_log_length = observed_length.log()
        nocs_log_length = nocs_length.log()
        prior_log_length = prior_length.log()
        observed_log_length = observed_log_length - observed_log_length.mean(dim=(1, 2), keepdim=True)
        nocs_log_length = nocs_log_length - nocs_log_length.mean(dim=(1, 2), keepdim=True)
        prior_log_length = prior_log_length - prior_log_length.mean(dim=(1, 2), keepdim=True)
        length_ratio = torch.cat((observed_log_length - nocs_log_length, observed_log_length - prior_log_length), dim=-1)
        geometry = torch.cat((observed_direction, nocs_direction, prior_direction, nocs_error, prior_error, nocs_cross, prior_cross, nocs_dot, prior_dot, length_ratio), dim=-1)
        if geometry.shape[-1] != 25:
            raise RuntimeError('unexpected SCRR edge geometry width')
        return geometry


    def forward(
        self, pts, point_feat, sem_context, pred_sem, *,
        pred_nocs, nocs_feature, prior_coord, point_prior_attn, prior_rho, prior_pos,
    ):
        base_nocs = pred_nocs.detach() if self.base_detach_nocs else pred_nocs
        base_prior = prior_coord.detach() if self.base_detach_prior else prior_coord
        base_rotation, base_translation, base_size, base_aux = self.base(
            pts, point_feat, sem_context, pred_sem,
            pred_nocs=base_nocs, nocs_feature=nocs_feature, prior_coord=base_prior,
        )
        relation_feature = _gradient_scale(base_aux["fused_feature"], self.base_feature_grad_scale)
        relation_nocs = _gradient_scale(pred_nocs, self.nocs_grad_scale)
        relation_prior = _gradient_scale(prior_coord, self.prior_grad_scale)
        attention = _gradient_scale(point_prior_attn, self.support_grad_scale)
        support = self._support_statistics(attention, prior_rho)

        evidence_scale = self.point_support_evidence_grad_scale
        support_attention = _gradient_scale(point_prior_attn, evidence_scale)
        support_stats = torch.cat((
            self._support_statistics(support_attention, prior_rho),
            support_attention.max(dim=-1, keepdim=True).values,
        ), dim=-1)
        base_canonical = self._camera_to_canonical(
            pts, _gradient_scale(base_rotation, evidence_scale),
            _gradient_scale(base_translation, evidence_scale),
            _gradient_scale(base_size, evidence_scale),
        )
        support_nocs = _gradient_scale(pred_nocs, evidence_scale)
        support_prior = _gradient_scale(prior_coord, evidence_scale)
        support_hidden = (
            self.point_support_semantic_proj(_gradient_scale(sem_context, evidence_scale))
            + self.point_support_field_delta_emb(support_nocs - support_prior)
            + self.point_support_pose_delta_emb(base_canonical - support_nocs)
            + self.point_support_stat_emb(support_stats)
        )
        support_logits = self.point_support_head(
            self.point_support_fuse(support_hidden)
        ).squeeze(-1)
        support_probability = self.point_support_floor + (
            1.0 - self.point_support_floor
        ) * torch.sigmoid(support_logits)
        projection_support = _gradient_scale(support_probability, self.point_support_pose_grad_scale)

        camera, nocs, scf, feature, support, point_support = self._project_semantic_keypoints(
            pts, relation_nocs, relation_prior, relation_feature, support,
            attention, prior_pos, prior_rho, projection_support,
        )
        neighbors = self._knn_index(camera)
        camera_edge = _gather_neighbors(camera, neighbors) - camera.unsqueeze(2)
        nocs_edge = _gather_neighbors(nocs, neighbors) - nocs.unsqueeze(2)
        scf_edge = _gather_neighbors(scf, neighbors) - scf.unsqueeze(2)
        geometry = self._edge_geometry(
            camera_edge, nocs_edge, scf_edge,
            _gradient_scale(base_rotation, self.base_rotation_grad_scale),
        )
        compact = self.base_feature_proj(feature)
        neighbor_feature = _gather_neighbors(compact, neighbors)
        center_feature = compact.unsqueeze(2).expand_as(neighbor_feature)
        neighbor_support = _gather_neighbors(support, neighbors)
        center_support = support.unsqueeze(2).expand_as(neighbor_support)
        edge = self.edge_encoder(torch.cat((
            geometry, center_feature, neighbor_feature - center_feature,
            center_support, neighbor_support - center_support,
        ), dim=-1))

        center_rho = (center_support[..., :1] * center_support[..., 1:2]).clamp_min(1e-4)
        neighbor_rho = (neighbor_support[..., :1] * neighbor_support[..., 1:2]).clamp_min(1e-4)
        reliability = torch.sqrt(center_rho * neighbor_rho)
        edge_weight = reliability / reliability.sum(dim=2, keepdim=True).clamp_min(1e-6)
        edge_summary = torch.cat((
            (edge * edge_weight).sum(dim=2),
            (edge * reliability).max(dim=2).values,
        ), dim=-1)
        relation = self.point_relation_fuse(torch.cat((
            feature, edge_summary, support, point_support,
        ), dim=-1))
        point_reliability = reliability.mean(dim=2).squeeze(-1).clamp_min(1e-6)

        def reliability_pool(tokens):
            weight = point_reliability / point_reliability.sum(dim=1, keepdim=True).clamp_min(1e-6)
            gate = point_reliability / point_reliability.amax(dim=1, keepdim=True).clamp_min(1e-6)
            return torch.cat((
                (tokens * weight.unsqueeze(-1)).sum(dim=1),
                (tokens * gate.unsqueeze(-1)).max(dim=1).values,
            ), dim=-1)

        pooled = reliability_pool(relation)
        repeated = pooled.unsqueeze(1).expand(-1, relation.shape[1], -1)
        relation = self.local_global_fuse(torch.cat((relation, repeated), dim=-1))
        pooled = reliability_pool(relation)

        carrier = _gradient_scale(prior_pos, self.prior_grad_scale)
        extent = (carrier.amax(dim=1) - carrier.amin(dim=1)).clamp_min(1e-4)
        log_aspect = self.geometric_direct_aspect_log_scale * torch.tanh(
            self.geometric_direct_aspect(pooled)
        )
        extent = extent * torch.exp(log_aspect)
        aspect = extent / torch.linalg.norm(extent, dim=-1, keepdim=True).clamp_min(1e-6)
        aspect = aspect.clamp_min(1e-4)
        aspect = aspect / torch.linalg.norm(aspect, dim=-1, keepdim=True).clamp_min(1e-6)

        logits = self.geometric_weight(relation).squeeze(-1)
        weight = point_reliability * (
            self.geometric_weight_floor
            + (1.0 - self.geometric_weight_floor) * (2.0 * torch.sigmoid(logits))
        )
        rotation, translation, scale = solve_weighted_similarity_correspondences(
            canonical=nocs, observed=camera, weight=weight,
            scale_min=self.geometric_scale_min, scale_max=self.geometric_scale_max,
        )
        if self.final_pose_source == "learned_rotation_fusion":
            base_global = _gradient_scale(base_aux["global_feature"], self.base_feature_grad_scale)
            feature = self.pose_fuse(torch.cat((base_global, pooled), dim=-1))
            alpha = torch.sigmoid(self.rotation_fusion_gate(feature).squeeze(-1))
            alpha = (
                self.rotation_fusion_min + (self.rotation_fusion_max - self.rotation_fusion_min) * alpha
            )[:, None]
            axis_x = (1.0 - alpha) * rotation[:, :, 0] + alpha * base_rotation[:, :, 0]
            axis_y = (1.0 - alpha) * rotation[:, :, 1] + alpha * base_rotation[:, :, 1]
            rotation = Ortho6d2Mat(axis_x.contiguous(), axis_y.contiguous()).view(-1, 3, 3)

        return rotation, translation, scale.unsqueeze(-1) * aspect, {
            "reference_pose": (base_rotation, base_translation, base_size),
            "relation_point_support_logit": support_logits,
        }
