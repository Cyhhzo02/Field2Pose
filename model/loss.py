"""Field2Pose training objectives."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.loss_utils import PoseDisSymmetry, SmoothL1Dis_batch
from model.semantic_field import query_semantic_prior


def semantic_relation_loss(endpoints, cfg):
    features = endpoints["pred_point_sem"]
    count = features.size(1)
    sample_size = min(count, max(2, getattr(cfg, "srel_sample_points", 128)))
    if sample_size == count:
        idx = torch.arange(count, device=features.device)
    else:
        idx = torch.randperm(count, device=features.device)[:sample_size]
    pred = F.normalize(features[:, idx], dim=-1)
    field = torch.bmm(endpoints["point_prior_attn"], endpoints["prior_sem"])[:, idx].detach()
    coords = endpoints["pred_kpt_3d"][:, idx].detach()
    distance = torch.cdist(coords, coords)
    neighbors_per_point = max(1, getattr(cfg, "srel_knn", 16))
    neighbors = distance.topk(min(neighbors_per_point + 1, sample_size), largest=False).indices[:, :, 1:]
    mask = torch.zeros_like(distance, dtype=torch.bool).scatter_(2, neighbors, True)
    mask &= ~torch.eye(len(idx), device=features.device, dtype=torch.bool)
    temperature = max(getattr(cfg, "srel_temp", 0.07), 1e-4)
    pred_logits = (pred @ pred.transpose(1, 2) / temperature).masked_fill(~mask, -10000.0)
    target_logits = (field @ field.transpose(1, 2) / temperature).masked_fill(~mask, -10000.0)
    kl = F.kl_div(pred_logits.log_softmax(-1), target_logits.softmax(-1), reduction="none").sum(-1)
    valid = mask.any(-1)
    return kl[valid].mean() if valid.any() else features.new_zeros(())


class SemanticCanonicalRelationLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def pose_terms(self, endpoints, suffix=""):
        return PoseDisSymmetry(
            True, endpoints["pred_rotation" + suffix].clone(), endpoints["pred_translation" + suffix],
            endpoints["pred_size" + suffix], endpoints["rotation_label"].clone(),
            endpoints["translation_label"], endpoints["size_label"], endpoints["category_label"],
            sym_ids=self.cfg.pose_sym_ids,
        )

    def forward(self, endpoints, epoch=None):
        cfg = self.cfg
        loss_r, loss_t, loss_s = self.pose_terms(endpoints)
        loss_pose = cfg.pose * (loss_r + loss_t + loss_s)
        rotation = endpoints["rotation_label"]
        translation = endpoints["translation_label"][:, None]
        scale = endpoints["size_label"].norm(dim=1).view(-1, 1, 1) + 1e-8
        canonical = ((endpoints["pts"] - translation) / scale) @ rotation
        sem, reliability, target_attention = query_semantic_prior(
            canonical.detach(), endpoints["prior_pos"], endpoints["prior_sem"], endpoints["prior_rho"],
            knn_k=cfg.knn_k, tau=cfg.tau_knn,
        )
        distance = 1.0 - F.cosine_similarity(endpoints["pred_point_sem"], sem.detach(), dim=-1)
        reliability = reliability.detach()
        loss_sem = cfg.sem * ((distance * reliability).sum() / reliability.sum().clamp_min(1e-6))
        attention = endpoints["point_prior_attn"].clamp_min(1e-8)
        match = F.kl_div(attention.log(), target_attention.detach(), reduction="none").sum(-1)
        loss_match = cfg.match * match.mean()
        target_nocs = ((endpoints["pred_kpt_3d"].detach() - translation) / scale) @ rotation
        loss_nocs = cfg.nocs * SmoothL1Dis_batch(endpoints["pred_kpt_nocs"], target_nocs, cfg.nocs_beta).mean()
        loss_srel = cfg.srel * semantic_relation_loss(endpoints, cfg) if cfg.srel else loss_pose.new_zeros(())
        loss_rot_extra = cfg.rot_extra * loss_r

        reference_r, reference_t, reference_s = self.pose_terms(endpoints, "_base")
        logits = endpoints["relation_point_support_logit"]
        target = endpoints["pc_mask"].to(logits)
        if target.shape != logits.shape:
            raise ValueError("Point support masks must match the point support logits.")
        smooth = cfg.relation_point_support_label_smooth
        per_point = F.binary_cross_entropy_with_logits(logits, target * (1 - smooth) + 0.5 * smooth, reduction="none")
        if cfg.relation_point_support_balance:
            positive = target.mean().clamp(0.001, 1.0 - 0.001)
            weights = 0.5 * target / positive + 0.5 * (1.0 - target) / (1.0 - positive)
            support = (per_point * weights).sum() / weights.sum().clamp_min(1e-6)
        else:
            support = per_point.mean()

        return {
            "loss_all": (loss_pose + loss_sem + loss_match + loss_nocs + loss_srel + loss_rot_extra
                         + cfg.relation_base_rotation_aux * reference_r
                         + cfg.relation_base_translation_aux * reference_t
                         + cfg.relation_base_size_aux * reference_s + cfg.relation_point_support * support),
            "loss_r": loss_r, "loss_t": loss_t, "loss_s": loss_s, "loss_pose": loss_pose,
            "loss_sem": loss_sem, "loss_match": loss_match, "loss_nocs": loss_nocs,
            "loss_srel": loss_srel, "loss_rot_extra": loss_rot_extra,
        }
