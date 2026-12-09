"""Pose and coordinate loss primitives."""
import torch

def SmoothL1Dis_batch(p1, p2, threshold=0.1):
    diff = torch.abs(p1 - p2)
    less = torch.pow(diff, 2) / (2.0 * threshold)
    higher = diff - threshold / 2.0
    dis = torch.where(diff > threshold, higher, less)
    dis = torch.sum(dis, dim=2, keepdim=True)
    return dis

def PoseDisSymmetry(sym, r1, t1, s1, r2, t2, s2, category_label, sym_ids=[0, 1, 3]):
    if sym:
        category_label = category_label.squeeze(-1)
        symmetric_mask = (category_label == sym_ids[0]) | (category_label == sym_ids[1]) | (category_label == sym_ids[2])
        if symmetric_mask.any():
            y_axis = torch.tensor([0, 1, 0], device=r1.device, dtype=r1.dtype).view(1, 3, 1)
            r1[symmetric_mask] = r1[symmetric_mask] @ y_axis
            r2[symmetric_mask] = r2[symmetric_mask] @ y_axis
    dis_r = torch.mean(torch.norm(r1 - r2, dim=1))
    dis_t = torch.mean(torch.norm(t1 - t2, dim=1))
    dis_s = torch.mean(torch.norm(s1 - s2, dim=1))
    return (dis_r, dis_t, dis_s)
