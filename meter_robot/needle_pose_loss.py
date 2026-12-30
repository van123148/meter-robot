"""Training-only location and direction loss for two ordered visible-core marks."""
import torch
from torch import nn
from torch.nn import functional as F


class VisibleCoreLoss(nn.Module):
    def forward(self, prediction, target, visible, area):
        truth = target[..., :2]
        pred = prediction[..., :2]
        real_axis = truth[:, 1]-truth[:, 0]
        pred_axis = pred[:, 1]-pred[:, 0]
        length = real_axis.norm(dim=1).clamp_min(1.)
        error = (pred-truth)/length[:, None, None]
        location = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.04, reduction='none').mean(2)
        location = (location*visible).sum(1)/visible.sum(1).clamp_min(1)
        real_unit = real_axis/length[:, None]
        pred_unit = pred_axis/pred_axis.norm(dim=1, keepdim=True).clamp_min(.1)
        cross = pred_unit[:, 0]*real_unit[:, 1]-pred_unit[:, 1]*real_unit[:, 0]
        dot = (pred_unit*real_unit).sum(1).clamp(-1, 1)
        direction = (cross.square()+1.e-5).sqrt() + .5*(1-dot)
        known = visible.all(1).float()
        return location.mean()+.75*(direction*known).sum()/known.sum().clamp_min(1)
