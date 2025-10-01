#!/usr/bin/env python3
# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class TinyMLP(nn.Module):
    """
    CUDA-friendly MLP for real-time inference:
      D -> 128 -> 64 -> 3
    - ReLU activations
    - No BatchNorm/Dropout (folds complexity; trivial to port to native CUDA)
    """
    def __init__(self, D: int, C: int = 3, H1: int = 128, H2: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(D, H1, bias=True)
        self.fc2 = nn.Linear(H1, H2, bias=True)
        self.fc3 = nn.Linear(H2, C, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)  # logits

def kd_loss(student_logits: torch.Tensor, teacher_probs: torch.Tensor, T: float) -> torch.Tensor:
    """
    Knowledge distillation loss (KL divergence) at temperature T.
    student_logits: (N, C) raw logits
    teacher_probs : (N, C) probability targets from the teacher (already softmaxed)
    """
    s = F.log_softmax(student_logits / T, dim=1)
    t = torch.clamp(teacher_probs, 1e-6, 1.0).to(student_logits.dtype)
    return F.kl_div(s, t, reduction="batchmean") * (T * T)

def focal_loss(logits: torch.Tensor,
               targets: torch.Tensor,
               alpha: torch.Tensor = None,
               gamma: float = 2.0) -> torch.Tensor:
    """
    Multiclass focal loss:
      FL = - alpha_y * (1 - p_y)^gamma * log(p_y)
    logits : (N, C)
    targets: (N,) int64
    alpha  : (C,) optional class weights (e.g., inverse frequency)
    gamma  : focusing parameter, default 2.0
    """
    logp = F.log_softmax(logits, dim=1)
    p = logp.exp()
    n = logits.size(0)
    idx = torch.arange(n, device=logits.device)
    pt = p[idx, targets]
    loss = -((1.0 - pt) ** gamma) * logp[idx, targets]
    if alpha is not None:
        loss = loss * alpha.to(logits.device, dtype=loss.dtype)[targets]
    return loss.mean()
