#!/usr/bin/env python3
import torch
import torch.nn as nn
import torch.nn.functional as F

class TinyMLP(nn.Module):
    """
    D -> 64 -> 32 -> 3
    ReLU, no BatchNorm, no Dropout. CUDA-friendly for native kernels.
    """
    def __init__(self, D: int, C: int = 3, H1: int = 64, H2: int = 32):
        super().__init__()
        self.fc1 = nn.Linear(D, H1, bias=True)
        self.fc2 = nn.Linear(H1, H2, bias=True)
        self.fc3 = nn.Linear(H2, C, bias=True)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        z = self.fc3(x)
        return z  # logits

def kd_loss(student_logits, teacher_probs, T: float):
    # Distillation with temperature T on student logits
    s = F.log_softmax(student_logits / T, dim=1)
    t = torch.clamp(teacher_probs, 1e-6, 1.0).to(student_logits.dtype)
    return F.kl_div(s, t, reduction="batchmean") * (T * T)
