# models/losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class ManualFocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, ignore_index=255, reduction='mean'):
        super(ManualFocalLoss, self).__init__()
        self.alpha = alpha  # Class weights (optional)
        self.gamma = gamma  # Focusing parameter (standard default is 2.0)
        self.ignore_index = ignore_index
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits:  (N, C, H, W) -> Permute to (N, H, W, C) -> Flatten to (-1, C)
        num_classes = logits.size(1)
        logits = logits.permute(0, 2, 3, 1).contiguous().view(-1, num_classes)
        targets = targets.view(-1)
        
        # ─── 1. Filter out the Ignore Index (Void/Boundary Pixels) ───
        valid_mask = targets != self.ignore_index
        logits = logits[valid_mask]
        targets = targets[valid_mask]
        
        if len(targets) == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
        
        # ─── 2. Calculate Stable Log Probabilities (log p_t) ───
        log_p = F.log_softmax(logits, dim=-1)
        log_p_t = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
        
        # ─── 3. Calculate True Probabilities (p_t) ───
        p_t = torch.exp(log_p_t)
        
        # ─── 4. Compute Modulating Factor and Focal Loss ───
        focal_weight = (1.0 - p_t) ** self.gamma
        loss = - focal_weight * log_p_t
        
        # ─── 5. Handle Optional Alpha Class Weighting ───
        if self.alpha is not None:
            if isinstance(self.alpha, torch.Tensor):
                alpha_t = self.alpha[targets]
                loss = alpha_t * loss
            else:
                loss = self.alpha * loss
                
        # ─── 6. Reduction ───
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss