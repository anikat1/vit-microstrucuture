# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as torchF
#from scipy import stats
        
def masked_mse(pred, y, mask):

    loss = (pred - y) ** 2
    loss = loss.mean(dim=-1)
    loss = (loss*mask).sum() / mask.sum()

    return loss

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25, reduction='mean', num_classes=2):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        if isinstance(alpha, (list, tuple)):
            self.alpha = torch.tensor(alpha)
        elif isinstance(alpha, (int, float)):
            # For binary, alpha for positive class
            if num_classes == 2:
                self.alpha = torch.tensor([1 - alpha, alpha])
            else:
                self.alpha = torch.tensor([alpha] * num_classes)
        else:
            self.alpha = alpha  # tensor
        self.reduction = reduction
        self.num_classes = num_classes

    def forward(self, inputs, targets):
        if targets.shape[1] == 1:
            targets = targets.squeeze(1)  # Remove channel dim if present
        ce_loss = torchF.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        alpha_t = self.alpha.to(inputs.device)[targets]
        focal_loss = alpha_t * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        # Apply softmax to get probabilities
        inputs = torchF.softmax(inputs, dim=1)  # shape: [N, C, H, W]
        
        # Convert targets to one-hot encoding
        num_classes = inputs.shape[1]
        targets_one_hot = torch.nn.functional.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()  # shape: [N, C, H, W]

        # Compute Dice coefficient
        intersection = (inputs * targets_one_hot).sum(dim=(0, 2, 3))
        union = inputs.sum(dim=(0, 2, 3)) + targets_one_hot.sum(dim=(0, 2, 3))
        
        dice_coeff = (2. * intersection + self.smooth) / (union + self.smooth)
        
        # Dice loss is 1 - Dice coefficient
        dice_loss = 1 - dice_coeff
        
        return dice_loss.mean()

