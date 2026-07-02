import torch


def landmark_loss(pred_lmks: torch.Tensor, gt_lmks: torch.Tensor) -> torch.Tensor:
    return torch.mean((pred_lmks - gt_lmks) ** 2)


def regularization_loss(alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    return torch.mean(alpha ** 2) + torch.mean(beta ** 2)


def total_loss(pred_lmks: torch.Tensor,
               gt_lmks: torch.Tensor,
               alpha: torch.Tensor,
               beta: torch.Tensor,
               lmk_weight: float = 10.0,
               reg_weight: float = 0.01) -> torch.Tensor:
    l_lmk = landmark_loss(pred_lmks, gt_lmks)
    l_reg = regularization_loss(alpha, beta)
    return lmk_weight * l_lmk + reg_weight * l_reg, l_lmk, l_reg
