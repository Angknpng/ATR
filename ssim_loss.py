import torch
import torch.nn.functional as F
from torch import nn


class SSIMLoss(nn.Module):
    def __init__(self, window_size=11, sigma=1.5):
        super().__init__()
        self.window_size = int(window_size)
        self.sigma = float(sigma)
        if self.window_size < 1 or self.window_size % 2 == 0:
            raise ValueError("window_size must be a positive odd integer.")

        coords = torch.arange(self.window_size, dtype=torch.float32)
        coords = coords - (self.window_size - 1) / 2.0
        gauss = torch.exp(-(coords ** 2) / (2.0 * self.sigma ** 2))
        gauss = gauss / gauss.sum()
        window = gauss[:, None] * gauss[None, :]
        self.register_buffer("window", window.view(1, 1, self.window_size, self.window_size))

    def forward(self, pred, target):
        if pred.shape != target.shape:
            raise AssertionError("SSIM inputs must share shape, got {} vs {}.".format(
                tuple(pred.shape), tuple(target.shape)))
        if pred.dim() != 4 or pred.shape[1] != 1:
            raise AssertionError("SSIMLoss expects single-channel BCHW tensors.")

        window = self.window.to(device=pred.device, dtype=pred.dtype)
        padding = self.window_size // 2
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2

        mu_x = F.conv2d(pred, window, padding=padding)
        mu_y = F.conv2d(target, window, padding=padding)
        mu_x_sq = mu_x.pow(2)
        mu_y_sq = mu_y.pow(2)
        mu_xy = mu_x * mu_y

        sigma_x_sq = F.conv2d(pred * pred, window, padding=padding) - mu_x_sq
        sigma_y_sq = F.conv2d(target * target, window, padding=padding) - mu_y_sq
        sigma_xy = F.conv2d(pred * target, window, padding=padding) - mu_xy

        numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
        ssim_map = numerator / denominator.clamp_min(1e-12)
        return ssim_map.mean()


_ssim_loss = SSIMLoss()


def ssim_loss_term(pred_prob, gt):
    return 1.0 - _ssim_loss(pred_prob, gt)
