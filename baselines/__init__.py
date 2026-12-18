"""Locked baseline architectures with one shared data and fit protocol."""
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from . import dlinear, itransformer, timemixer
from .timepro import TimePro
from .xcpd import DLinearXCPD, XCPDPlugin


NAMES = ("TimePro", "VPNet", "xCPD-DLinear", "DLinear", "iTransformer", "TimeMixer")


class ForecastAdapter(nn.Module):
    def __init__(self, forecaster):
        super().__init__()
        self.forecaster = forecaster

    def forward(self, x):
        return self.forecaster(x, None, None, None)


class VarTCN(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.spatial = nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False)
        self.norm = nn.BatchNorm2d(width)
        self.ffn = nn.Sequential(nn.Conv2d(width, 2*width, 1), nn.GELU(), nn.Dropout(.05),
                                 nn.Conv2d(2*width, width, 1), nn.Dropout(.05))

    def forward(self, x):
        return x + self.ffn(F.gelu(self.norm(self.spatial(x))))


class VPNet(nn.Module):
    """Repository's matched local variate-patch VPNet reproduction."""
    def __init__(self, length, horizon, width=256, patch=16):
        super().__init__()
        self.length, self.horizon, self.patch = length, horizon, patch
        self.past, self.future = (length + patch - 1)//patch, (horizon + patch - 1)//patch
        hidden = max(width, 2 * patch)
        self.encoder = nn.Sequential(nn.Linear(patch, hidden), nn.GELU(), nn.Linear(hidden, width),
                                     nn.LayerNorm(width))
        self.decoder = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, patch))
        self.blocks = nn.Sequential(VarTCN(width), VarTCN(width))
        self.project = nn.Linear(self.past, self.future)

    def decode(self, z, length):
        return self.decoder(z).flatten(-2).transpose(1, 2)[:, :length]

    def forward(self, inputs, *, reconstruct=False):
        mean = inputs.mean(1, keepdim=True).detach()
        std = inputs.std(1, unbiased=False, keepdim=True).detach().clamp_min(1e-5)
        x = (inputs - mean) / std
        padded = F.pad(x, (0, 0, 0, self.past * self.patch - self.length))
        tokens = self.encoder(padded.transpose(1, 2).reshape(len(x), x.shape[2], self.past, self.patch))
        pred = self.project(self.blocks(tokens.permute(0, 3, 1, 2)))
        pred = self.decode(pred.permute(0, 2, 3, 1), self.horizon) * std + mean
        return (pred, F.l1_loss(self.decode(tokens, self.length), x)) if reconstruct else pred


def build(name, dataset, length, horizon, channels):
    if name == "VPNet":
        return VPNet(length, horizon), 1e-3
    if name == "TimePro":
        patch = 6 if dataset == "Weather" else (8 if channels >= 321 else 16)
        return TimePro(length, horizon, channels, patch_len=patch, stride=patch//2,
                       width=32, layers=2), (3e-4 if channels >= 321 else 5e-5)
    cfg = SimpleNamespace(task_name="long_term_forecast", seq_len=length, pred_len=horizon, enc_in=channels,
                          d_model=128, d_ff=256, e_layers=2, n_heads=8, factor=3, dropout=.1,
                          activation="gelu", embed="timeF", freq="h", label_len=48, moving_avg=25,
                          c_out=channels, channel_independence=1, down_sampling_layers=1,
                          down_sampling_window=2, down_sampling_method="avg", decomp_method="moving_avg",
                          top_k=5, use_norm=1)
    if name == "iTransformer":
        return ForecastAdapter(itransformer.Model(cfg)), 1e-4
    if name == "DLinear":
        return ForecastAdapter(dlinear.Model(cfg)), 1e-4
    if name == "TimeMixer":
        return ForecastAdapter(timemixer.Model(cfg)), 1e-4
    if name == "xCPD-DLinear":
        hidden, layers = {"ETTh1": (256,1), "ETTh2": (256,1), "ETTm1": (256,2), "ETTm2": (128,2),
                          "Weather": (256,2), "Electricity": (512,2), "Traffic": (2048,2)}[dataset]
        return DLinearXCPD(ForecastAdapter(dlinear.Model(cfg)),
                          XCPDPlugin(horizon,channels,dataset,hidden,layers)), 1e-4
    raise ValueError(name)
