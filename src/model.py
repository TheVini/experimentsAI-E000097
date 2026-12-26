import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def ste(w, q):
    """Straight-through estimator: forward uses q, backward passes the gradient to the latent weight w."""
    return w + (q - w).detach()


def quant_absmean(w):
    """BitNet b1.58 absmean quantization: scale = mean|w|, weights rounded to {-1, 0, +1} * scale."""
    g = w.abs().mean().clamp_min(1e-5)
    return g * torch.clamp(torch.round(w / g), -1, 1)


class QConv(nn.Conv2d):
    def __init__(self, *a, ternary=False, **k):
        super().__init__(*a, **k)
        self.ternary = ternary

    def forward(self, x):
        w = ste(self.weight, quant_absmean(self.weight.float()).to(self.weight.dtype)) if self.ternary else self.weight
        return self._conv_forward(x, w, self.bias)


class QLinear(nn.Linear):
    def __init__(self, *a, ternary=False, **k):
        super().__init__(*a, **k)
        self.ternary = ternary

    def forward(self, x):
        w = ste(self.weight, quant_absmean(self.weight.float()).to(self.weight.dtype)) if self.ternary else self.weight
        return F.linear(x, w, self.bias)


class WavKANLayer(nn.Module):
    """y_j = sum_i w_ij * psi((z_i - t_ij) / s_ij), psi = Mexican hat; w, s, t learnable per edge (as in E000003)."""

    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__()
        self.norm = nn.BatchNorm1d(d_in, affine=False)
        self.w = nn.Parameter(torch.randn(d_out, d_in) * (init_mult / math.sqrt(d_in)))
        self.t = nn.Parameter(torch.empty(d_out, d_in).uniform_(-1.5, 1.5))
        self.log_s = nn.Parameter(torch.zeros(d_out, d_in))

    def forward(self, x):
        z = (self.norm(x).unsqueeze(1) - self.t) / self.log_s.exp()
        psi = (1 - z * z) * torch.exp(-0.5 * z * z)
        return (psi * self.w).sum(-1)


# model family -> (head kind, head width, ternary). Optimizer is the second factor (see main.py).
FAMILIES = {"mlp": ("mlp", 256, False), "kan": ("wav", 128, False), "tern": ("mlp", 256, True)}
ARMS = [f"{f}_{o}" for f in FAMILIES for o in ("adamw", "muon")]


class Net(nn.Module):
    """E000001-E000007 CNN trunk (conv 64-64-128-128, BN, ReLU, max-pool after blocks 2-4, GAP) + 2-layer head + classifier.
    mlp: dense head; kan: Wav-KAN head of E000003 (width 128); tern: absmean-ternary conv2-4 and head (as E000007), first conv and classifier full precision."""

    def __init__(self, family, init_mult=1.0):
        super().__init__()
        kind, w, tern = FAMILIES[family]
        def block(cin, cout, pool, t):
            L = [QConv(cin, cout, 3, padding=1, bias=False, ternary=t), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            return L + ([nn.MaxPool2d(2)] if pool else [])
        self.trunk = nn.Sequential(*block(3, 64, False, False), *block(64, 64, True, tern), *block(64, 128, True, tern),
                                   *block(128, 128, True, tern), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        if kind == "mlp":
            self.head = nn.Sequential(QLinear(128, w, ternary=tern), nn.BatchNorm1d(w), nn.ReLU(inplace=True),
                                      QLinear(w, w, ternary=tern), nn.BatchNorm1d(w), nn.ReLU(inplace=True))
            for m in self.head:
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=init_mult / math.sqrt(m.in_features)); nn.init.zeros_(m.bias)
        else:
            self.head = nn.Sequential(WavKANLayer(128, w, init_mult), nn.BatchNorm1d(w), WavKANLayer(w, w, init_mult), nn.BatchNorm1d(w))
        self.classifier = nn.Linear(w, 10)

    def forward(self, x):
        return self.classifier(self.head(self.trunk(x)))

    def matrix_params(self):
        """Parameters that Muon handles: conv2-4 weights, dense head weights, KAN amplitude matrices `w` (not the first conv,
        classifier, BN, biases, or the KAN translation/scale parameters)."""
        out = [m.weight for m in list(self.trunk)[3:] if isinstance(m, QConv)]
        out += [m.weight for m in self.head if isinstance(m, nn.Linear)]
        out += [m.w for m in self.head if isinstance(m, WavKANLayer)]
        return out
