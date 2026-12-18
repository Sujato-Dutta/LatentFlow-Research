"""Clean deterministic LatentFlow, its AVP reference, and direct adaptation."""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


WIDTHS = (1, 3, 7, 17)
SETTINGS = {
    "ETTh1": ((16, 32, 48), 16, .05),
    "ETTh2": ((16, 32, 48), 8, .001),
    "ETTm1": ((8, 24, 48), 8, .01),
    "ETTm2": ((8, 16, 32), 8, .001),
    "Weather": ((8, 16, 32), 16, .001),
    "Electricity": ((8, 16, 32), 16, .001),
    "Traffic": ((8, 16, 32), 16, .001),
}


def normalize(x):
    mean = x.mean(1, keepdim=True).detach()
    std = x.std(1, unbiased=False, keepdim=True).detach().clamp_min(1e-5)
    return (x - mean) / std, mean, std


def summaries(x):
    return torch.stack(((x[:, -1] - x[:, 0]).mean(-1), x.std((1, 2), unbiased=False),
                        x.diff(dim=1).abs().mean((1, 2)), x[:, -1].abs().mean(-1)), -1)


def router(features, hidden, outputs, dropout=0.):
    layers = [nn.LayerNorm(features), nn.Linear(features, hidden), nn.GELU()]
    if dropout:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers, nn.Linear(hidden, outputs))


def patch_mlp(in_dim, hidden, out_dim):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(.05),
                         nn.Linear(hidden, out_dim))


def per_channel(layer, x):
    return layer(x.transpose(1, 2)).transpose(1, 2)


def mix(weights, predictions):
    return (weights[:, :, None, None] * torch.stack(predictions, dim=1)).sum(1)


class FieldBlock(nn.Module):
    def __init__(self, width, neighborhood):
        super().__init__()
        if neighborhood not in ("adaptive", "static", *(f"fixed{k}" for k in WIDTHS)):
            raise ValueError(neighborhood)
        self.neighborhood = neighborhood
        widths = (int(neighborhood[5:]),) if neighborhood.startswith("fixed") else WIDTHS
        self.filters = nn.ModuleDict({str(k): nn.Conv2d(width, width, (k, 3),
                                    padding=(k // 2, 1), groups=width, bias=False) for k in widths})
        if len(widths) > 1:
            self.gate = router(width, max(width // 2, 8), len(widths))
        if neighborhood == "static":
            # The same router tensors stay trainable, but no sample enters the router.
            self.register_buffer("constant_context", torch.linspace(-1., 1., width)[None])
        self.norm = nn.BatchNorm2d(width)
        self.ffn = nn.Sequential(nn.Conv2d(width, 2 * width, 1), nn.GELU(), nn.Dropout(.05),
                                 nn.Conv2d(2 * width, width, 1), nn.Dropout(.05))

    def weights(self, field):
        ctx = self.constant_context if self.neighborhood == "static" else field.mean((2, 3))
        return torch.softmax(self.gate(ctx), -1)

    def forward(self, field):
        if len(self.filters) == 1:
            mixed = next(iter(self.filters.values()))(field)
        else:
            weights = self.weights(field)
            mixed = sum(weights[:, i, None, None, None] * layer(field)
                        for i, layer in enumerate(self.filters.values()))
        return field + self.ffn(F.gelu(self.norm(mixed)))


class Scale(nn.Module):
    def __init__(self, length, horizon, patch, width, neighborhood):
        super().__init__()
        self.patch, self.length, self.horizon, self.width = patch, length, horizon, width
        self.past, self.future = math.ceil(length / patch), math.ceil(horizon / patch)
        hidden = max(width, 2 * patch)
        self.embedding = nn.Sequential(patch_mlp(patch, hidden, width), nn.LayerNorm(width))
        self.decode = patch_mlp(width, hidden, patch)
        self.project = nn.Sequential(nn.LayerNorm(self.past),
                                     patch_mlp(self.past, max(self.past, self.future), self.future))
        self.blocks = nn.ModuleList(FieldBlock(width, neighborhood) for _ in range(2))

    def patches(self, x):
        x = F.pad(x, (0, 0, 0, self.past * self.patch - self.length))
        return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], self.past, self.patch)

    def unpatch(self, tokens, length):
        return self.decode(tokens).flatten(-2).transpose(1, 2)[:, :length]

    def future_from_field(self, u):
        return self.unpatch(self.project(u).permute(0, 2, 3, 1).contiguous(), self.horizon)

    def forward(self, x, reconstruct=False):
        tokens = self.embedding(self.patches(x))
        u = tokens.permute(0, 3, 1, 2).contiguous()
        for block in self.blocks:
            u = block(u)
        pred = self.future_from_field(u)
        return (pred, F.l1_loss(self.unpatch(tokens, self.length), x)) if reconstruct else pred


class LinearBank(nn.Module):
    def __init__(self, length, horizon):
        super().__init__()
        self.centered, self.trend, self.residual = [nn.Linear(length, horizon) for _ in range(3)]
        self.gate = router(5, 32, 4, .05)
        self.register_buffer("t", torch.linspace(-1., 1., length)[None, :, None])
        self.register_buffer("future", 1. + 2. / (length - 1) * torch.arange(1, horizon + 1)[None, :, None])
        nn.init.zeros_(self.centered.weight)
        nn.init.zeros_(self.centered.bias)
        for layer in (self.trend, self.residual):
            nn.init.xavier_uniform_(layer.weight, gain=.2)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.gate[-1].weight)
        with torch.no_grad():
            self.gate[-1].bias.copy_(torch.tensor([.75, -.75, .25, .25]))

    def forward(self, x, context):
        def smooth(k):
            return F.avg_pool1d(F.pad(x.transpose(1, 2), (k // 2, k // 2), mode="replicate"),
                                k, stride=1).transpose(1, 2)

        k = max(3, min(25, x.shape[1] - (1 - x.shape[1] % 2)))
        trend = .35 * smooth(7) + .65 * smooth(k)
        last = x[:, -1:]
        mean = x.mean(1, keepdim=True)
        time = self.t - self.t.mean()
        slope = ((x - mean) * time).sum(1, keepdim=True) / time.square().sum()
        error = (x - mean - slope * self.t).square().mean((1, 2)).unsqueeze(-1)
        weights = torch.softmax(self.gate(torch.cat((context, error), -1)), -1)
        candidates = [per_channel(self.centered, x - last) + last,
                      per_channel(self.trend, trend) + per_channel(self.residual, x - trend),
                      mean + slope * self.future, last.expand(-1, self.future.shape[1], -1)]
        return mix(weights, candidates), weights.amax(-1, keepdim=True), error


class AVP(nn.Module):
    def __init__(self, length, horizon, patches, neighborhood="adaptive", *, bank=True, direct=True, width=128):
        super().__init__()
        self.length, self.horizon = length, horizon
        self.scales = nn.ModuleList(Scale(length, horizon, p, width, neighborhood) for p in patches)
        self.direct = nn.Linear(length, horizon) if direct else None
        self.component_gate = router(4, 32, len(patches) + int(direct))
        self.strength = nn.Parameter(torch.tensor(-.5))
        self.bank = LinearBank(length, horizon) if bank else None
        if bank:
            self.outer_gate = router(6, 32, 2, .05)
            nn.init.zeros_(self.outer_gate[-1].weight)
            with torch.no_grad():
                self.outer_gate[-1].bias.copy_(torch.tensor([.65, .15]))

    def combine(self, x, decoded_scales):
        context = summaries(x)
        parts = ([per_channel(self.direct, x)] if self.direct is not None else []) + decoded_scales
        field = torch.sigmoid(self.strength) * mix(torch.softmax(self.component_gate(context), -1), parts)
        if self.bank is None:
            return field
        bank, confidence, fit_error = self.bank(x, context)
        outer = torch.softmax(self.outer_gate(torch.cat((context, confidence, fit_error), -1)), -1)
        return mix(outer, [field, bank])

    def adaptation_modules(self, depth=2):
        if depth == 0:
            return []
        modules = [self.component_gate]
        if self.bank is not None:
            modules.append(self.outer_gate)
        return modules + [m for s in self.scales for m in (*s.blocks[-depth:], s.project, s.decode)]

    def restrict_extension(self, change):
        indices = list(range(len(self.scales) + int(self.direct is not None)))
        if change == "drop_bank":
            self.bank = None
            del self.outer_gate
        if change == "drop_direct":
            self.direct = None
            indices = indices[1:]
        if change == "single_scale":
            i = len(self.scales)//2
            self.scales = nn.ModuleList([self.scales[i]])
            indices = [0, i+1] if self.direct is not None else [i]
        if len(indices) != self.component_gate[-1].out_features:
            old = self.component_gate[-1]
            new = nn.Linear(old.in_features,len(indices))
            with torch.no_grad():
                new.weight.copy_(old.weight[indices])
                new.bias.copy_(old.bias[indices])
            self.component_gate[-1] = new.requires_grad_(False)

    def forward(self, inputs, *, reconstruct=False):
        x, mean, std = normalize(inputs)
        results = [scale(x, reconstruct=reconstruct) for scale in self.scales]
        if reconstruct:
            preds, penalties = zip(*results)
            return self.combine(x, list(preds)) * std + mean, torch.stack(penalties).mean()
        return self.combine(x, results) * std + mean


class TemporalCoordinates(nn.Module):
    def __init__(self, dimension, coords, raw=False):
        super().__init__()
        self.raw = raw
        if not raw:
            self._encoder(dimension)
        self.filters = nn.ModuleList(nn.Conv1d(dimension, dimension, k, padding=k//2, groups=dimension,
                                               bias=False) for k in (3, 5, 9, 15, 23, 31)[:coords]) if coords > 1 else None
        if self.filters is not None:
            self.gains = nn.Parameter(torch.full((coords,), .10))
            with torch.no_grad():
                for layer in self.filters:
                    layer.weight.fill_(1. / layer.kernel_size[0])

    def _encoder(self, dimension):
        self.embed = nn.Linear(3, dimension, bias=False)
        self.causal = nn.Sequential(nn.Conv1d(dimension, 32, 5), nn.GELU(), nn.Conv1d(32, dimension, 1))
        self.readout = nn.Linear(dimension, 1, bias=False)
        self.residual_gain = nn.Parameter(torch.tensor(-2.))
        with torch.no_grad():
            for layer in (self.embed, self.readout):
                layer.weight.zero_()
                layer.weight[0, 0] = 1.
            self.causal[0].bias.zero_()
            self.causal[-1].weight.zero_()
            self.causal[-1].bias.zero_()

    def decode(self, z):
        return z if self.raw else self.readout(z)

    def forward(self, x):
        if self.raw:
            z = x.unsqueeze(-1)
        else:
            dx = F.pad(x.diff(dim=1), (0, 0, 1, 0))
            ddx = F.pad(dx.diff(dim=1), (0, 0, 1, 0))
            z = self.embed(torch.stack((x, dx, ddx), -1))
        b, length, c, d = z.shape
        z_flat = z.permute(0, 2, 3, 1).reshape(b * c, d, length)
        if not self.raw:
            z_flat = z_flat + .25 * self.residual_gain.sigmoid() * self.causal(F.pad(z_flat, (4, 0))).tanh()
        z = z_flat.reshape(b, c, d, length).permute(0, 3, 1, 2)
        if self.filters is None:
            return z, z.unsqueeze(2)
        filtered = torch.stack([f(z_flat).reshape(b, c, d, length).permute(0, 3, 1, 2)
                                for f in self.filters], 2)
        gains = .05 * self.gains.tanh()[None, None, :, None, None]
        coordinates = z.unsqueeze(2) / len(self.filters) + gains * (filtered - filtered.mean(2, keepdim=True))
        return z, coordinates


class StructuredAVP(nn.Module):
    def __init__(self, base, dimension, coords, change="none"):
        super().__init__()
        dimension = 1 if change == "raw_prefix" else dimension
        coords = 1 if change == "one_coordinate" else coords
        self.base, self.coords, self.change = base, coords, change
        self.temporal = TemporalCoordinates(dimension, coords, raw=change == "raw_prefix")
        self.adapters = nn.ModuleList()
        self.film = nn.ParameterList() if change not in ("no_film","one_coordinate") else None
        self.router = router(coords + 1, 32, coords) if coords > 1 and change != "uniform_router" else None
        if self.router is not None:
            nn.init.zeros_(self.router[-1].weight)
            nn.init.zeros_(self.router[-1].bias)
        for s in base.scales:
            adapter = nn.Linear(s.patch * dimension, s.patch, bias=False)
            with torch.no_grad():
                adapter.weight.copy_(torch.eye(s.patch).repeat_interleave(dimension, 1))
                adapter.weight[:, torch.arange(s.patch * dimension) % dimension != 0] = 0.
            self.adapters.append(adapter)
            if self.film is not None:
                self.film.append(nn.Parameter(torch.zeros(len(s.blocks), 2, coords, s.width)))

    def forward(self, inputs, *, reconstruct=False):
        x, mean, std = normalize(inputs)
        z, coords = self.temporal(x)
        b, length, q, c, d = coords.shape
        if self.router is None:
            weights = coords.new_full((b,q), 1./q)
        else:
            energy = coords.square().mean((1, 3, 4)).log1p()
            horizon = energy.new_full((b, 1), math.log1p(self.base.horizon) / math.log(721.))
            weights = torch.softmax(self.router(torch.cat((energy, horizon), -1)), -1)
        recon = self.temporal.decode(coords.sum(2)).squeeze(-1)
        if self.change == "early_fusion":
            coords = (coords * weights[:,None,:,None,None]).sum(2,keepdim=True).expand_as(coords)
            weights = coords.new_full((b,q),1./q)
        preds = []
        for i, (s, adapter) in enumerate(zip(self.base.scales, self.adapters)):
            patches = F.pad(coords, (0, 0, 0, 0, 0, 0, 0, s.past * s.patch - length))
            patches = patches.reshape(b, s.past, s.patch, q, c, d).permute(0, 3, 4, 1, 2, 5)
            patches = patches.reshape(b*q, c, s.past, s.patch*d)
            field = s.embedding(adapter(patches)).permute(0, 3, 1, 2).contiguous()
            for j, block in enumerate(s.blocks):
                if self.film is None:
                    field = block(field)
                    continue
                modulation = self.film[i][j]
                scale, shift = (.1 * modulation.tanh()).unbind()
                field = block(field).reshape(b, q, s.width, c, s.past)
                field = field * (1. + scale[None, :, :, None, None]) + shift[None, :, :, None, None]
                field = field.reshape(b*q, s.width, c, s.past)
            pred = s.future_from_field(field).reshape(b, q, s.horizon, c)
            preds.append((weights[:, :, None, None] * pred).sum(1))
        forecast = self.base.combine(recon, preds) * std + mean
        if not reconstruct:
            return forecast
        structural = self.temporal.decode(z).squeeze(-1)
        fidelity = (F.mse_loss(recon, x) + F.mse_loss(structural, x)) / x.square().mean().clamp_min(1e-6)
        return forecast, fidelity


class PointMixture(nn.Module):
    """The mixture and auxiliary density are separate from the deployment selector."""
    def __init__(self, horizon, channels, components, density=True):
        super().__init__()
        self.trunk = nn.Sequential(nn.LayerNorm(5), nn.Linear(5, 32), nn.GELU())
        self.location_gate = nn.Linear(32, components) if components > 1 else None
        if self.location_gate is not None:
            nn.init.zeros_(self.location_gate.weight)
            with torch.no_grad():
                self.location_gate.bias.copy_(torch.tensor([2., -2.]))
        if not density:
            return
        self.context_scale = nn.Linear(32, components)
        self.horizon = nn.Parameter(torch.full((components, horizon, 1), math.log(math.expm1(.5))))
        self.channel = nn.Parameter(torch.zeros(components, 1, channels))
        self.raw_df = nn.Parameter(torch.full((components,), -2.))
        nn.init.zeros_(self.context_scale.weight)
        nn.init.zeros_(self.context_scale.bias)

    def context(self, inputs):
        x = normalize(inputs)[0]
        return self.trunk(torch.cat((summaries(x), x.abs().amax((1, 2))[:, None]), -1))

    def nll(self, means, targets, context, logits=None):
        raw = self.horizon[None] + self.channel[None] + self.context_scale(context)[:, :, None, None]
        scale = F.softplus(raw).clamp_min(1e-4)
        df = (2.1 + 27.9 * self.raw_df.sigmoid())[None, :, None, None]
        logp = (torch.lgamma((df+1.)/2.) - torch.lgamma(df/2.) - .5 * (df*math.pi).log()
                - scale.log() - ((df+1.)/2.) * (((targets[:, None]-means)/scale).square()/df).log1p())
        return -logp.mean() if logits is None else -(logp + logits.log_softmax(1)[:, :, None, None]).logsumexp(1).mean()

    @torch.no_grad()
    def initialize(self, single):
        self.trunk.load_state_dict(single.trunk.state_dict())
        for key in ("horizon", "channel", "raw_df"):
            getattr(self, key).copy_(getattr(single, key).expand_as(getattr(self, key)))
        self.context_scale.weight.copy_(single.context_scale.weight.expand_as(self.context_scale.weight))
        self.context_scale.bias.copy_(single.context_scale.bias.expand_as(self.context_scale.bias))


class Extension(nn.Module):
    def __init__(self, reference, channels, *, dimension=None, coords=None, change="none"):
        super().__init__()
        self.reference = copy.deepcopy(reference).requires_grad_(False)
        adapted = copy.deepcopy(reference).requires_grad_(False)
        self.structured = dimension is not None
        adapted.restrict_extension(change)
        self.adapted = StructuredAVP(adapted, dimension, coords, change) if self.structured else adapted
        self.active_base = adapted.adaptation_modules({"frozen":0,"last_one":1}.get(change,2))
        for module in self.active_base:
            module.requires_grad_(True)
        self.use_density = change != "no_density"
        self.head = PointMixture(reference.horizon, channels, 2, density=self.use_density)

    def train(self, mode=True):
        super().train(mode)
        self.reference.eval()
        base = self.adapted.base if self.structured else self.adapted
        base.eval()
        for module in self.active_base:
            module.train(mode)
        return self

    def forward(self, inputs, *, targets=None, representation_weight=0.):
        context = self.head.context(inputs)
        logits = self.head.location_gate(context)
        fidelity = None
        if targets is not None and self.structured and representation_weight > 0.:
            candidate, fidelity = self.adapted(inputs, reconstruct=True)
        else:
            candidate = self.adapted(inputs)
        means = torch.stack((self.reference(inputs), candidate), 1)
        pred = (logits.softmax(1)[:, :, None, None] * means).sum(1)
        if targets is None:
            return pred
        loss = F.mse_loss(pred, targets)
        if self.use_density:
            loss = loss + .02 * self.head.nll(means, targets, context, logits)
        if fidelity is not None:
            loss = loss + representation_weight * fidelity
        return loss


class ServingMixture(nn.Module):
    """Point route with only the modules used by point inference."""
    def __init__(self, fit):
        super().__init__()
        self.reference = fit.reference
        self.adapted = fit.adapted
        self.trunk = fit.head.trunk
        self.gate = fit.head.location_gate

    def forward(self, inputs):
        x = normalize(inputs)[0]
        context = self.trunk(torch.cat((summaries(x), x.abs().amax((1, 2))[:, None]), -1))
        return mix(self.gate(context).softmax(1), [self.reference(inputs), self.adapted(inputs)])
