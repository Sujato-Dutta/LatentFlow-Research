"""One data split, scoring path, and optimization budget for the reruns."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
import random
from statistics import median
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from model import AVP, PointMixture
from baselines import VPNet
from baselines.xcpd import DLinearXCPD


LENGTH = 96
HORIZONS = (96, 192, 336, 720)
SEEDS = (42, 43, 44, 45, 46)
ABLATION_SEED = 42
DATA = {**{d: (f"ETT-small/{d}.csv", 7) for d in ("ETTh1", "ETTh2", "ETTm1", "ETTm2")},
        "Weather": ("weather/weather.csv", 21), "Electricity": ("electricity/electricity.csv", 321),
        "Traffic": ("traffic/traffic.csv", 862)}
FULL_DATA = tuple(d for d in DATA if d != "Traffic")
DIAGNOSTIC = ("ETTh2", "Weather", "Electricity", "Traffic")
PROTOCOL = "latentflow-clean-five-seed-v3"
WINDOW_SEED = 42


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def source_receipt():
    root = Path(__file__).resolve().parent
    files = [root/name for name in ("model.py", "run.py", "protocol.py", "data_manifest.json")]
    files += list((root/"baselines").rglob("*.py"))
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(files)}


def array_digest(*arrays):
    digest = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        digest.update(repr((a.shape, a.dtype.str)).encode())
        digest.update(memoryview(a).cast("B"))
    return digest.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sample(indices, amount, seed):
    if amount is None or len(indices) <= amount:
        return indices
    return np.sort(np.random.default_rng(seed).choice(indices, amount, replace=False))


@dataclass
class Task:
    dataset: str
    horizon: int
    windows: torch.Tensor
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    receipt: dict

    @property
    def channels(self):
        return self.windows.shape[1]

    def reordered(self, permutation_seed):
        order = np.random.default_rng(permutation_seed).permutation(self.channels)
        values = self.windows[:, order].contiguous()
        return Task(self.dataset, self.horizon, values, self.train, self.val, self.test,
                    dict(self.receipt, permutation_seed=permutation_seed, channel_order=order.tolist(),
                         channel_order_sha256=array_digest(order)))


def load_task(root, dataset, horizon, regime, *, pilot=False):
    filename, expected_channels = DATA[dataset]
    path = Path(root) / filename
    frame = pd.read_csv(path).select_dtypes(include="number")
    raw = frame.to_numpy(dtype=np.float64)
    if raw.shape[1] != expected_channels or not np.isfinite(raw).all():
        raise ValueError(f"{dataset}: expected {expected_channels} finite numeric columns, got {raw.shape[1]}")
    n = len(raw)
    if dataset.startswith("ETT"):
        day = 24 if dataset.startswith("ETTh") else 96
        train_end, val_end, test_end = (m*30*day for m in (12, 16, 20))
    else:
        train_end = int(.7*n)
        val_end, test_end = train_end + int(.1*n), n
    if test_end > n or regime not in ("limited", "full"):
        raise ValueError(f"Invalid split: {dataset}, {n} rows, {regime}")
    std = raw[:train_end].std(0)
    values = ((raw - raw[:train_end].mean(0)) / np.where(std < 1e-8, 1., std)).astype(np.float32)
    bounds = ((0, train_end), (train_end, val_end), (val_end, test_end))
    train, val, test = [np.arange(max(0, start-LENGTH), stop-LENGTH-horizon+1, dtype=np.int64)
                        for start, stop in bounds]
    if regime == "limited":
        train, val = _sample(train, 2048, WINDOW_SEED), _sample(val, 1024, WINDOW_SEED+5000)
    if pilot:
        train, val, test = (_sample(a, 4 if dataset in ("Traffic","Electricity") else 8, WINDOW_SEED)
                            for a in (train, val, test))
    for starts, (start, stop) in zip((train, val, test), bounds):
        if not len(starts) or starts.min()+LENGTH < start or starts.max()+LENGTH+horizon > stop:
            raise ValueError(f"Missing or invalid windows for {dataset}, H={horizon}, split={start}:{stop}")
    receipt = dict(dataset_sha256=sha(path), column_names=frame.columns.tolist(), split_bounds=bounds,
                   window_sha256=array_digest(train, val, test), row_counts=[len(x) for x in (train,val,test)],
                   permutation_seed=None, window_seed=WINDOW_SEED)
    return Task(dataset, horizon, torch.from_numpy(values), train, val, test, receipt)


class Windows(Dataset):
    def __init__(self, task, starts):
        self.task, self.starts = task, starts

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        start = self.starts[i]
        stop = start + LENGTH
        return self.task.windows[start:stop], self.task.windows[stop:stop+self.task.horizon]


def batch_size(task):
    return 4 if task.channels >= 321 else 16


def loader(task, starts, device, *, shuffle=False, seed=0):
    return DataLoader(Windows(task, starts), batch_size=batch_size(task), shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), pin_memory=device.type == "cuda")


@torch.inference_mode()
def score(model, task, starts, device):
    model.eval()
    sse, sae, n = 0., 0., 0
    for x, y in loader(task, starts, device):
        prediction = model(x.to(device, non_blocking=True))
        if prediction.shape != y.shape:
            raise ValueError(f"Forecast shape mismatch: {prediction.shape} vs {y.shape}")
        e = prediction - y.to(device, non_blocking=True)
        sse += e.square().sum(dtype=torch.float64).item()
        sae += e.abs().sum(dtype=torch.float64).item()
        n += e.numel()
    if n == 0 or not math.isfinite(sse + sae):
        raise FloatingPointError("Invalid scores")
    return dict(mse=sse/n, mae=sae/n, windows=len(starts))


def clone(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def fit(model, task, device, *, epochs, lr, seed, mode, representation_weight=0., reference=None):
    model.to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=1e-4)
    history, best_score, best_state = [], float("inf"), None
    train = loader(task, task.train, device, shuffle=True, seed=seed)
    steps = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()

    def loss(x, y):
        if mode == "mixture":
            return model(x, targets=y, representation_weight=representation_weight)
        if mode == "density":
            with torch.no_grad():
                mean = reference(x)
            return model.nll(mean[:, None], y, model.context(x))
        if isinstance(model, (AVP, VPNet)):
            mean, aux = model(x, reconstruct=True)
            return F.mse_loss(mean, y) + (.03 if isinstance(model, AVP) else .1) * aux
        mse = F.mse_loss(model(x), y)
        return mse + model.auxiliary_loss() if isinstance(model, DLinearXCPD) else mse

    for epoch in range(epochs):
        model.train()
        weighted_loss, total_seen = 0., 0
        actual_batch = batch_size(task)
        accumulation = 16 // actual_batch
        optimizer.zero_grad(set_to_none=True)
        for idx, (x, y) in enumerate(train):
            size = len(x)
            objective = loss(x.to(device, non_blocking=True), y.to(device, non_blocking=True))
            if not torch.isfinite(objective):
                raise FloatingPointError(f"{mode}: nonfinite training objective")
            group_end = min((idx//accumulation + 1) * accumulation * actual_batch, len(task.train))
            group_size = group_end - (idx//accumulation) * accumulation * actual_batch
            (objective * (size/group_size)).backward()
            if (idx+1) % accumulation == 0 or idx+1 == len(train):
                torch.nn.utils.clip_grad_norm_(parameters, 5., error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
            weighted_loss += float(objective.detach()) * size
            total_seen += size
        if mode == "density":
            model.eval()
            with torch.inference_mode():
                total = sum(float(loss(x.to(device), y.to(device))) * len(x)
                            for x, y in loader(task, task.val, device))
            metric = total / len(task.val)
        else:
            metric = score(model, task, task.val, device)["mse"]
        if math.isfinite(metric) and metric < best_score:
            best_score, best_state = metric, clone(model)
            best_epoch = epoch+1
        history.append(dict(epoch=epoch+1, validation=metric, train_loss=weighted_loss/total_seen,
                            optimizer_steps=steps, lr=lr))
        print(f"{task.dataset} H={task.horizon} {mode} lr={lr:g} {epoch+1}/{epochs} val={metric:.7f}", flush=True)
    if best_state is None:
        raise FloatingPointError("No finite validation checkpoint")
    model.load_state_dict(best_state, strict=True)
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return dict(best_epoch=best_epoch, validation=best_score, epochs=history, optimizer_steps=steps,
                fit_seconds=time.perf_counter()-start)


def fit_reference_density(reference, task, device, seed, epochs):
    seed_all(seed)
    head = PointMixture(task.horizon, task.channels, 1)
    audit = fit(head, task, device, epochs=epochs, lr=1e-3, seed=seed, mode="density", reference=reference)
    return head, audit


def profile(model, sample, device, *, pilot=False):
    model.eval()
    model.to(device)
    x = sample.to(device)
    if device.type != "cuda":
        if not pilot:
            raise RuntimeError("Final profiling requires a GH200 CUDA device")
        return dict(device="cpu", total_parameters=sum(p.numel() for p in model.parameters()))
    gpu = torch.cuda.get_device_name(device)
    if "GH200" not in gpu:
        raise RuntimeError(f"Expected GH200 for matched profiling, got {gpu}")
    warmup, repetitions = (1, 2) if pilot else (5, 30)
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize(device)
        resident = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        timed = []
        for _ in range(repetitions):
            start = time.perf_counter()
            model(x)
            torch.cuda.synchronize(device)
            timed.append((time.perf_counter()-start)*1000)
        peak = torch.cuda.max_memory_allocated(device)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as prof:
            model(x)
            torch.cuda.synchronize(device)
        flops = sum(e.flops for e in prof.key_averages())
    return dict(device=gpu, total_parameters=sum(p.numel() for p in model.parameters()),
                model_state_mib=sum(v.numel()*v.element_size() for v in model.state_dict().values())/2**20,
                batch=1, warmup=warmup, repetitions=repetitions, latency_ms=median(timed),
                flops=flops, gflops=flops/1e9, peak_mib=peak/2**20, incremental_mib=(peak-resident)/2**20)
