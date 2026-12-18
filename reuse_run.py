"""Run only the additional fits needed by the archive-reuse study."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path

import torch

import run
from protocol import ABLATION_SEED, score, source_receipt


def tasks(block, shard, shards):
    phase = "headline" if block == "repeats" else block
    planned = run.shard_cases(phase, shard, shards)
    return [c for c in planned if c.seed != ABLATION_SEED] if block == "repeats" else planned


def score_only(model, task, device, pilot):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.to(device)
    try:
        return {"score": score(model, task, task.test, device)}
    finally:
        model.cpu()


@contextmanager
def no_new_profiles():
    # Keep the already deployed seed-42 trainer byte-identical. Only its
    # post-fit evaluator changes in this single-process worker.
    original = run.test_and_profile
    run.test_and_profile = score_only
    try:
        yield
    finally:
        run.test_and_profile = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", choices=("repeats", "ablations", "controls"))
    parser.add_argument("--data", type=Path, default=run.ROOT/"data")
    parser.add_argument("--output", type=Path, default=run.ROOT/"results")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    planned = tasks(args.block, args.shard, args.shards)
    args.latentflow_seed42 = args.block == "repeats"
    if args.plan:
        print(json.dumps([dict(asdict(c), models=("Reference", "LatentFlow")
                               if args.latentflow_seed42 else c.models) for c in planned], indent=2))
        return
    args.device = torch.device("cuda")
    if not torch.cuda.is_available() or "GH200" not in torch.cuda.get_device_name(args.device):
        raise RuntimeError("Vista GH200 is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(min(8, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    source = source_receipt()
    with no_new_profiles():
        for case in planned:
            run.run_case(case, args, source)


if __name__ == "__main__":
    main()
