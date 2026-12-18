"""Replay the selected serving paths of the 28 fixed-budget fits; no training."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import pandas as pd
import torch

import final_checks as audit
import run
from model import ServingMixture
from protocol import LENGTH, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--results", type=Path, default=run.ROOT/"results")
    args = parser.parse_args()
    device = torch.device("cuda")
    audit.require(torch.cuda.is_available() and "GH200" in torch.cuda.get_device_name(device), "Use GH200")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = args.results/"final_checks"
    rows = []
    for case in run.shard_cases("headline", 0, 1, latentflow_seed42=True):
        path = out/"budget"/case.dataset/f"h{case.horizon}"/"seed42"
        info = audit.read(path/"LatentFlow10.json")
        task, identity = audit.task_and_identity(case, args.data, device)
        identity.update(schedule=audit.SCHEDULE, lr=audit.RATE, runner_sha256=sha(audit.__file__))
        identity = json.loads(json.dumps(identity))
        audit.require(run.already_done(path, "LatentFlow10", identity), f"Invalid fit: {path}")
        fit = run.get_checkpoint(path/"LatentFlow10.pt")
        train = info["training"]
        route = ("raw" if train["extension"]["selected"]["validation"] <
                 train["reference"]["selected"]["validation"] else "reference")
        audit.require(fit["identity"] == identity and fit["selected"] == info["selected"] == route,
                      f"Invalid deployment selection: {path}")
        model = audit.extension(case, run.backbone(case), task.channels, "LatentFlow")
        model.load_state_dict(fit["state"], strict=True)
        serving = ServingMixture(model) if route == "raw" else model.reference
        start = int(task.test[0])
        profile = audit.measure(serving, task.windows[start:start+LENGTH].unsqueeze(0), device)
        rows.append(dict(**asdict(case), route=route, checkpoint_sha256=info["checkpoint_sha256"],
                         profile_protocol=audit.PROFILE_PROTOCOL, device=identity["device"], **profile))
        print(f"budget-profile {case.dataset} h={case.horizon} route={route} ms={profile['latency_ms']:.3f}",
              flush=True)
        del model, serving
    audit.require(len(rows) == 28, "Incomplete profile")
    frame = pd.DataFrame(rows)
    frame.to_csv(out/"budget_profiles_seed42.csv", index=False)
    print(frame[list(audit.METRICS)].mean().to_string(), flush=True)
    print(frame.route.value_counts().to_string(), flush=True)


if __name__ == "__main__":
    main()
