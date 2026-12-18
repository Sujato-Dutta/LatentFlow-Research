"""Replay clean, selected seed-42 paths using the archived batch-one timing recipe."""
import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from model import Extension, SETTINGS, ServingMixture
from protocol import LENGTH, load_task, sha
import run


def measure(case, results, data):
    folder = case.location(results)
    info = json.loads((folder/"LatentFlow.json").read_text(encoding="utf-8"))
    if sha(folder/"LatentFlow.pt") != info["checkpoint_sha256"]:
        raise ValueError("LatentFlow checkpoint changed")
    if sha(folder/"Reference.pt") != info["reference_sha256"]:
        raise ValueError("Frozen reference checkpoint changed")
    task = load_task(data,case.dataset,case.horizon,"limited")
    for key in ("dataset_sha256","window_sha256","row_counts"):
        if info["identity"]["data"][key] != task.receipt[key]:
            raise ValueError("Profiling data differ from training receipt")
    base = run.backbone(case)
    if info["selected"] == "reference":
        base.load_state_dict(run.get_checkpoint(folder/"Reference.pt")["state"],strict=True)
        model = base
    elif info["selected"] == "raw":
        fit = Extension(base,task.channels,dimension=SETTINGS[case.dataset][1],
                        coords=6 if case.dataset == "Weather" else 4)
        fit.load_state_dict(run.get_checkpoint(folder/"LatentFlow.pt")["state"],strict=True)
        model = ServingMixture(fit)
    else:
        raise ValueError("Invalid selection receipt")
    model.cuda().eval()
    start = int(task.test[0])
    inp = task.windows[start:start+LENGTH][None].cuda()
    target = task.windows[start+LENGTH:start+LENGTH+case.horizon][None].cuda()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    elapsed = []
    with torch.no_grad():
        for i in range(12):
            torch.cuda.synchronize()
            begin = perf_counter()
            model(inp)
            torch.cuda.synchronize()
            if i >= 2:
                elapsed.append((perf_counter()-begin)*1000.)
        peak = torch.cuda.max_memory_allocated()/2**20
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA],
                                    with_flops=True) as prof:
            model(inp)
    flops = sum(v.flops for v in prof.key_averages())
    result = dict(dataset=case.dataset,horizon=case.horizon,seed=42,model="LatentFlow",
                  checkpoint_sha256=info["checkpoint_sha256"],selected_route=info["selected"],
                  gpu=torch.cuda.get_device_name(),profile_batch_size=len(target),warmups=2,repeats=10,
                  inference_ms_batch=mean(elapsed),flops_per_sample=flops,gflops_per_sample=flops/1e9,
                  parameters_total=sum(p.numel() for p in model.parameters()),peak_inference_gpu_mb=peak,
                  serving_state_mib=sum(t.numel()*t.element_size() for t in model.state_dict().values())/2**20)
    out = results/"seed42_efficiency"/case.dataset/f"h{case.horizon}.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    run.output_json(out,result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=run.ROOT/"results")
    parser.add_argument("--data",type=Path,default=run.ROOT/"data")
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    args = parser.parse_args()
    if not torch.cuda.is_available() or "GH200" not in torch.cuda.get_device_name():
        raise RuntimeError("The archived efficiency table used GH200")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for case in run.shard_cases("headline",args.shard,args.shards,latentflow_seed42=True):
        measure(case,args.results,args.data)


if __name__ == "__main__":
    main()
