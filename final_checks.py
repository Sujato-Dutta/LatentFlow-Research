"""Fit the fixed-budget control and replay all three deployed paths in isolation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import pandas as pd
import torch

import run
from model import Extension, PointMixture, SETTINGS, ServingMixture
from protocol import DATA, LENGTH, PROTOCOL, SEEDS, clone, fit, load_task, score, sha, source_receipt
from report import contrast
from reuse_report import checked_match


RATE = 7e-4
SCHEDULE = {"reference": 4, "density": 2, "extension": 4}
NAMES = ("Reference", "Direct", "LatentFlow")
METRICS = ("latency_ms", "gflops", "total_parameters", "peak_mib")
PROFILE_PROTOCOL = "isolated-gh200-fp32-b1-w2-n10-steady-v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def task_and_identity(case, data, device, pilot=False):
    task = load_task(data, case.dataset, case.horizon, "limited", pilot=pilot)
    expected = read(run.ROOT/"data_manifest.json")[DATA[case.dataset][0]]
    require(task.receipt["dataset_sha256"] == expected, f"Dataset checksum differs: {case.dataset}")
    return task, dict(protocol=PROTOCOL, case=asdict(case), data=task.receipt, source=source_receipt(),
                      torch=str(torch.__version__), precision="float32 TF32 off",
                      device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu")


def extension(case, reference, channels, name):
    return Extension(reference, channels, dimension=SETTINGS[case.dataset][1] if name == "LatentFlow" else None,
                     coords=6 if case.dataset == "Weather" else 4)


def budget_fit(args, case, device, task, identity):
    out = args.results/"final_checks"/("budget_pilot" if args.pilot else "budget") / (
        f"{case.dataset}/h{case.horizon}/seed{case.seed}")
    out.mkdir(parents=True, exist_ok=True)
    identity = json.loads(json.dumps(identity | {"schedule": SCHEDULE, "lr": RATE, "runner_sha256": sha(__file__)}))
    with run.case_lock(out):
        name = "LatentFlow10"
        if run.already_done(out, name, identity):
            return
        ref_state, ref = run.train_best(lambda: run.backbone(case), (RATE,), task, device, case.seed,
                                        SCHEDULE["reference"], "mean", trial_dir=out/"reference", identity=identity)
        reference = run.backbone(case)
        reference.load_state_dict(ref_state, strict=True)
        reference.eval().requires_grad_(False)
        path = out/"density.pt"
        if path.exists():
            saved = run.get_checkpoint(path)
            require(saved["identity"] == identity, f"Stale density fit: {path}")
            head_state, density = saved["state"], saved["training"]
        else:
            run.seed_all(case.seed)
            head = PointMixture(task.horizon, task.channels, 1)
            density = fit(head, task, device, epochs=SCHEDULE["density"], lr=RATE,
                          seed=case.seed, mode="density", reference=reference.to(device))
            head_state = clone(head)
            head.cpu()
            reference.cpu()
            run.save(path, dict(identity=identity, state=head_state, training=density))

        def make():
            model = extension(case, reference, task.channels, "LatentFlow")
            head = PointMixture(task.horizon, task.channels, 1)
            head.load_state_dict(head_state, strict=True)
            model.head.initialize(head)
            return model

        state, adapted = run.train_best(make, (RATE,), task, device, case.seed, SCHEDULE["extension"], "mixture",
                                       SETTINGS[case.dataset][2], trial_dir=out/"extension", identity=identity)
        use_extension = adapted["selected"]["validation"] < ref["selected"]["validation"]
        selected = "raw" if use_extension else "reference"
        checkpoint = out/f"{name}.pt"
        run.save(checkpoint, dict(state=state, identity=identity, selected=selected))
        model = make()
        model.load_state_dict(state, strict=True)
        scores = {}
        for route, predictor in (("reference", reference), ("raw", ServingMixture(model))):
            scores[route] = score(predictor.to(device), task, task.test, device)
            predictor.cpu()
        run.output_json(out/f"{name}.json", dict(model=name, identity=identity, selected=selected,
                        checkpoint_sha256=sha(checkpoint), scores=scores,
                        training={"reference": ref, "density": density, "extension": adapted}))
    print(f"budget-result dataset={case.dataset} h={case.horizon} seed={case.seed} route={selected} "
          f"mse={scores[selected]['mse']:.8f} mae={scores[selected]['mae']:.8f}", flush=True)


def replay_model(case, results, task, identity, name, ref, ref_payload):
    folder = case.location(results)
    model = run.backbone(case)
    if name == "Reference":
        info = ref
        route = "reference"
    else:
        origin = (results/"direct_study"/case.dataset/f"h{case.horizon}"/f"seed{case.seed}"
                  if name == "Direct" else folder)
        info = read(origin/f"{name}.json")
        require(run.already_done(origin, name, identity), f"Invalid {name} checkpoint: {origin}")
        require(info["reference_sha256"] == ref["checkpoint_sha256"], "Reference mismatch")
        validation = ref["training"]["selected"]["validation"]
        route = "raw" if info["training"]["selected"]["validation"] < validation else "reference"
        require(info["selected"] == route and info["paths"][route] == info["paths"]["selected"]
                and info["paths"]["reference"] == ref["paths"]["selected"], "Stored selection does not replay")
        if route == "raw":
            fit_model = extension(case, model, task.channels, name)
            fit_model.load_state_dict(run.get_checkpoint(origin/f"{name}.pt")["state"], strict=True)
            require(all(torch.equal(v, ref_payload[k]) for k, v in fit_model.reference.state_dict().items()),
                    "Checkpoint contains a different reference")
            model = ServingMixture(fit_model)
    if route == "reference":
        model.load_state_dict(ref_payload, strict=True)
    return model, info, route


@torch.inference_mode()
def measure(model, sample, device):
    gc.collect()
    torch.cuda.synchronize(device)
    before_clear = torch.cuda.memory_allocated(device)
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if clear is not None:
        clear()
    workspace_released = before_clear - torch.cuda.memory_allocated(device)
    torch.cuda.empty_cache()
    require(torch.cuda.memory_allocated(device) == 0, "GPU contains allocations from outside the serving path")
    model.to(device).eval()
    x = sample.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(2):
        model(x)
    torch.cuda.synchronize(device)
    cold = torch.cuda.max_memory_allocated(device)
    resident = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    elapsed = []
    for _ in range(10):
        start = perf_counter()
        model(x)
        torch.cuda.synchronize(device)
        elapsed.append((perf_counter()-start)*1000)
    peak = torch.cuda.max_memory_allocated(device)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as prof:
        model(x)
        torch.cuda.synchronize(device)
    flops = sum(x.flops for x in prof.key_averages())
    model.cpu()
    return dict(latency_ms=mean(elapsed), flops=flops, gflops=flops/1e9, peak_mib=peak/2**20,
                warmup_peak_mib=cold/2**20, resident_mib=resident/2**20,
                prior_workspace_released_mib=workspace_released/2**20,
                total_parameters=sum(p.numel() for p in model.parameters()))


def profile_case(args, case, device, task, identity):
    folder = case.location(args.results)
    ref = read(folder/"Reference.json")
    identity = json.loads(json.dumps(identity))
    # Fit and replay must use the same code/data/precision and a GH200. A patch
    # release of PyTorch may differ; record both versions in the replay receipt.
    fitted = ref["identity"]
    require({k: v for k, v in fitted.items() if k != "torch"} ==
            {k: v for k, v in identity.items() if k != "torch"}, f"Replay identity differs: {folder}")
    require(run.already_done(folder, "Reference", fitted), f"Invalid reference: {folder}")
    ref_state = run.get_checkpoint(folder/"Reference.pt")["state"]
    start = int(task.test[0])
    sample = task.windows[start:start+LENGTH].unsqueeze(0)
    rows = {}
    for name in NAMES:
        model, info, route = replay_model(case, args.results, task, fitted, name, ref, ref_state)
        perf = measure(model, sample, device)
        old = info["paths"]["selected"]
        legacy = None
        path = args.results/"seed42_efficiency"/case.dataset/f"h{case.horizon}.json"
        if name == "LatentFlow" and path.exists():
            replay = read(path)
            require(replay["checkpoint_sha256"] == info["checkpoint_sha256"]
                    and replay["selected_route"] == route, f"Stale legacy profile: {path}")
            legacy = replay["peak_inference_gpu_mb"]
        rows[name] = dict(model=name, dataset=case.dataset, horizon=case.horizon, seed=case.seed,
                          serving_route=route, checkpoint_sha256=info["checkpoint_sha256"],
                          serving_checkpoint_sha256=ref["checkpoint_sha256"] if route == "reference"
                          else info["checkpoint_sha256"], archived_in_fit_peak_mib=old["profile"]["peak_mib"],
                          archived_replay_peak_mib=legacy, **perf, **old["score"])
        print(f"profile-replay {case.dataset} h={case.horizon} {name} route={route} "
              f"peak={perf['peak_mib']:.3f} warmup_peak={perf['warmup_peak_mib']:.3f}", flush=True)
        del model
    out = args.results/"final_checks"/"profile"/case.dataset
    out.mkdir(parents=True, exist_ok=True)
    run.output_json(out/f"h{case.horizon}.json", dict(protocol=PROFILE_PROTOCOL, identity=identity,
                    timing={"batch": 1, "warmup": 2, "repetitions": 10, "summary": "mean"},
                    fit_torch=fitted["torch"], runner_sha256=sha(__file__), rows=rows))


def report_profiles(args, cases):
    out = args.results/"final_checks"
    rows, conditions = [], set()
    for case in cases:
        record = read(out/"profile"/case.dataset/f"h{case.horizon}.json")
        identity = record["identity"]
        require(record["protocol"] == PROFILE_PROTOCOL and identity["case"] == asdict(case)
                and record["timing"] == {"batch": 1, "warmup": 2, "repetitions": 10, "summary": "mean"}
                and record["runner_sha256"] == sha(__file__) and set(record["rows"]) == set(NAMES)
                and identity["precision"] == "float32 TF32 off" and "GH200" in identity["device"],
                "Incompatible inference profile")
        conditions.add((identity["device"], identity["torch"]))
        for name in NAMES:
            row = record["rows"][name]
            require((row["model"], row["dataset"], row["horizon"], row["seed"]) ==
                    (name, case.dataset, case.horizon, case.seed)
                    and all(math.isfinite(row[k]) and row[k] > 0 for k in METRICS), "Invalid profile row")
            rows.append(row)
    require(len(conditions) == 1, "Mixed profiling environments")
    frame = pd.DataFrame(rows)
    frame["archived_replay_peak_mib"] = pd.to_numeric(frame["archived_replay_peak_mib"])
    frame.to_csv(out/"profile_tasks.csv", index=False)
    group = frame.groupby("model")
    columns = [*METRICS, "warmup_peak_mib", "resident_mib", "archived_in_fit_peak_mib", "archived_replay_peak_mib"]
    summary = group[columns].mean().join(group.size().rename("tasks"))
    summary = summary.join(group["archived_replay_peak_mib"].count().rename("archived_replay_tasks"))
    summary.to_csv(out/"profile_summary.csv")
    print(summary.to_string(), flush=True)


def report_budget(args, cases):
    out = args.results/"final_checks"
    rows = []
    for case in cases:
        folder = out/"budget"/case.dataset/f"h{case.horizon}"/f"seed{case.seed}"
        record = read(folder/"LatentFlow10.json")
        identity = record["identity"]
        require(run.already_done(folder, "LatentFlow10", identity)
                and identity["case"] == asdict(case) and identity["protocol"] == PROTOCOL
                and "GH200" in identity["device"] and identity["precision"] == "float32 TF32 off"
                and identity["schedule"] == SCHEDULE and identity["lr"] == RATE
                and identity["runner_sha256"] == sha(__file__), f"Invalid budget fit: {folder}")
        training, data = record["training"], identity["data"]
        for stage, cap in SCHEDULE.items():
            trial = training[stage]
            hist = trial
            if stage != "density":
                require(len(trial["trials"]) == 1 and trial["trials"][0] == trial["selected"],
                        f"Extra LR trial: {folder}")
                hist = trial["selected"]
            require(len(hist["epochs"]) == cap and all(e["lr"] == RATE for e in hist["epochs"]),
                    f"Budget differs: {folder}")
        expected = ("raw" if training["extension"]["selected"]["validation"] <
                    training["reference"]["selected"]["validation"] else "reference")
        require(record["selected"] == expected, "Selection used the wrong criterion")
        raw, ref, selected = (record["scores"][k] for k in ("raw", "reference", expected))
        require(all(r["windows"] == data["row_counts"][2] and all(math.isfinite(r[k]) and r[k] >= 0
                    for k in ("mse", "mae")) for r in (raw, ref)), "Invalid test scores")
        rows.append(dict(dataset=case.dataset,horizon=case.horizon,seed=case.seed,route=expected,
                         checkpoint_sha256=record["checkpoint_sha256"], mse=selected["mse"], mae=selected["mae"],
                         raw_mse=raw["mse"], raw_mae=raw["mae"], reference_mse=ref["mse"], reference_mae=ref["mae"],
                         optimizer_steps=sum((p if k == "density" else p["selected"])["optimizer_steps"]
                                             for k,p in training.items()),
                         **{k: data[k] for k in ("dataset_sha256", "window_sha256", "row_counts")}))
    current = pd.DataFrame(rows)
    archive = pd.DataFrame(read(args.archive)["scores"])
    timepro = archive[archive.model.eq("TimePro") & archive.seed.isin(args.seeds)]
    paired = checked_match(current, timepro)
    label = "_".join(map(str, sorted(args.seeds)))
    paired.to_csv(out/f"budget_pairs_{label}.csv", index=False)
    summary = pd.DataFrame([dict(scope=scope, group=group, model_mean=frame[metric].mean(),
                                 timepro_mean=frame[metric+"_anchor"].mean(),
                                 **contrast(frame, metric))
                            for scope, groups in (("overall", [("all", paired)]),
                                                  ("dataset", paired.groupby("dataset")),
                                                  ("seed", paired.groupby("seed")))
                            for group, frame in groups for metric in ("mse", "mae")])
    summary.to_csv(out/f"budget_summary_{label}.csv", index=False)
    print(summary[summary.scope.eq("overall")].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("budget", "profile", "budget_report", "profile_report"))
    parser.add_argument("--data", type=Path, default=run.ROOT/"data")
    parser.add_argument("--results", type=Path, default=run.ROOT/"results")
    parser.add_argument("--archive", type=Path, default=run.ROOT/"archive/baselines.json")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=[42])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    args = parser.parse_args()
    require(0 <= args.shard < args.shards and len(set(args.seeds)) == len(args.seeds), "Invalid shard or seeds")
    require(not args.mode.startswith("profile") or (args.seeds == [42] and not args.pilot), "Replay uses seed 42")
    require(not args.pilot or (args.mode == "budget" and args.seeds == [42]), "Invalid pilot mode")
    cases = [c for c in run.cases("headline") if c.seed in args.seeds]
    if args.pilot:
        cases = [c for c in cases if (c.dataset, c.horizon, c.seed) in run.PILOT_TASKS]
        if args.device == "cpu":
            cases = [c for c in cases if c.dataset == "ETTh1"]
    if args.mode.endswith("report"):
        (report_profiles if args.mode == "profile_report" else report_budget)(args, cases)
        return
    if not args.pilot:
        cases = [c for c in run.shard_cases("headline", args.shard, args.shards,
                                            latentflow_seed42=args.seeds == [42]) if c.seed in args.seeds]
    if args.plan:
        print(json.dumps([asdict(c) for c in cases]))
        return
    device = torch.device(args.device)
    require((device.type == "cpu" and args.pilot) or
            (torch.cuda.is_available() and "GH200" in torch.cuda.get_device_name(device)), "Use GH200 for final runs")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for case in cases:
        task, receipt = task_and_identity(case, args.data, device, args.pilot)
        (budget_fit if args.mode == "budget" else profile_case)(args, case, device, task, receipt)


if __name__ == "__main__":
    main()
