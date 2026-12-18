"""Run a checkpoint-matched Direct control without refitting the reference."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import mean

import pandas as pd
import torch

from model import Extension, SETTINGS
from protocol import ABLATION_SEED, PROTOCOL, load_task, score, sha, source_receipt
from report import contrast, latex
from reuse_report import checked_match
from reuse_run import no_new_profiles
import run


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def anchors(folder, case, source):
    ref = read(folder/"Reference.json")
    lf = read(folder/"LatentFlow.json")
    identity = ref["identity"]
    require(identity["case"] == asdict(case) and identity["protocol"] == PROTOCOL
            and identity["source"] == source and identity["precision"] == "float32 TF32 off"
            and "GH200" in identity["device"], f"Invalid reference identity: {folder}")
    for name in ("Reference", "LatentFlow"):
        require(run.already_done(folder, name, identity), f"Missing {name} checkpoint: {folder}")
    require(ref["checkpoint_sha256"] == lf["reference_sha256"]
            and sha(folder/"reference_density.pt") == lf["density_sha256"],
            f"Reference or density mismatch: {folder}")
    return ref, lf


def check_score(score_row, identity):
    require(score_row["windows"] == identity["data"]["row_counts"][2]
            and all(math.isfinite(score_row[k]) and score_row[k] >= 0 for k in ("mse", "mae")),
            f"Invalid score: {identity['case']}")


def fit_case(args, case, source):
    folder = case.location(args.results)
    ref, lf = anchors(folder, case, source)
    identity = ref["identity"]
    task = load_task(args.data, case.dataset, case.horizon, case.regime)
    receipt = json.loads(json.dumps(task.receipt))
    require(receipt == identity["data"] and str(torch.__version__) == identity["torch"]
            and torch.cuda.get_device_name() == identity["device"], f"Fit environment mismatch: {folder}")
    out = args.results/"direct_study"/case.dataset/f"h{case.horizon}"/f"seed{case.seed}"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    with run.case_lock(out):
        # A separate output directory makes reference and density fitting unreachable.
        profile = nullcontext() if case.seed == ABLATION_SEED else no_new_profiles()
        with profile:
            run.run_models(out, case, task, device, ("Direct",), identity, anchor=folder)
        direct = read(out/"Direct.json")
        for name, record, path in (("Direct", direct, out), ("LatentFlow", lf, folder)):
            standalone = out/f"{name}_standalone.json"
            if standalone.exists() and read(standalone)["checkpoint_sha256"] == record["checkpoint_sha256"]:
                continue
            model = Extension(run.backbone(case), task.channels,
                              dimension=SETTINGS[case.dataset][1] if name == "LatentFlow" else None,
                              coords=6 if case.dataset == "Weather" else 4)
            model.load_state_dict(run.get_checkpoint(path/f"{name}.pt")["state"], strict=True)
            model.adapted.to(device)
            metrics = score(model.adapted, task, task.test, device)
            run.output_json(standalone, dict(checkpoint_sha256=record["checkpoint_sha256"], score=metrics))
            del model
    print(f"direct-study-fit dataset={case.dataset} h={case.horizon} seed={case.seed} "
          f"route={direct['selected']} mse={direct['paths']['selected']['score']['mse']:.7f}", flush=True)


def audit(root, cases, source, tag):
    rows, profiles = [], []
    for case in cases:
        folder = case.location(root)
        ref, lf = anchors(folder, case, source)
        identity = ref["identity"]
        out = root/"direct_study"/case.dataset/f"h{case.horizon}"/f"seed{case.seed}"
        require(run.already_done(out, "Direct", identity), f"Missing Direct: {out}")
        direct = read(out/"Direct.json")
        for row in (direct, lf):
            name = row["model"]
            val_ref = ref["training"]["selected"]["validation"]
            route = "raw" if row["training"]["selected"]["validation"] < val_ref else "reference"
            require(row["reference_sha256"] == ref["checkpoint_sha256"]
                    and row["density_sha256"] == lf["density_sha256"]
                    and row["reference_validation_mse"] == val_ref and row["selected"] == route
                    and row["paths"]["selected"] == row["paths"][route]
                    and row["paths"]["reference"] == ref["paths"]["selected"],
                    f"Invalid {name} selection: {out}")
            stand = read(out/f"{name}_standalone.json")
            require(stand["checkpoint_sha256"] == row["checkpoint_sha256"], f"Stale standalone score: {out}")
            channels = ("dataset_sha256", "window_sha256", "row_counts")
            key = dict(dataset=case.dataset, horizon=case.horizon, seed=case.seed, model=name, route=route,
                       reference_sha256=ref["checkpoint_sha256"], checkpoint_sha256=row["checkpoint_sha256"],
                       **{k: identity["data"][k] for k in channels})
            for path, entry in (row["paths"] | {"standalone": stand}).items():
                check_score(entry["score"], identity)
                rows.append(key | dict(path=path) | entry["score"])
            if case.seed == ABLATION_SEED:
                p = row["paths"]["selected"]["profile"]
                require(p["batch"] == 1 and p["repetitions"] == 30 and p["warmup"] == 5,
                        "Seed-42 timing protocol differs")
                profiles.append(key | p)
    folder = root/"direct_study"/tag
    folder.mkdir(parents=True, exist_ok=True)
    data, perf = pd.DataFrame(rows), pd.DataFrame(profiles)
    data.to_csv(folder/"per_task.csv", index=False)
    perf.to_csv(folder/"profiles_seed42.csv", index=False)
    pcols = ["latency_ms", "gflops", "total_parameters", "peak_mib"]
    pmean = perf.groupby("model")[pcols].mean()
    latex(folder/"efficiency_seed42.tex", "Matched seed-42 batch-one GH200 profiles.", pmean.reset_index())
    comparisons = []
    for path, frame in data.groupby("path"):
        pairs = checked_match(frame[frame.model.eq("LatentFlow")], frame[frame.model.eq("Direct")])
        for scope, subsets in (("all", [("all", pairs)]), ("dataset", pairs.groupby("dataset")),
                               ("horizon", pairs.groupby("horizon")), ("seed", pairs.groupby("seed"))):
            for group, part in subsets:
                for metric in ("mse", "mae"):
                    comparisons.append(dict(path=path, scope=scope, group=group, **contrast(part, metric)))
    effects = pd.DataFrame(comparisons)
    effects.to_csv(folder/"paired.csv", index=False)
    data.groupby(["model", "path", "seed"])[["mse", "mae"]].mean().to_csv(folder/"seed_means.csv")
    summary = dict(cases=len(cases), paths={}, selected_mixture_counts={},
                   direct_latency_saving_percent=float(100*(1-pmean.loc["Direct", "latency_ms"] /
                                                            pmean.loc["LatentFlow", "latency_ms"])))
    for model, frame in data.groupby("model"):
        summary["paths"][model] = {k: {m:mean(x[m]) for m in ("mse", "mae")}
                                   for k, x in frame.groupby("path")}
        summary["selected_mixture_counts"][model] = int(frame[frame.path.eq("selected")].route.eq("raw").sum())
    run.output_json(folder/"summary.json", summary)
    print("direct-study-audit " + json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("direct42", "direct42_audit", "direct_repeats", "direct_report"))
    parser.add_argument("--data", type=Path, default=run.ROOT/"data")
    parser.add_argument("--results", type=Path, default=run.ROOT/"results")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    seed42 = args.phase in ("direct42", "direct42_audit")
    is_audit = args.phase.endswith("audit") or args.phase.endswith("report")
    if is_audit:
        cases = [c for c in run.cases("headline") if not seed42 or c.seed == ABLATION_SEED]
    else:
        cases = run.shard_cases("headline", args.shard, args.shards, latentflow_seed42=seed42)
        if not seed42:
            cases = [c for c in cases if c.seed != ABLATION_SEED]
    if args.plan:
        print(json.dumps([asdict(c) for c in cases]))
        return
    source = source_receipt()
    if is_audit:
        audit(args.results, cases, source, "seed42" if seed42 else "five_seed")
        return
    if not seed42:
        gate = read(args.results/"direct_study"/"seed42"/"summary.json")
        require(gate["cases"] == 28, "Seed-42 audit has not passed")
    require(torch.cuda.is_available() and "GH200" in torch.cuda.get_device_name(), "Vista GH200 is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(min(8, torch.get_num_threads()))
    for case in cases:
        fit_case(args, case, source)


if __name__ == "__main__":
    main()
