"""Audit and report the seed-42 headline and separate five-seed comparison."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import pandas as pd

from protocol import PROTOCOL, SEEDS, sha, source_receipt
from report import KEY, contrast, latex, match
from run import HEADLINE, ROOT, Case, cases


def read(root, plan, model, source):
    data = []
    for case in plan:
        folder = case.location(root)
        r = json.loads((folder/f"{model}.json").read_text(encoding="utf-8"))
        i = r["identity"]
        if (i["case"] != asdict(case) or i["protocol"] != PROTOCOL or i["source"] != source or
                i["precision"] != "float32 TF32 off" or "GH200" not in i["device"] or
                r["model"] != model or sha(folder/f"{model}.pt") != r["checkpoint_sha256"]):
            raise ValueError(f"Invalid clean run receipt: {folder}/{model}")
        if model == "LatentFlow":
            anchor = (Case("headline",case.dataset,case.horizon,case.seed).location(root)
                      if case.phase == "ablations" else folder)
            ref = json.loads((anchor/"Reference.json").read_text(encoding="utf-8"))
            validation = ref["training"]["selected"]["validation"]
            raw = r["training"]["selected"]["validation"]
            route = "raw" if raw < validation else "reference"
            if (r["reference_sha256"] != ref["checkpoint_sha256"] or
                    r["reference_sha256"] != sha(anchor/"Reference.pt") or
                    r["reference_validation_mse"] != validation or r["selected"] != route or
                    r["paths"][route] != r["paths"]["selected"] or
                    r["paths"]["reference"] != ref["paths"]["selected"]):
                raise ValueError(f"Invalid validation route: {folder}")
        receipt = i["data"]
        score = r["paths"]["selected"]["score"]
        if score["windows"] != receipt["row_counts"][2] or any(
                not math.isfinite(score[k]) or score[k] < 0 for k in ("mse","mae")):
            raise ValueError(f"Invalid score receipt: {folder}")
        data.append(dict(dataset=case.dataset,horizon=case.horizon,seed=case.seed,model=model,
                         change=case.change,route=r.get("selected"),checkpoint_sha256=r["checkpoint_sha256"]) |
                    {k:receipt[k] for k in ("dataset_sha256","window_sha256","row_counts")} |
                    {k:score[k] for k in ("mse","mae")})
    return pd.DataFrame(data)


def checked_match(a,b):
    joined = match(a,b)
    if not joined.row_counts.eq(joined.row_counts_anchor).all():
        raise ValueError("Window counts differ")
    return joined


def pair_summary(lf, reuse):
    return pd.DataFrame([dict(baseline=name, **contrast(checked_match(lf,rows), m))
                         for name,rows in reuse.groupby("model") for m in ("mse","mae")])


def headline(out, lf, archive):
    reuse = archive[archive.seed.eq(42)]
    if set(reuse.model) != set(HEADLINE)-{"LatentFlow"}:
        raise ValueError("Archive contains the wrong set of methods")
    pair_summary(lf,reuse).to_csv(out/"headline_seed42_paired.csv",index=False)
    both = pd.concat([lf,reuse],ignore_index=True)
    both.to_csv(out/"headline_seed42.csv",index=False)
    for m in ("mse","mae"):
        wide = both.groupby(["dataset","model"])[m].mean().unstack().loc[:,list(HEADLINE)]
        wide.loc["Overall"] = both.groupby("model")[m].mean()
        latex(out/f"headline_seed42_{m}.tex",
              f"Seed-42 {m.upper()}: clean LatentFlow and archived baselines on the same evaluation windows.",
              wide.reset_index(),ranked=True)


def repeats(out, lf, archive):
    timepro = archive[archive.model.eq("TimePro")]
    joined = checked_match(lf,timepro)
    joined.to_csv(out/"latentflow_timepro_pairs.csv",index=False)
    pair_summary(lf,timepro).to_csv(out/"latentflow_timepro_paired_effects.csv",index=False)
    both = pd.concat([lf,timepro],ignore_index=True)
    seed = both.groupby(["model","dataset","seed"])[["mse","mae"]].mean().reset_index()
    seed.groupby(["model","dataset"])[["mse","mae"]].agg(["mean","std"]).to_csv(
        out/"latentflow_timepro_five_seed_by_dataset.csv")
    pooled = both.groupby(["model","seed"])[["mse","mae"]].mean()
    pooled.to_csv(out/"latentflow_timepro_seed_means.csv")
    pooled.groupby("model").agg(["mean","std"]).to_csv(out/"latentflow_timepro_five_seed.csv")


def efficiency(out, root, lf, profiles):
    current = []
    for c in lf.itertuples():
        r = json.loads((root/"seed42_efficiency"/c.dataset/f"h{c.horizon}.json").read_text(encoding="utf-8"))
        if (r["checkpoint_sha256"] != c.checkpoint_sha256 or r["selected_route"] != c.route
                or (r["dataset"],r["horizon"],r["seed"],r["model"]) != (c.dataset,c.horizon,42,"LatentFlow")
                or (r["profile_batch_size"],r["warmups"],r["repeats"]) != (1,2,10)
                or "GH200" not in r["gpu"]):
            raise ValueError(f"Invalid matched profile: {c.dataset} H={c.horizon}")
        current.append(r | {"measurement":"clean_replay"})
    if (set(profiles.model)!=set(HEADLINE)-{"LatentFlow"} or len(profiles)!=168
            or profiles.duplicated(KEY+["model"]).any() or not profiles.seed.eq(42).all()
            or not profiles.profile_batch_size.eq(1).all() or not profiles.gpu.str.contains("GH200").all()):
        raise ValueError("Invalid archived profiles")
    both = pd.concat([pd.DataFrame(current),profiles.assign(measurement="archived")],ignore_index=True)
    both.to_csv(out/"efficiency_seed42.csv",index=False)
    table = both.groupby("model")[["inference_ms_batch","gflops_per_sample","parameters_total",
                                   "peak_inference_gpu_mb"]].mean().reset_index()
    latex(out/"efficiency_seed42.tex","Batch-one GH200 profiles. LatentFlow was replayed; competitor measurements are archived.",table)


def ablations(out, root, lf, source):
    avp = read(root,[c for c in cases("headline")
                    if c.seed==42 and c.dataset in ("ETTh2","Weather","Electricity","Traffic")
                    and c.horizon in (96,720)],"Reference",source)
    for block, model, anchor in (("ablations","LatentFlow",lf),("controls","Reference",avp)):
        data = read(root,cases(block),model,source)
        data.to_csv(out/f"{block}_seed42.csv",index=False)
        summary = [dict(variant=name, **contrast(checked_match(group,anchor),metric))
                   for name,group in data.groupby("change") for metric in ("mse","mae")]
        pd.DataFrame(summary).to_csv(out/f"{block}_seed42_paired.csv",index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block",choices=("headline","repeats","efficiency","ablations"))
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--archive",type=Path,default=ROOT/"archive/baselines.json")
    args = parser.parse_args()
    source = source_receipt()
    plan = [c for c in cases("headline") if c.seed in (SEEDS if args.block=="repeats" else (42,))]
    lf = read(args.results,plan,"LatentFlow",source)
    out = args.results/"reuse_report"
    out.mkdir(parents=True,exist_ok=True)
    if args.block == "ablations":
        ablations(out,args.results,lf,source)
    else:
        archived = json.loads(args.archive.read_text(encoding="utf-8"))
        if args.block == "headline":
            headline(out,lf,pd.DataFrame(archived["scores"]))
        elif args.block == "repeats":
            repeats(out,lf,pd.DataFrame(archived["scores"]))
        else:
            efficiency(out,args.results,lf,pd.DataFrame(archived["profiles"]))
    print(f"Verified {args.block}: {out}")


if __name__ == "__main__":
    main()
