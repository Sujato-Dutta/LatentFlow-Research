"""Fail-closed paper artifacts from complete, clean GH200 run receipts."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from protocol import ABLATION_SEED, DIAGNOSTIC, PROTOCOL, SEEDS, sha, source_receipt
from run import ABLATIONS, CONTROLS, HEADLINE, INTERNAL, NAMES, ROOT, Case, cases, output_json


MODES = ("headline", "full", "controls", "ablations", "permutations")
KEY = ["dataset","horizon","seed"]
ERRORS = ("mse","mae")
FAMILY = {"ETTh1":"ETT station 1", "ETTm1":"ETT station 1", "ETTh2":"ETT station 2", "ETTm2":"ETT station 2"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_grid(root, phases=MODES):
    missing = []
    source = source_receipt()
    rows, paths = [], []
    for phase in phases:
        for case in cases(phase):
            folder = case.location(root)
            for name in case.models:
                record = folder/f"{name}.json"
                if not record.exists():
                    missing.append(str(record.relative_to(root)))
                    continue
                row = json.loads(record.read_text(encoding="utf-8"))
                r, data = row["identity"], row["identity"]["data"]
                require(r["protocol"] == PROTOCOL and r["source"] == source and r["case"] == asdict(case)
                        and row["model"] == name, f"Mixed protocol or model identity: {record}")
                require(r["precision"] == "float32 TF32 off" and "GH200" in r["device"],
                        f"Invalid profile device/precision: {record}")
                require(sha(folder/f"{name}.pt") == row["checkpoint_sha256"], f"Checkpoint digest drift: {record}")
                require(len(row["training"]["trials"]) == 2, f"Missing preregistered LR trial: {record}")
                winner = min(row["training"]["trials"], key=lambda x: x["validation"])
                require(row["training"]["selected"] == winner, f"LR selected outside validation: {record}")
                if name in ("Direct","LatentFlow"):
                    require({"raw","selected","reference"} == row["paths"].keys(), f"Missing raw path: {record}")
                    anchor = (Case("headline",case.dataset,case.horizon,case.seed).location(root)
                              if phase == "ablations" else folder)
                    density_sha = None if case.change == "no_density" else sha(anchor/"reference_density.pt")
                    require(row["reference_sha256"] == sha(anchor/"Reference.pt")
                            and row["density_sha256"] == density_sha, f"Wrong anchor: {record}")
                    expected = "raw" if winner["validation"] < row["reference_validation_mse"] else "reference"
                    require(row["selected"] == expected and row["paths"][expected] == row["paths"]["selected"],
                            f"Selector state mismatch: {record}")
                else:
                    require(row["paths"].keys() == {"selected"}, f"Unexpected paths: {record}")
                meta = asdict(case) | {"model": name, "dataset_sha256": data["dataset_sha256"],
                                      "window_sha256": data["window_sha256"], "torch":r["torch"],
                                      "train_windows": data["row_counts"][0], "val_windows": data["row_counts"][1],
                                      "selected_route": row.get("selected","forecaster"),
                                      "stored_parameters": row.get("trained_parameters",
                                                             row["paths"]["selected"]["profile"]["total_parameters"]),
                                      "stage_c_trainable_parameters": row.get("stage_c_trainable_parameters"),
                                      "checkpoint_sha256": row["checkpoint_sha256"],
                                      "checkpoint_mib":(folder/f"{name}.pt").stat().st_size/2**20,
                                      "reference_sha256": row.get("reference_sha256"),
                                      "fit_seconds_all_trials":sum(t["fit_seconds"] for t in row["training"]["trials"]),
                                      "optimizer_steps_all_trials":sum(t["optimizer_steps"] for t in row["training"]["trials"])}
                for label, entry in row["paths"].items():
                    prof = entry["profile"]
                    require(prof["device"] == r["device"] and prof["batch"] == 1 and prof["warmup"] == 5
                            and prof["repetitions"] == 30 and entry["score"]["windows"] == data["row_counts"][2],
                            f"Unmatched scoring/profiling protocol: {record}")
                    for v in (entry["score"]["mse"], entry["score"]["mae"], prof["latency_ms"], prof["gflops"],
                              prof["flops"], prof["peak_mib"], prof["incremental_mib"],prof["model_state_mib"]):
                        require(np.isfinite(v) and v >= 0, f"Invalid metric: {record}")
                    require(np.isclose(prof["flops"]/1e9,prof["gflops"]), f"FLOP units differ: {record}")
                    line = meta | {"path":label} | entry["score"] | prof
                    paths.append(line)
                    if label == "selected":
                        rows.append(line)
    if missing:
        raise RuntimeError(f"{len(missing)} clean fits missing. First paths: " + ", ".join(missing[:12]))
    f, p = pd.DataFrame(rows), pd.DataFrame(paths)
    require(f.groupby("dataset").dataset_sha256.nunique().eq(1).all(), "Dataset hash differs across runs")
    require(f.torch.nunique()==1 and f.device.nunique()==1, "Mixed runtime or hardware")
    f["regime"] = np.where(f.phase.eq("full"), "full", "limited")
    require(f.groupby(["regime","dataset","horizon"]).window_sha256.nunique().eq(1).all(), "Window plan differs")
    for phase in (p for p in ("headline","full") if p in phases):
        a = f[f.phase.eq(phase)]
        require(a.groupby(KEY).model.nunique().eq(len(INTERNAL)+len(NAMES)).all(),
                f"{phase}: incomplete matched block")
    return f, p


def match(method, comparator):
    joined = method.merge(comparator, on=KEY, suffixes=("", "_anchor"), validate="one_to_one")
    require(len(joined)==len(method)==len(comparator), "Pairing dropped data")
    require(joined.dataset_sha256.eq(joined.dataset_sha256_anchor).all()
            and joined.window_sha256.eq(joined.window_sha256_anchor).all(), "Unmatched data in pair")
    return joined


def relative(pairs, metric):
    d = pairs[metric+"_anchor"] - pairs[metric]
    if not (pairs[metric+"_anchor"] > 0).all():
        raise ValueError("Cannot form relative changes with zero error")
    return d, 100*d/pairs[metric+"_anchor"]


def contrast(pairs, metric):
    absolute, gain = relative(pairs, metric)
    family = pairs.dataset.map(lambda d: FAMILY.get(d, d))
    _, labels = np.unique(family, return_inverse=True)
    counts = np.bincount(labels)
    sums = np.bincount(labels, weights=gain)
    lo, hi = np.nan, np.nan
    if len(counts) > 1:
        draws = np.random.default_rng(42042).integers(len(counts), size=(20000, len(counts)))
        lo, hi = np.quantile(sums[draws].sum(1)/counts[draws].sum(1), [.025, .975])
    return dict(metric=metric, pairs=len(gain), mean_relative_pct=gain.mean(),
                median_relative_pct=gain.median(), ci_low=lo, ci_high=hi,
                wins=absolute.gt(1e-8).sum(), ties=absolute.abs().le(1e-8).sum(),
                losses=absolute.lt(-1e-8).sum(), mean_absolute=absolute.mean())


def effects(f, path_rows):
    result = []

    def add(label, method, comparator):
        if method.empty:
            return
        p = match(method, comparator)
        for scope, subsets in [("all", [("all",p)]), ("dataset",p.groupby("dataset")),
                               ("horizon",p.groupby("horizon")), ("seed",p.groupby("seed"))]:
            for group, g in subsets:
                for m in ERRORS:
                    result.append(dict(comparison=label, scope=scope, group=group, **contrast(g,m)))

    for phase in ("headline","full"):
        b = f[f.phase.eq(phase)]
        for model in INTERNAL+NAMES:
            if model != "LatentFlow":
                add(f"{phase}: LatentFlow vs {model}", b[b.model.eq("LatentFlow")], b[b.model.eq(model)])
        if phase == "headline":
            add("headline: Direct vs LatentFlow", b[b.model.eq("Direct")], b[b.model.eq("LatentFlow")])
    diag = f[f.phase.eq("headline") & f.dataset.isin(DIAGNOSTIC) & f.horizon.isin((96,720))]
    seed42 = f[f.phase.eq("headline") & f.seed.eq(ABLATION_SEED)]
    for control in CONTROLS:
        add(f"control: {control} vs adaptive", f[f.phase.eq("controls") & f.change.eq(control)],
            diag[diag.model.eq("Reference") & diag.seed.eq(ABLATION_SEED)])
    for control in ABLATIONS:
        add(f"LatentFlow ablation: {control} vs full", f[f.phase.eq("ablations") & f.change.eq(control)],
            seed42[seed42.model.eq("LatentFlow")])
    for d in ("Electricity","Traffic"):
        for m in ("Reference","LatentFlow"):
            for p in (1729, 3253):
                add(f"trained permutation: {d} {m} {p}",
                    f[f.phase.eq("permutations") & f.dataset.eq(d) & f.model.eq(m) & f.permutation.eq(p)],
                    f[f.phase.eq("headline") & f.dataset.eq(d) & f.model.eq(m)])
    for name in ("Direct","LatentFlow"):
        raw = path_rows[path_rows.phase.eq("headline") & path_rows.path.eq("raw") & path_rows.model.eq(name)]
        selected = f[f.phase.eq("headline") & f.model.eq(name)]
        add(f"selector: {name} selected vs raw", selected, raw)
    return pd.DataFrame(result)


def latex(path, caption, frame, *, ranked=False, rank_values=None):
    def esc(s):
        return str(s).replace("_",r"\_").replace("%",r"\%").replace("&",r"\&")
    cols = frame.columns
    data = [r"\begin{table}[tbp]",r"\centering",r"\small", r"\caption{"+esc(caption)+"}",
            r"\label{tab:clean-"+path.stem+"}",r"\begin{adjustbox}{max width=\linewidth}",
            r"\begin{tabular}{l"+"r"*(len(cols)-1)+"}",r"\toprule",
            " & ".join(map(esc, cols)) + r" \\",r"\midrule"]
    for j, row in enumerate(frame.itertuples(index=False, name=None)):
        values = [esc(x) if not isinstance(x,float) else f"{x:.5f}" for x in row]
        if ranked:
            numeric = row[1:] if rank_values is None else rank_values[j]
            order = sorted(set(numeric))
            for i, v in enumerate(numeric,1):
                if v - order[0] <= 1e-8:
                    values[i] = r"\textbf{"+values[i]+"}"
                elif len(order) > 1 and v == next((x for x in order if x-order[0] > 1e-8), None):
                    values[i] = r"{\color{blue!70!black}\underline{"+values[i]+"}}"
        data.append(" & ".join(values)+r" \\")
    data += [r"\bottomrule",r"\end{tabular}",r"\end{adjustbox}",r"\end{table}"]
    path.write_text("\n".join(data)+"\n",encoding="utf-8")


def publication(out, f, p, e):
    for phase in ("headline","full"):
        b = f[f.phase.eq(phase) & f.model.isin(HEADLINE)]
        if b.empty:
            continue
        seed_means = b.groupby(["dataset","model","seed"],as_index=False)[list(ERRORS)].mean()
        overall_means = b.groupby(["model","seed"],as_index=False)[list(ERRORS)].mean().assign(dataset="Overall")
        seeded = pd.concat([seed_means,overall_means]).groupby(["dataset","model"])[list(ERRORS)].agg(["mean","std"])
        seeded.to_csv(out/f"{phase}_mean_sd_by_dataset.csv")
        b.groupby(["dataset","horizon","model"])[list(ERRORS)].agg(["mean","std"]).to_csv(
            out/f"{phase}_mean_sd_by_horizon.csv")
        ranks = []
        for m in ERRORS:
            matrix = b.groupby(["dataset","model"])[m].mean().unstack().loc[:, list(HEADLINE)]
            matrix.loc["Overall"] = b.groupby("model")[m].mean()
            matrix.index.name = "Dataset"
            latex(out/f"{phase}_{m}.tex",f"{m.upper()} by dataset, means over five seeds and all four horizons ({phase}).",
                  matrix.reset_index(), ranked=True)
            sd = seeded[m]["std"].unstack().loc[matrix.index,matrix.columns]
            strings = matrix.copy().astype(str)
            for dataset in matrix.index:
                for model in matrix.columns:
                    strings.loc[dataset,model] = rf"{matrix.loc[dataset,model]:.5f} $\pm$ {sd.loc[dataset,model]:.5f}"
            latex(out/f"{phase}_{m}_mean_sd.tex",
                  f"{m.upper()}: five-seed mean and sample standard deviation across seed-wise horizon means ({phase}).",
                  strings.reset_index(),ranked=True,rank_values=matrix.to_numpy())
            tasks = b.groupby(["dataset","horizon","model"])[m].mean().unstack().loc[:,list(HEADLINE)]
            placed = tasks.sub(tasks.min(axis=1),axis=0).le(1e-8)
            for model in HEADLINE:
                rank = ((tasks.lt(tasks[model]-1e-8,axis=0)).sum(axis=1)
                        + (tasks.sub(tasks[model],axis=0).abs().le(1e-8).sum(axis=1)+1)/2)
                ranks.append(dict(method=model,metric=m,mean=tasks[model].mean(),mean_rank=rank.mean(),
                                  best_or_tied=placed[model].sum(),
                                  sole_best=(placed[model] & placed.sum(axis=1).eq(1)).sum()))
        ranking = pd.DataFrame(ranks).sort_values(["metric","mean"])
        ranking.to_csv(out/f"{phase}_ranks.csv",index=False)
        latex(out/f"{phase}_ranks.tex","Horizon-task ranks and wins after averaging each task over five seeds.",ranking)
    diag = p[p.phase.eq("headline") & p.dataset.isin(DIAGNOSTIC) & p.horizon.isin((96,720)) & p.model.isin(INTERNAL)]
    for name, subset, count in (("stage_c_all24",diag[diag.seed.isin(SEEDS[:3])],24),("stage_c_all40",diag,40)):
        a = subset.groupby(["model","path"], as_index=False).agg(cases=("mse","size"), mse=("mse","mean"),
                        mae=("mae","mean"), ms=("latency_ms","mean"), gflops=("gflops","mean"),
                        parameters=("total_parameters","mean"), peak_mib=("peak_mib","mean"))
        require(a.cases.eq(count).all(), f"Unconditional control coverage is not {count}/{count}")
        a.to_csv(out/f"{name}.csv",index=False)
        latex(out/f"{name}.tex",f"Matched control grid: all {count} cases available for each path.",a)
    base = f[f.phase.eq("headline") & f.model.eq("Reference") & f.dataset.isin(DIAGNOSTIC)
             & f.horizon.isin((96,720)) & f.seed.eq(ABLATION_SEED)]
    ctl = pd.concat([base.assign(change="adaptive"),f[f.phase.eq("controls")]])
    summary = ctl.groupby("change",as_index=False).agg(cases=("mse","size"),mse=("mse","mean"),mae=("mae","mean"),
                    ms=("latency_ms","mean"), parameters=("total_parameters","mean"))
    if f.phase.eq("controls").any():
        require(summary.cases.eq(len(DIAGNOSTIC)*2).all(), "Incomplete seed-42 AVP ablation grid")
        require(summary.set_index("change").loc["adaptive","parameters"] ==
                summary.set_index("change").loc["static","parameters"], "Static mixture is not parameter-matched")
        latex(out/"avp_controls.tex","Seed-42 AVP controls. Static matches adaptive trainable tensor count; fixed widths do not.",summary)
    ablations = f[f.phase.eq("ablations")].groupby("change",as_index=False).agg(
        cases=("mse","size"),mse=("mse","mean"),mae=("mae","mean"),ms=("latency_ms","mean"),
        parameters=("total_parameters","mean"))
    if not ablations.empty:
        require(ablations.cases.eq(28).all(), "Incomplete seed-42 LatentFlow component ablation grid")
        latex(out/"latentflow_ablations.tex","Seed-42 LatentFlow ablations: all 28 tasks, common frozen reference.",ablations)

    b = f[f.phase.eq("headline")]
    costs = b.groupby("model",as_index=False).agg(
        mse=("mse","mean"),mae=("mae","mean"),ms=("latency_ms","mean"),gflops=("gflops","mean"), flops=("flops","mean"),
        total_parameters=("total_parameters","mean"),stored_parameters=("stored_parameters","mean"),
        state_mib=("model_state_mib","mean"),checkpoint_mib=("checkpoint_mib","mean"),
        fit_seconds=("fit_seconds_all_trials","mean"),peak_mib=("peak_mib","mean"),
        max_peak_mib=("peak_mib","max"),incremental_mib=("incremental_mib","mean"))
    costs.to_csv(out/"cost.csv",index=False)
    latex(out/"cost.tex","Selected forecast path on Vista GH200, batch one, five-seed limited grid.",
          costs.drop(columns=["flops","incremental_mib","checkpoint_mib","fit_seconds"]))
    from matplotlib import rc_context
    with rc_context({"pdf.fonttype":42,"font.size":9,"axes.spines.top":False,"axes.spines.right":False}):
        fig, ax = plt.subplots(figsize=(6.6, 3.6),layout="constrained")
        marks = ["o","s","D","^","P","X","v","h","*"]
        for mark, row in zip(marks, costs.itertuples()):
            names = {"Reference":"Reference only", "Direct":"Direct adaptation (selected)",
                     "LatentFlow":"LatentFlow (selected)"}
            ax.scatter(row.ms,row.mse,label=names.get(row.model,row.model),marker=mark,s=43)
        top = costs.sort_values("ms")
        front = top[top.mse.lt(top.mse.cummin().shift(fill_value=np.inf))]
        ax.plot(front.ms,front.mse,":",color="black",lw=.8,zorder=0)
        ax.set(xlabel="Batch-one median latency per case (ms)", ylabel="Mean test MSE")
        ax.legend(frameon=False,ncol=2,fontsize=7)
        fig.savefig(out/"accuracy_latency.pdf")
        plt.close(fig)

    routes = p[p.phase.eq("headline") & p.model.isin(("Direct","LatentFlow"))]
    raw = routes[routes.path.eq("raw")]
    ref = routes[routes.path.eq("reference")]
    selected = routes[routes.path.eq("selected")]
    select_stats = selected.groupby(["model","dataset","selected_route"]).size().rename("cases").reset_index()
    select_stats.to_csv(out/"selector_counts.csv",index=False)
    regrets = []
    for name in ("Direct","LatentFlow"):
        pair = match(selected[selected.model.eq(name)], raw[raw.model.eq(name)])
        anchor = ref[ref.model.eq(name)].set_index(KEY)
        pair = pair.join(anchor[list(ERRORS)].add_suffix("_ref"),on=KEY,validate="one_to_one")
        for metric in ERRORS:
            best = pair[[metric+"_anchor",metric+"_ref"]].min(axis=1)
            pair[f"{metric}_regret_pct"] = 100*(pair[metric]-best).clip(lower=0)/best
        regrets.append(pair)
    pd.concat(regrets).to_csv(out/"selector_regret.csv",index=False)

    plt.rcParams.update({"pdf.fonttype":42,"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    fig, axes = plt.subplots(1,2,figsize=(7.1,3.3),layout="constrained")
    for ax, model, label in zip(axes,("Direct","LatentFlow"),("Direct adaptation","LatentFlow")):
        means = diag[diag.model.eq(model)].groupby(["dataset","path"]).mse.mean().unstack().loc[list(DIAGNOSTIC)]
        x = np.arange(len(means))
        ax.bar(x-.24,means.reference,.24,label="Frozen reference",color="#8e9dad")
        ax.bar(x,means.raw,.24,label="Unconditional mixture",color="#cb7d4c")
        ax.bar(x+.24,means.selected,.24,label="Validation-selected",color="#438b82")
        ax.set_xticks(x, means.index,rotation=20,ha="right")
        ax.set(title=label,ylabel="Mean test MSE")
        ax.legend(frameon=False,fontsize=7)
    fig.savefig(out/"selector_paths.pdf")
    plt.close(fig)

    impact = e[e.comparison.str.startswith("control:") & e.scope.eq("all") & e.metric.eq("mse")]
    if not impact.empty:
        labels = ["Fixed width 1","Fixed width 3","Fixed width 7","Fixed width 17","Learned static mixture",
                  "No linear bank","No direct projection","Single AVP scale"]
        fig, ax = plt.subplots(figsize=(6.5,3.5),layout="constrained")
        for i, r in enumerate(impact.itertuples()):
            ax.plot([r.ci_low,r.ci_high],[i,i],color="#458479",lw=2)
            ax.scatter(r.mean_relative_pct,i,color="#27655a",s=27,zorder=2)
        ax.set_yticks(range(len(labels)),labels)
        ax.invert_yaxis()
        ax.axvline(0,ls=":",color="black",lw=.8)
        ax.set(xlabel="Mean paired MSE gain over adaptive AVP (%)")
        fig.savefig(out/"avp_controls.pdf")
        plt.close(fig)

    d = e[e.comparison.eq("headline: Direct vs LatentFlow") & e.scope.eq("all")]
    latency = costs.set_index("model").ms
    saving = 100*(1-latency["Direct"]/latency["LatentFlow"])
    repeat = e[e.comparison.eq("headline: Direct vs LatentFlow") & e.scope.eq("seed") & e.metric.eq("mse")]
    minimum_seed_matches = len(SEEDS)//2+1
    recommend = (saving>=35 and len(d)==2 and d.ci_low.ge(-.5).all() and
                 repeat.mean_relative_pct.ge(-.5).sum()>=minimum_seed_matches)
    verdict = ("Prefer Direct adaptation under the prespecified rule." if recommend else
               "The prespecified Direct-adaptation recommendation rule did not pass; report the observed trade-off.")
    (out/"recommendation.md").write_text(
        f"# Deployment recommendation\n\n{verdict}\n\n"
        f"Selected Direct latency reduction: {saving:.2f}%. The rule requires at least 35%, "
        f"both lower clustered bounds no worse than -0.5% relative error, and at least {minimum_seed_matches} of {len(SEEDS)} "
        "seed-wise mean MSE contrasts no worse than -0.5%. This is a declared practical margin, not "
        "an equivalence conclusion from a nonsignificant test. Read full-split results separately.\n",
        encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--status",action="store_true")
    parser.add_argument("--headline-only", action="store_true")
    args = parser.parse_args()
    for phase in MODES:
        entries = [(c.location(args.results)/f"{m}.json") for c in cases(phase) for m in c.models]
        print(f"{phase}: {sum(p.is_file() for p in entries)}/{len(entries)} result files",flush=True)
    if args.status:
        return
    phases = ("headline",) if args.headline_only else MODES
    f, paths = read_grid(args.results, phases)
    out = args.output or args.results/("headline_assets" if args.headline_only else "paper_assets")
    out.mkdir(parents=True,exist_ok=True)
    comparisons = effects(f,paths)
    f.to_csv(out/"matched_seed_runs.csv",index=False)
    paths.to_csv(out/"all_forecast_paths.csv",index=False)
    comparisons.to_csv(out/"paired_effects.csv",index=False)
    publication(out,f,paths,comparisons)
    output_json(out/"verified.json",dict(protocol=PROTOCOL, seeds=list(SEEDS), ablation_seed=ABLATION_SEED,
                phases=list(phases), checkpoint_rows=len(f),
                source=source_receipt(), path_rows=len(paths), checkpoint_digests_verified=True))


if __name__ == "__main__":
    main()
