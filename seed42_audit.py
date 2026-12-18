"""Verify and summarize the clean seed-42 LatentFlow gate without external baselines."""
from dataclasses import asdict
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from protocol import ABLATION_SEED, PROTOCOL, sha, source_receipt
from run import ROOT, cases, output_json


def audit(root):
    rows = []
    source = source_receipt()
    for case in cases("headline"):
        if case.seed != ABLATION_SEED:
            continue
        folder = case.location(root)
        records = [json.loads((folder / f"{m}.json").read_text(encoding="utf-8"))
                   for m in ("Reference", "LatentFlow")]
        ref, lf = records
        for row, name in zip(records, ("Reference", "LatentFlow")):
            identity = row["identity"]
            if (identity["case"] != asdict(case) or identity["protocol"] != PROTOCOL
                    or identity["source"] != source or "GH200" not in identity["device"]
                    or row["model"] != name or sha(folder/f"{name}.pt") != row["checkpoint_sha256"]):
                raise ValueError(f"{folder}: {name} identity or checkpoint mismatch")
        if (lf["identity"] != ref["identity"] or lf["reference_sha256"] != ref["checkpoint_sha256"]
                or lf["density_sha256"] != sha(folder/"reference_density.pt")
                or lf["paths"]["reference"] != ref["paths"]["selected"]):
            raise ValueError(f"{folder}: mismatched reference")
        score_ref = ref["training"]["selected"]["validation"]
        score_raw = lf["training"]["selected"]["validation"]
        expected = "raw" if score_raw < score_ref else "reference"
        if lf["selected"] != expected or lf["paths"]["selected"] != lf["paths"][expected]:
            raise ValueError(f"{folder}: invalid validation route")
        result = dict(dataset=case.dataset, horizon=case.horizon, seed=case.seed, selected_route=expected,
                      ref_validation_mse=score_ref, raw_validation_mse=score_raw)
        for path in ("reference", "raw", "selected"):
            entry = lf["paths"][path]
            if (entry["score"]["windows"] != lf["identity"]["data"]["row_counts"][2]
                    or entry["profile"]["batch"] != 1 or entry["profile"]["repetitions"] != 30):
                raise ValueError(f"{folder}: invalid test or profiling scope")
            for metric, val in entry["score"].items():
                if not math.isfinite(val) or val < 0:
                    raise ValueError(f"{folder}: invalid {metric}")
                result[f"{path}_{metric}"] = val
            for metric in ("latency_ms", "gflops", "peak_mib", "total_parameters"):
                val = entry["profile"][metric]
                if not math.isfinite(val) or val <= 0:
                    raise ValueError(f"{folder}: invalid {metric}")
                result[f"{path}_{metric}"] = val
        rows.append(result)
    if len(rows) != 28:
        raise ValueError(f"Expected 28 headline tasks, got {len(rows)}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    args = parser.parse_args()
    rows = audit(args.results)
    out = args.results/"seed42_gate"
    out.mkdir(parents=True, exist_ok=True)
    with (out/"scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    means = {path:{m:mean(r[f"{path}_{m}"] for r in rows) for m in ("mse","mae","latency_ms","gflops","peak_mib")}
             for path in ("reference","raw","selected")}
    summary = dict(cases=len(rows), seed=ABLATION_SEED, validation_extension_count=sum(
        r["selected_route"]=="raw" for r in rows), means=means,
        note="Verified execution and reference comparison, not component attribution. Run matched seed-42 ablations next.")
    output_json(out/"summary.json",summary)
    print("seed42-latentflow-audit=" + json.dumps(summary))


if __name__ == "__main__":
    main()
