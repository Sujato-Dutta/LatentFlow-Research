"""Run fresh, portable experiments without Vista, archives, or Slurm."""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch

import run
from protocol import DATA, HORIZONS, SEEDS, source_receipt
from reuse_run import no_new_profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot","headline","controls","ablations","full","permutations"))
    parser.add_argument("--data", type=Path, default=run.ROOT/"data")
    parser.add_argument("--output", type=Path, default=run.ROOT/"results/reproduction")
    parser.add_argument("--dataset", choices=DATA, required=True)
    parser.add_argument("--horizon", choices=HORIZONS, type=int, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--model", choices=run.INTERNAL + run.NAMES)
    parser.add_argument("--device", type=torch.device,
                        default=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    args = parser.parse_args()
    args.latentflow_seed42 = False
    torch.set_num_threads(min(4, torch.get_num_threads()))

    class SelectedCase(run.Case):
        @property
        def models(self):
            eligible = super().models
            if args.model is None:
                return eligible
            if args.model not in eligible:
                raise ValueError(f"{args.model} is not part of {args.phase}")
            return (args.model,)

    planned = [SelectedCase(**asdict(c)) for c in run.cases(args.phase)
               if (c.dataset,c.horizon,c.seed)==(args.dataset,args.horizon,args.seed)
               and (args.phase!="pilot" or c.change=="none")]
    if not planned:
        raise ValueError("The requested dataset, horizon and seed are not in this phase")
    if args.device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    source = source_receipt()
    with no_new_profiles():
        for case in planned:
            run.run_case(case,args,source)


if __name__ == "__main__":
    main()
