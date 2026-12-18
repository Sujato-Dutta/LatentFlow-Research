"""Train and profile clean checkpoints. Final jobs never consume archive fits."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
import os

import torch

from baselines import NAMES, build as build_external
from model import AVP, Extension, PointMixture, SETTINGS, ServingMixture
from protocol import (ABLATION_SEED, DATA, DIAGNOSTIC, FULL_DATA, HORIZONS, LENGTH, PROTOCOL, SEEDS, clone, fit,
                      fit_reference_density, load_task, loader, profile, score, seed_all, sha, source_receipt)


ROOT = Path(__file__).resolve().parent
INTERNAL = ("Reference", "Direct", "LatentFlow")
HEADLINE = ("LatentFlow",) + NAMES
CONTROLS = ("fixed1", "fixed3", "fixed7", "fixed17", "static", "no_bank", "no_direct", "single")
ABLATIONS = ("raw_prefix", "one_coordinate", "early_fusion", "no_film", "uniform_router",
             "no_rep", "no_density", "drop_bank", "drop_direct", "single_scale", "frozen", "last_one")
PERMUTATIONS = (1729, 3253)
PILOT_TASKS = [("ETTh1", 96, 42), ("Traffic", 720, 42)]
REFERENCE_LR = (7e-4, 3.5e-4)


@dataclass(frozen=True)
class Case:
    phase: str
    dataset: str
    horizon: int
    seed: int
    change: str = "none"
    permutation: int | None = None

    @property
    def regime(self):
        return "full" if self.phase == "full" else "limited"

    @property
    def models(self):
        if self.phase == "pilot" and self.change != "none":
            return ("Reference",)
        if self.phase in ("headline", "full", "pilot"):
            return INTERNAL + NAMES
        if self.phase == "controls":
            return ("Reference",)
        if self.phase == "ablations":
            return ("LatentFlow",)
        return ("Reference", "LatentFlow")

    def location(self, root):
        key = f"perm{self.permutation}" if self.permutation is not None else self.change
        return root / self.phase / key / self.dataset / f"h{self.horizon}" / f"seed{self.seed}"


def cases(phase):
    if phase == "pilot":
        return [Case(phase, *t) for t in PILOT_TASKS] + [
            Case(phase, "ETTh1", 96, 42, change) for change in CONTROLS]
    if phase in ("headline", "full"):
        return [Case(phase, d, h, s) for d in (FULL_DATA if phase == "full" else DATA)
                for h in HORIZONS for s in SEEDS]
    if phase == "controls":
        return [Case(phase, d, h, ABLATION_SEED, change) for change in CONTROLS
                for d in DIAGNOSTIC for h in (96, 720)]
    if phase == "ablations":
        return [Case(phase, d, h, ABLATION_SEED, change) for change in ABLATIONS for d in DATA
                for h in HORIZONS]
    if phase == "permutations":
        return [Case(phase, d, h, s, permutation=p) for p in PERMUTATIONS
                for d in ("Electricity", "Traffic") for h in HORIZONS for s in SEEDS]
    raise ValueError(phase)


def shard_cases(phase, count, shards, *, latentflow_seed42=False):
    if not 0 <= count < shards:
        raise ValueError("Invalid Slurm shard")
    # Largest-first balancing keeps wide panels and long lead times apart.
    cost = {"Traffic": 13, "Electricity": 7, "Weather": 3,
            "ETTm1": 4 if phase == "full" else 1, "ETTm2": 4 if phase == "full" else 1,
            "ETTh1": 1, "ETTh2": 1}
    weight = lambda c: cost[c.dataset] * (1 + c.horizon/480) * len(c.models)
    queues = [[] for _ in range(shards)]
    loads = [0.] * shards
    grid = cases(phase)
    if latentflow_seed42:
        if phase not in ("pilot", "headline"):
            raise ValueError("The LatentFlow-only gate supports pilot and headline runs")
        grid = [c for c in grid if c.seed == ABLATION_SEED and c.change == "none"]
    for case in sorted(grid, key=weight, reverse=True):
        i = min(range(shards), key=loads.__getitem__)
        queues[i].append(case)
        loads[i] += weight(case)
    return queues[count]


def backbone(case):
    patches = SETTINGS[case.dataset][0]
    if case.change == "single":
        patches = (patches[len(patches)//2],)
    mode = case.change if case.change == "static" or case.change.startswith("fixed") else "adaptive"
    return AVP(LENGTH, case.horizon, patches, mode, bank=case.change != "no_bank",
               direct=case.change != "no_direct")


def output_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def get_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@contextmanager
def case_lock(out):
    filename = out / "running.lock"
    if os.name == "posix":
        import fcntl
        with filename.open("a", encoding="ascii") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
    else:
        with filename.open("x", encoding="ascii"):
            pass
        try:
            yield
        finally:
            filename.unlink()


def already_done(out, name, identity):
    result = out / f"{name}.json"
    if not result.exists():
        return False
    data = json.loads(result.read_text(encoding="utf-8"))
    if data["identity"] != identity or data["model"] != name:
        raise ValueError(f"Stale result; use a new result root: {result}")
    if sha(out / f"{name}.pt") != data["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint changed after scoring: {result}")
    return True


def train_best(make, rates, task, device, seed, epochs, mode, representation_weight=0., *,
               trial_dir, identity):
    best = None
    history = []
    trial_dir.mkdir(parents=True, exist_ok=True)
    for i, lr in enumerate(rates):
        path = trial_dir / f"trial{i}.pt"
        if path.exists():
            trial = get_checkpoint(path)
            if trial["identity"] != identity or trial["receipt"]["learning_rate"] != lr:
                raise ValueError(f"Stale tuning checkpoint: {path}")
            state, receipt = trial["state"], trial["receipt"]
        else:
            seed_all(seed)
            model = make()
            fitted = fit(model, task, device, epochs=epochs, lr=lr, seed=seed, mode=mode,
                         representation_weight=representation_weight)
            receipt = fitted | {"learning_rate": lr}
            state = clone(model)
            save(path, dict(state=state, receipt=receipt, identity=identity))
            model.cpu()
        history.append(receipt)
        if best is None or receipt["validation"] < best[1]["validation"]:
            best = (state, receipt)
    return best[0], dict(selected=best[1], trials=history)


def test_and_profile(model, task, device, pilot):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.to(device)
    result = score(model, task, task.test, device)
    sample = task.windows[task.test[0]:task.test[0]+LENGTH].unsqueeze(0)
    info = profile(model, sample, device, pilot=pilot)
    model.cpu()
    return dict(score=result, profile=info)


def run_case(case, args, source):
    pilot = case.phase == "pilot"
    task = load_task(args.data, case.dataset, case.horizon, case.regime, pilot=pilot)
    if case.permutation is not None:
        task = task.reordered(case.permutation)
    accepted = json.loads((ROOT/"data_manifest.json").read_text(encoding="utf-8"))
    if task.receipt["dataset_sha256"] != accepted[DATA[case.dataset][0]]:
        raise ValueError(f"{case.dataset}: CSV bytes differ from data_manifest.json")
    identity = dict(protocol=PROTOCOL, case=asdict(case), data=task.receipt, source=source,
                    torch=str(torch.__version__), device=torch.cuda.get_device_name(args.device)
                    if args.device.type == "cuda" else "cpu", precision="float32 TF32 off")
    # Round-trip here so tuple/list JSON encodings cannot cause a resume mismatch.
    identity = json.loads(json.dumps(identity))
    out = case.location(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with case_lock(out):
        anchor = (Case("headline",case.dataset,case.horizon,case.seed).location(args.output)
                  if case.phase == "ablations" else out)
        models = ("Reference", "LatentFlow") if args.latentflow_seed42 else case.models
        run_models(out, case, task, args.device, models, identity, anchor=anchor)


def run_models(out, case, task, device, models, identity, *, anchor=None):
    pilot = case.phase == "pilot"
    seeds, epochs = case.seed, (1 if pilot else 10)
    anchor = out if anchor is None else anchor
    reference_file = anchor / "Reference.pt"
    if anchor == out and not already_done(out, "Reference", identity):
        state, trace = train_best(lambda: backbone(case), REFERENCE_LR, task, device, seeds, epochs, "mean",
                                  trial_dir=out/"trials"/"Reference", identity=identity)
        save(reference_file, dict(state=state, training=trace, identity=identity))
        base = backbone(case)
        base.load_state_dict(get_checkpoint(reference_file)["state"], strict=True)
        output_json(out/"Reference.json", dict(identity=identity, model="Reference",
                    checkpoint_sha256=sha(reference_file), training=trace,
                    paths={"selected": test_and_profile(base, task, device, pilot)}))
    ref_payload = get_checkpoint(reference_file)
    reference = backbone(case)
    reference.load_state_dict(ref_payload["state"], strict=True)
    reference.eval()
    validation = ref_payload["training"]["selected"]["validation"]
    reference_sha = sha(reference_file)
    ref_report = json.loads((anchor/"Reference.json").read_text(encoding="utf-8"))
    if ref_report["checkpoint_sha256"] != reference_sha:
        raise ValueError("Anchor checksum differs from the clean reports")
    if case.phase == "ablations":
        base_identity = dict(identity, case=asdict(Case("headline",case.dataset,case.horizon,case.seed)))
        if ref_report["identity"] != base_identity:
            raise ValueError("Ablation reference does not match the headline task and software")
    density = None
    density_audit = None
    for name in (m for m in models if m != "Reference"):
        if already_done(out, name, identity):
            continue
        path = out / f"{name}.pt"
        if name in ("Direct", "LatentFlow"):
            ref_path = anchor / "reference_density.pt"
            if density is None and case.change != "no_density":
                if ref_path.exists():
                    data = get_checkpoint(ref_path)
                    if data["identity"] != ref_report["identity"] or data["reference_sha256"] != reference_sha:
                        raise ValueError("Stale reference density checkpoint")
                    density, density_audit = data["state"], data["training"]
                else:
                    if anchor != out:
                        raise FileNotFoundError(f"Missing headline density: {ref_path}")
                    reference.to(device)
                    head, density_audit = fit_reference_density(reference, task, device, seeds, 1 if pilot else 2)
                    density = clone(head)
                    reference.cpu()
                    head.cpu()
                    save(ref_path, dict(state=density, training=density_audit, identity=identity,
                                        reference_sha256=reference_sha))
            _, dimension, rep = SETTINGS[case.dataset]
            density_sha = sha(ref_path) if case.change != "no_density" else None
            def make():
                model = Extension(reference, task.channels, dimension=dimension if name=="LatentFlow" else None,
                                  coords=6 if case.dataset=="Weather" else 4, change=case.change)
                if density is not None:
                    head = PointMixture(task.horizon, task.channels, 1)
                    head.load_state_dict(density, strict=True)
                    model.head.initialize(head)
                return model
            state, trace = train_best(make, REFERENCE_LR, task, device, seeds, epochs, "mixture",
                                      representation_weight=rep if name == "LatentFlow" and case.change != "no_rep" else 0.,
                                      trial_dir=out/"trials"/name,
                                      identity=dict(case=identity, reference=reference_sha,
                                                    density=density_sha))
            selected = "raw" if trace["selected"]["validation"] < validation else "reference"
            save(path, dict(state=state, identity=identity, training=trace, selected=selected,
                            reference_sha256=reference_sha, density_sha256=density_sha))
            saved = get_checkpoint(path)
            extension = make()
            extension.load_state_dict(saved["state"], strict=True)
            for k, v in extension.reference.state_dict().items():
                if not torch.equal(v, ref_payload["state"][k]):
                    raise ValueError("Frozen reference differs from its checkpoint")
            serving = ServingMixture(extension)
            raw = test_and_profile(serving, task, device, pilot)
            # Deployment does not load the inactive path; the reference profile is reused verbatim.
            anchor_pred = ref_report["paths"]["selected"]
            paths = dict(raw=raw, reference=anchor_pred, selected=raw if selected=="raw" else anchor_pred)
            extra = dict(selected=selected, reference_sha256=reference_sha, reference_validation_mse=validation,
                         density_sha256=density_sha, density_training=density_audit,
                         trained_parameters=sum(p.numel() for p in extension.parameters()),
                         stage_c_trainable_parameters=sum(p.numel() for p in extension.parameters() if p.requires_grad))
            del extension, serving
        else:
            def make():
                return build_external(name, case.dataset, LENGTH, case.horizon, task.channels)[0]
            lr = build_external(name, case.dataset, LENGTH, case.horizon, task.channels)[1]
            budget = 1 if pilot else 2*epochs
            extra = {}
            if name == "xCPD-DLinear":
                def dlinear():
                    return build_external("DLinear",case.dataset,LENGTH,case.horizon,task.channels)[0]
                foundation, pre = train_best(dlinear,(1e-4,5e-5),task,device,seeds,epochs,"mean",
                                             trial_dir=out/"trials"/name/"foundation",identity=identity)
                seed_all(seeds)
                setup = make().to(device)
                setup.backbone.load_state_dict(foundation,strict=True)
                setup.freeze_backbone()
                count = 8 if task.channels > 500 else (16 if task.channels >= 321 else 64)
                with torch.no_grad():
                    forecasts = torch.cat([setup.backbone(x.to(device))
                                           for x, _ in loader(task,task.train[:count],device)])
                    setup.plugin.fit_shared_basis(forecasts)
                template = setup.cpu()
                del forecasts
                import copy
                make = lambda: copy.deepcopy(template)
                budget = epochs
                extra = dict(dlinear_foundation_training=pre, fit_graph_windows=min(count,len(task.train)))
            state, trace = train_best(make, (lr, lr/2), task, device, seeds, budget, "mean",
                                      trial_dir=out/"trials"/name, identity=identity)
            save(path, dict(state=state, training=trace, identity=identity))
            model = make()
            model.load_state_dict(get_checkpoint(path)["state"], strict=True)
            paths = {"selected": test_and_profile(model, task, device, pilot)}
        output_json(out/f"{name}.json", dict(identity=identity, model=name, paths=paths,
                    checkpoint_sha256=sha(path), training=trace, **extra))
        print(f"clean-result phase={case.phase} model={name} mse={paths['selected']['score']['mse']:.7f} "
              f"mae={paths['selected']['score']['mae']:.7f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot","headline","full","controls","ablations","permutations"))
    parser.add_argument("--data", type=Path, default=ROOT/"data")
    parser.add_argument("--output", type=Path, default=ROOT/"results")
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--latentflow-seed42", action="store_true",
                        help="Run only the seed-42 frozen reference and LatentFlow")
    args = parser.parse_args()
    tasks = shard_cases(args.phase, args.shard, args.shards, latentflow_seed42=args.latentflow_seed42)
    if args.plan:
        print(json.dumps([dict(asdict(c), models=("Reference", "LatentFlow") if args.latentflow_seed42
                               else c.models, regime=c.regime) for c in tasks], indent=2))
        return
    args.device = torch.device(args.device)
    if args.device.type == "cuda":
        if not torch.cuda.is_available() or "GH200" not in torch.cuda.get_device_name(args.device):
            raise RuntimeError("Vista GH200 is required")
    elif args.phase != "pilot":
        raise RuntimeError("CPU runs are restricted to pilot mode")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(min(8, int(os.environ.get("OMP_NUM_THREADS","4"))))
    source = source_receipt()
    for case in tasks:
        run_case(case, args, source)


if __name__ == "__main__":
    main()
