import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from baselines import NAMES, build
from model import AVP, Extension, FieldBlock, ServingMixture
from protocol import Task, load_task
from run import Case, already_done, cases, run_models, shard_cases


torch.set_num_threads(2)


def test_case_grids():
    assert [len(cases(p)) for p in ("headline", "full", "controls", "ablations", "permutations")] == [
        140, 120, 64, 336, 80]
    assert all({c.seed for c in cases(p)} == {42} for p in ("controls", "ablations"))
    assert {c.seed for c in cases("headline")} == set(range(42, 47))
    core = [c for i in range(8) for c in shard_cases("headline", i, 8, latentflow_seed42=True)]
    assert len(core) == len(set(core)) == 28 and {c.seed for c in core} == {42}
    assert len(shard_cases("pilot", 0, 1, latentflow_seed42=True)) == 2
    for phase in ("pilot", "headline", "full", "controls", "ablations", "permutations"):
        flattened = [c for i in range(16) for c in shard_cases(phase, i, 16)]
        assert len(flattened) == len(set(flattened)) == len(cases(phase))


def test_static_router_capacity_and_input_independence():
    torch.manual_seed(17)
    adaptive = FieldBlock(8, "adaptive").eval()
    static = FieldBlock(8, "static").eval()
    assert [tuple(p.shape) for p in adaptive.parameters()] == [tuple(p.shape) for p in static.parameters()]
    x = torch.randn(3, 8, 11, 5)
    torch.testing.assert_close(static.weights(x), static.weights(x+5))
    assert not torch.allclose(adaptive.weights(x), adaptive.weights(x*torch.arange(8)[None, :, None, None]))
    static(x).square().mean().backward()
    assert all(p.grad is not None for p in static.gate.parameters())
    assert all(p.grad.abs().sum() > 0 for p in static.gate.parameters())
    assert all(list(FieldBlock(8, f"fixed{k}").filters) == [str(k)] for k in (1, 3, 7, 17))


def clean_extension(structured):
    torch.manual_seed(42)
    base = AVP(96, 17, (8, 24), width=8)
    make = lambda: Extension(base, 2, dimension=4 if structured else None, coords=4)
    model = make()
    x, y = torch.randn(2, 96, 2), torch.randn(2, 17, 2)
    model.train()
    loss = model(x, targets=y, representation_weight=.01)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in model.reference.parameters())
    assert all(not any(s in key for s in ("separator", "variance", "inducing", "prototype"))
               for key in model.state_dict())
    restored = make().eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    serving = ServingMixture(restored).eval()
    torch.testing.assert_close(model.eval()(x), serving(x))
    assert not any("context_scale" in key for key in serving.state_dict())


def local_baseline(name):
    model, lr = build(name, "ETTh1", 96, 96, 7)
    x = torch.randn(2, 96, 7)
    y = model(x)
    assert y.shape == x.shape and lr > 0 and y.isfinite().all()
    y.square().mean().backward()


def test_ablations():
    from run import ABLATIONS
    x, y = torch.randn(2,96,3), torch.randn(2,17,3)
    base = AVP(96,17,(8,16,24),width=8)
    for change in ABLATIONS:
        m = Extension(base,3,dimension=4,coords=4,change=change)
        err = m.train()(x,targets=y,representation_weight=.01 if change!="no_rep" else 0.)
        err.backward()
        assert err.isfinite().item(), change
        assert all(p.grad is None for p in m.reference.parameters()), change
        torch.testing.assert_close(m.eval()(x),ServingMixture(m).eval()(x))


def test_splits_and_permutations(tmp_path):
    p = tmp_path / "weather"
    p.mkdir()
    raw = np.arange(16000, dtype=float)[:, None] + np.random.default_rng(0).normal(size=(16000, 21))
    pd.DataFrame(raw).to_csv(p/"weather.csv", index=False)
    limited = load_task(tmp_path, "Weather", 96, "limited")
    full = load_task(tmp_path, "Weather", 96, "full")
    assert len(limited.train) == 2048 and len(limited.val) == 1024
    assert len(full.train) == 11200-192+1 and len(full.val) == 1600-96+1
    np.testing.assert_array_equal(limited.test, full.test)
    assert full.train[-1]+192 == 11200 and full.test[0]+96 == 12800
    moved = full.reordered(1729)
    torch.testing.assert_close(moved.windows[:, np.argsort(moved.receipt["channel_order"])], full.windows)
    assert moved.receipt["window_sha256"] == full.receipt["window_sha256"]


def test_saved_paths_score_from_clean_states(tmp_path):
    task = Task("ETTh1", 12, torch.randn(220, 2), np.arange(4), np.arange(52,56), np.arange(101,105), {})
    identity = {"pilot": "unit-test"}
    case = Case("pilot","ETTh1",12,42)
    with patch("run.backbone", lambda c: AVP(96, 12, (16,), width=8)):
        run_models(tmp_path, case, task, torch.device("cpu"), ("Reference","Direct","LatentFlow"), identity)
    for method in ("Direct", "LatentFlow"):
        row = json.loads((tmp_path/f"{method}.json").read_text())
        assert row["paths"].keys() == {"reference","selected","raw"}
        assert row["paths"]["raw"]["score"]["windows"] == 4
        assert row["paths"]["selected"] == row["paths"][row["selected"]]
        assert already_done(tmp_path, method, identity)


if __name__ == "__main__":
    test_case_grids()
    test_static_router_capacity_and_input_independence()
    test_ablations()
    for structured in (False, True):
        clean_extension(structured)
    for name in NAMES:
        local_baseline(name)
    with TemporaryDirectory() as folder:
        test_splits_and_permutations(Path(folder))
    with TemporaryDirectory() as folder:
        test_saved_paths_score_from_clean_states(Path(folder))
    print("Passed grid, router, clean state, baseline, split, and replay tests.")
