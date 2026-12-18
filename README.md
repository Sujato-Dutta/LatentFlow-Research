# LatentFlow

Official repository for **LatentFlow: Multiscale Variate-Patch Forecasting with Structured Adaptation**.

LatentFlow forecasts all variables in a multivariate series. It learns temporal coordinates from the observed window, forecasts them with shared local variate-patch blocks, and combines their predictions after decoding. The model uses several temporal patch lengths and a complementary bank of linear forecasts. A validation comparison determines whether to use the learned blend or the adaptive variate-patch (AVP) reference alone.

![LatentFlow architecture: separate temporal coordinates are forecast and then combined with linear and reference predictions.](assets/latentflow.png)

## Setup

Use Python 3.11 or newer. A CPU is sufficient for the smoke test; use a CUDA-compatible PyTorch build and an NVIDIA GPU for benchmark training.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.

## Data

Download the ETT, Weather, Electricity, and Traffic CSVs from [Time-Series-Library](https://github.com/thuml/Time-Series-Library#prepare-data). Keep the paths shown in [`data_manifest.json`](data_manifest.json). This command verifies the checksums and copies all seven files into `data/`:

```bash
python prepare_data.py --from /path/to/benchmark-data
```

If the CSVs are already under `data/`, run `python prepare_data.py` to verify them in place.

## Run LatentFlow

Start with a short CPU smoke test, then run one benchmark task on a GPU. Run the commands from the repository root.

```bash
python test_clean.py
python reproduce.py pilot --dataset ETTh1 --horizon 96 --model LatentFlow --device cpu
python reproduce.py headline --dataset ETTh1 --horizon 96 --seed 42 --model LatentFlow --device cuda
```

The headline task writes its checkpoints and result records under `results/reproduction/headline/`. For LatentFlow and Direct adaptation, the records distinguish the frozen reference, the learned blend, and the validation-selected forecast. All saved checkpoints are local to the chosen output directory.

## Reproduce Comparisons

Run a baseline on the same dataset, horizon, and seed as LatentFlow:

```bash
python reproduce.py headline --dataset Weather --horizon 720 --seed 42 --model TimePro --device cuda
```

- **Baselines:** `TimePro`, `VPNet`, `xCPD-DLinear`, `DLinear`, `iTransformer`, `TimeMixer`.
- **Internal controls:** `Reference` (AVP alone) and `Direct` (direct adaptation).
- Omit `--model` to run all models for that task. To run the `ablations` phase, first complete the matching seed-42 LatentFlow headline run. See `python reproduce.py --help` for options.

The benchmark uses 96 observed steps, horizons of 96, 192, 336, and 720, and up to 2,048 training and 1,024 validation windows per task. Windows are matched across models. The headline comparison uses seed 42; repeated comparisons use seeds 42 through 46.

For the fixed-budget check on a GH200, `python final_checks.py budget` trains LatentFlow with one learning rate and ten epochs in total (four reference, two density, four extension). Use `python final_checks.py budget_report` to pair the seed-42 results with TimePro, and `python profile_budget42.py --data data` to time the selected ten-epoch checkpoints without retraining. The `profile` and `profile_report` modes of `final_checks.py` replay the main AVP, Direct, and LatentFlow checkpoints under the same batch-one GH200 protocol.

## Repository Layout

| Path | Contents |
|---|---|
| `model.py` | LatentFlow, AVP reference, and Direct adaptation |
| `baselines/` | TimePro, VPNet, xCPD-DLinear, DLinear, iTransformer, and TimeMixer |
| `protocol.py`, `run.py` | Data splits, sampling, optimization, scoring, and profiling |
| `reproduce.py`, `prepare_data.py` | Portable entry points for data verification and training |
| `report.py`, `reuse_report.py` | Paired comparisons and benchmark tables |
| `final_checks.py` | Fixed-budget training and isolated serving profiles |
| `archive/baselines.json` | Reference benchmark scores and profile records for the comparison reports |
| `vista.sh` | Optional example Slurm launcher for GH200 runs |

## License

MIT License

Copyright (c) 2026 LatentFlow contributors

## Authors

- Sujato Dutta \[[LinkedIn](https://in.linkedin.com/in/sujato-dutta)\]
- Chandrajit Bajaj \[[LinkedIn](https://www.linkedin.com/in/chandrajit-bajaj-071792)\]

<!--
MIT License notice for portions of the baseline and shared layer code:
Copyright (c) 2021 THUML @ Tsinghua University (Time-Series-Library).

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
-->
