# LatentFlow

Official repository for **LatentFlow: Multiscale Variate-Patch Forecasting with Structured Adaptation**.

LatentFlow forecasts all variables in a multivariate series. It learns temporal coordinates from the observed window, forecasts them with shared local variate-patch blocks, and combines their predictions after decoding. The model uses several temporal patch lengths and a complementary bank of linear forecasts. A validation comparison determines whether to use the learned blend or the adaptive variate-patch (AVP) reference alone.

## Setup

Use Python 3.11 or newer. A CPU is sufficient for the smoke test; use a CUDA-compatible PyTorch build and an NVIDIA GPU for benchmark training.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.

### Data

Download the processed ETT, Weather, Electricity, and Traffic CSVs from the [Time-Series-Library data collection](https://github.com/thuml/Time-Series-Library#preparation). Keep the relative paths in [`data_manifest.json`](data_manifest.json), with `ETT-small/`, `weather/`, `electricity/`, and `traffic/` under the same directory. The data are distributed by their providers rather than bundled with the code. `prepare_data.py` checks the file hashes and copies the seven inputs into `data/`:

```bash
python prepare_data.py --from /path/to/benchmark-data
python prepare_data.py
```

To use a shared dataset without copying it, verify it with `python prepare_data.py --data /path/to/benchmark-data` and pass the same `--data` path when running experiments. Keep the CSV bytes unchanged.

## Run LatentFlow

Start with a short CPU smoke test, then run one benchmark task on a GPU. Run the commands from the repository root.

```bash
python test_clean.py
python reproduce.py pilot --dataset ETTh1 --horizon 96 --model LatentFlow --device cpu
python reproduce.py headline --dataset ETTh1 --horizon 96 --seed 42 --model LatentFlow --device cuda
```

The headline task writes its checkpoints and result records under `results/reproduction/headline/`. For LatentFlow and Direct adaptation, the records distinguish the frozen reference, the learned blend, and the validation-selected forecast. All saved checkpoints are local to the chosen output directory.

## Reproduce Comparisons

Use `--model Direct` for direct adaptation, `--model Reference` for AVP alone, or one of `TimePro`, `VPNet`, `xCPD-DLinear`, `DLinear`, `iTransformer`, and `TimeMixer`. Omit `--model` to run all eligible models for that task. For example:

```bash
python reproduce.py headline --dataset Weather --horizon 720 --seed 42 --model Direct --device cuda
python reproduce.py headline --dataset Weather --horizon 720 --seed 42 --model TimePro --device cuda
python reproduce.py ablations --dataset Weather --horizon 720 --seed 42 --device cuda
```

An ablation needs the matching seed-42 LatentFlow headline run in the same output root. Use `--output` to choose a different results directory. `python reproduce.py --help` lists the available experiments and arguments.

The controlled protocol uses 96 observed steps, horizons of 96, 192, 336, and 720, and up to 2,048 training and 1,024 validation windows per task. Sampling is fixed across models and model seeds; all eligible test origins are scored. Checkpoint selection uses validation MSE. Model-specific optimization settings are defined in the runners. The headline comparison uses seed 42; the repeated comparisons use seeds 42 through 46.

## Repository Layout

| Path | Contents |
|---|---|
| `model.py` | LatentFlow, AVP reference, and Direct adaptation |
| `baselines/` | TimePro, VPNet, xCPD-DLinear, DLinear, iTransformer, and TimeMixer |
| `protocol.py`, `run.py` | Data splits, sampling, optimization, scoring, and profiling |
| `reproduce.py`, `prepare_data.py` | Portable entry points for data verification and training |
| `report.py`, `reuse_report.py` | Paired comparisons and benchmark tables |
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
