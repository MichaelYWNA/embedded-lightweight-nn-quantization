# Run the experiments

Create a Python virtual environment and install the dependencies from the repository root.

```bash
python -m venv .venv
# On macOS or Linux, run:
source .venv/bin/activate
# On Windows PowerShell, run .\.venv\Scripts\Activate.ps1 instead.
python -m pip install -r requirements.txt
```

The scripts use CPU and the digits dataset ships with scikit-learn. A CPU build of PyTorch is sufficient. The example run used Python 3.13.7. See the [example environment](../examples/cpu-run/README.md) for the package versions used to generate the tracked CSVs.

## Quick check

```bash
python run_all.py --models MLP --seeds 11 --epochs 1 --no-latency
```

This writes a single model/seed result to `results/`. A full run overwrites reports with the same output names. Use separate working copies when retaining different configurations.

## Full evaluation

Set `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` in the shell before launching Python to match the example's threading environment.

```bash
python run_all.py
python make_figures.py
```

The first command trains four models over three stratified splits, evaluates FP32 and both simulated weight precisions, times FP32 forwards on a CPU, and writes CSVs and `RESULTS.md` to `results/`. Add `--no-latency` to skip the timing phase. The second command writes two architecture and workflow illustrations to `figures/`.

See [implementation and manuscript settings](paper-comparison.md) before comparing the output values with the paper.
