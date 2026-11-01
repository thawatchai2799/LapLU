# LapLU: A Laplace-CDF Activation Function with C^2 Smoothness

LapLU (Laplace Linear Unit) is a branch-free, twice continuously differentiable (C^2)
activation function built from the cumulative distribution function of a Laplace
distribution. It has the closed form

```
LapLU(x) = ReLU(x) - 0.5 * |x| * exp(-|x| / b)
```

where `b > 0` is the Laplace scale, the single parameter of the function.

Unlike ReLU, whose second derivative is zero almost everywhere, LapLU has a continuous
and bounded second derivative. This makes it usable in training objectives that
differentiate through the gradient (a double-backward pass), such as gradient-matching
(Sobolev) losses, gradient-penalty regularizers, and physics-informed networks.

This repository contains the code and the raw per-seed results needed to reproduce the
experiments.

## Repository layout

```
scripts/     experiment scripts (one per benchmark family), the timing microbenchmark,
             and the Figure 11 plotting script
results/     raw per-seed result files (CSV) produced by those scripts, plus timing_fused.csv
figures/     Figure 11 of the manuscript (figure11_sobolev_main.png)
```

## Requirements

- Python 3.9 or newer
- PyTorch (CUDA build recommended)
- torchvision
- numpy
- matplotlib (only for `plot_curves.py` and `build_fig11.py`)
- pandas (only for `build_fig11.py`)

Install with:

```bash
pip install torch torchvision numpy matplotlib
```

## Running the experiments

Every script is self-contained and writes its own results directory. All scripts accept
`--data-root` so the datasets can live outside the repository.

Classification benchmarks (100 epochs, 15 seeds):

```bash
python scripts/laplu_main_MNIST_CIFAR10_CIFAR100_e100.py --data-root ./data
python scripts/laplu_main_FASHIONMNIST_SVHN_e100.py     --data-root ./data
python scripts/LapLU_Swish_GELU_TinyImageNet_e100.py    --data-root ./data
python scripts/ReLU_ELU_TinyImageNet_e100.py            --data-root ./data
```

Scale-parameter (`b`) ablation:

```bash
python scripts/laplu_b025_b05_MNIST_CIFAR10_CIFAR100_e100.py --data-root ./data
python scripts/laplu_b2_b4_MNIST_CIFAR10_CIFAR100_e100.py    --data-root ./data
python scripts/laplu_b15_b25_b3_b35_MNIST_CIFAR10_CIFAR100_e100.py --data-root ./data
```

Modern architecture (ResNet-18, 60 epochs, SGD + cosine, 15 seeds):

```bash
python scripts/LapLU_ResNet18_CIFAR.py --data-root ./data
```

Eikonal PINN (first-order PDE; the objective needs grad u, so training
differentiates through the activation's second derivative):

```bash
python scripts/Eikonal_PINN_Activations.py --seeds 10 --steps 5000 --outdir results_eikonal
python scripts/Eikonal_PINN_Activations.py --seeds 10 --steps 5000 --shape roundedbox
```

Gradient-matching (Sobolev) experiment, including the lambda sweep:

```bash
python scripts/LapLU_DoubleBackprop_Sobolev.py --lam 1
python scripts/LapLU_DoubleBackprop_Sobolev.py --lam 0.1
python scripts/LapLU_DoubleBackprop_Sobolev.py --lam 10
```

Learning curves from a finished run:

```bash
python scripts/plot_curves.py --dir results_main_e100_15seeds
```

Wall-clock microbenchmark (Section IV-G of the paper): eager LapLU versus a custom
closed-form-backward variant and a TorchScript-fused variant, against the fused
built-in ReLU and SiLU kernels. Every variant is checked against the eager forward
values and gradients before it is timed. Run on an otherwise idle GPU:

```bash
python scripts/laplu_timing_fused.py --outdir results_timing
```

A second version of the microbenchmark, `laplu_timing_fused_v2.py`, answers a reviewer's
request made after acceptance: it also times the built-in GELU and ELU kernels, shuffles
the order of the variants in every round, repeats the whole schedule for several rounds
(default 5) and reports each overhead as a range over the per-round medians. Its output
files are `timing_fused_v2_rounds.csv`, `timing_fused_v2_summary.csv` and
`timing_fused_v2_env.txt`:

```bash
python scripts/laplu_timing_fused_v2.py --outdir results_timing
```

Figure 11 (gradient-matching error at lambda = 1). Panel (a) needs the per-step
`history_long.csv` written by the Sobolev script; panel (b) can be drawn from the
published summary file alone:

```bash
python scripts/build_fig11.py --history results_doublebackprop_sobolev/history_long.csv --results results_doublebackprop_sobolev/raw_results.csv --outdir figures
python scripts/build_fig11.py --results results/sobolev_lambda1_20seeds.csv --outdir figures   # panel (b) only
```

## Results files

Each CSV in `results/` holds one row per (dataset, activation, seed) with the final-epoch
test accuracy, the best accuracy, and the wall-clock time in seconds. The Sobolev files
additionally carry the `lambda` column and report `val_mse`, `grad_mse` and `total_loss`.

| File | Contents |
| --- | --- |
| `main_mnist_cifar10_cifar100_15seeds.csv` | MNIST, CIFAR-10, CIFAR-100 (15 seeds, 100 epochs) |
| `fashionmnist_svhn_15seeds.csv` | Fashion-MNIST, SVHN (15 seeds, 100 epochs) |
| `tinyimagenet_15seeds.csv` | Tiny ImageNet (15 seeds, 100 epochs) |
| `resnet18_cifar_15seeds.csv` | ResNet-18 on CIFAR-10/100 (15 seeds, 60 epochs) |
| `sobolev_lambda*.csv` | Gradient-matching error, 20 seeds per condition (stored rounded to six decimals; see the note below) |
| `eikonal_circle_10seeds.csv` | Eikonal PINN on the unit circle: true SDF error, PDE residual, boundary error (10 seeds) |
| `timing_fused.csv` | Median forward+backward time per batch (ms, with quartiles) for relu, silu, laplu_eager, laplu_customgrad, laplu_jit; RTX 4050 Laptop GPU, PyTorch 2.13, batch 128x3x32x32, 200 timed passes after 30 warm-up passes |
| `timing_fused_v2_rounds.csv`, `timing_fused_v2_summary.csv`, `timing_fused_v2_env.txt` | Repeated, interleaved version of the microbenchmark with GELU and ELU added (see "Running the experiments"); the summary file gives, per variant, the median over all rounds and the range of the per-round medians, and the overhead of each LapLU variant relative to each built-in kernel as a range |

## Notes on reproducibility

- Every experiment fixes the seed explicitly and varies only the activation function;
  all other settings are held constant within a benchmark.
- Wall-clock timings were collected on a single consumer GPU and are reported as medians,
  because a subset of runs shared the machine with unrelated background load.
- The results in `results/` are the exact files the reported numbers were computed from.
- Precision of the Sobolev files: the version of `LapLU_DoubleBackprop_Sobolev.py` that
  produced `results/sobolev_*_20seeds.csv` rounded `val_mse`, `grad_mse` and `total_loss`
  to six decimals before writing them, so errors below 1e-6 appear in those files as 0.0
  (this affects mainly the `gauss1d` task for the smooth activations). The published
  version of the paper therefore reports Table VI as medians with interquartile ranges,
  marks cells whose median is below the stored resolution as "< 1e-6", and describes the
  gap to ReLU as orders of magnitude rather than as exact ratios. The script now writes
  full float precision; a re-run will produce unrounded files. The rank-based tests
  (Mann-Whitney U) reported in the paper are unaffected by the rounding beyond tie handling.
- Version history: the manuscript was reviewed against commit `22f3df0`. The changes made
  after acceptance are limited to the precision fix above, the added timing script
  `laplu_timing_fused_v2.py` with its output files, and this README; no result file that
  existed at `22f3df0` was modified.
- `figures/figure11_sobolev_main.png` is the Figure 11 used in the manuscript. In the
  RectLU series the legend label was renamed from the earlier draft label
  `RectLU-inf` to `RectLU` (the m = 10 configuration, label `rectlum10` in the CSV
  files); the plotted data are unchanged.

## License

Released under the MIT License. See `LICENSE` for details.
