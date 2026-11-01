"""
Controlled wall-clock timing of LapLU on a GPU WITHOUT Triton (e.g. Windows),
version 2: interleaved variants, repeated rounds, GELU included.

Differences from laplu_timing_fused.py (whose output, timing_fused.csv, is kept
in the repository unchanged):
    * gelu and elu are timed as well (fused built-in kernels), so the comparison
      with GELU made in the text is measured rather than assumed;
    * the variants are timed in an interleaved order: every round times every
      variant once, in a freshly shuffled order, so a drift of the GPU clock or
      a background process hits all variants alike instead of one of them;
    * the whole schedule is repeated for --rounds rounds (default 5), and the
      summary reports, per variant, the median over all rounds together with
      the smallest and the largest per-round median, so the overhead can be
      quoted as a range;
    * a short idle pause between variants (--pause, seconds) lets the GPU settle.

As before, every LapLU variant must reproduce the eager forward values and
input gradients before it is timed.

Variants:
    relu, silu, gelu, elu   fused built-in kernels (reference)
    laplu_eager             ReLU(x) - 0.5|x|exp(-|x|/b) as a composition of tensor ops
                            (the implementation used for every reported experiment)
    laplu_customgrad        same forward, custom autograd.Function with the closed-form
                            derivative and one saved intermediate
    laplu_jit               TorchScript version (NNC CUDA fuser; no Triton needed)
    laplu_compiled          torch.compile (inductor); skipped if Triton is missing

Usage (in the training venv, on an otherwise idle GPU):
    python laplu_timing_fused_v2.py
    python laplu_timing_fused_v2.py --rounds 7 --iters 200
Writes timing_fused_v2_rounds.csv (one row per round and variant) and
timing_fused_v2_summary.csv (one row per variant) to --outdir, plus
timing_fused_v2_env.txt with the GPU and software versions. ASCII output only.
"""
import argparse, csv, os, platform, random, statistics, time, warnings
warnings.filterwarnings("ignore", category=FutureWarning)   # torch.jit.script deprecation notice
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 1. eager (reference implementation used in all experiments)
# ---------------------------------------------------------------------------
class LapLUEager(nn.Module):
    def __init__(self, b=1.0):
        super().__init__(); self.b = float(b)

    def forward(self, x):
        ax = x.abs()
        return torch.relu(x) - 0.5 * ax * torch.exp(-ax / self.b)


# ---------------------------------------------------------------------------
# 2. custom autograd.Function with closed-form derivative
#    f'(x) = H(x) - 0.5 sign(x) exp(-|x|/b) (1 - |x|/b)     (branch-free form of eq. 6)
# ---------------------------------------------------------------------------
class _LapLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, b):
        ax = x.abs()
        e = torch.exp(-ax / b)
        ctx.save_for_backward(x, e)
        ctx.b = b
        return torch.relu(x) - 0.5 * ax * e

    @staticmethod
    def backward(ctx, g):
        x, e = ctx.saved_tensors
        b = ctx.b
        ax = x.abs()
        d = (x > 0).to(g.dtype) - 0.5 * torch.sign(x) * e * (1.0 - ax / b)
        return g * d, None


class LapLUCustomGrad(nn.Module):
    def __init__(self, b=1.0):
        super().__init__(); self.b = float(b)

    def forward(self, x):
        return _LapLUFn.apply(x, self.b)


# ---------------------------------------------------------------------------
# 3. TorchScript (NNC CUDA fuser fuses the elementwise chain; no Triton)
# ---------------------------------------------------------------------------
@torch.jit.script
def _laplu_jit(x, b: float):
    ax = x.abs()
    return torch.relu(x) - 0.5 * ax * torch.exp(-ax / b)


class LapLUJit(nn.Module):
    def __init__(self, b=1.0):
        super().__init__(); self.b = float(b)

    def forward(self, x):
        return _laplu_jit(x, self.b)


# ---------------------------------------------------------------------------
def make_stack(act):
    # three activation sites interleaved with cheap 1x1 convs, so the activation is
    # measured inside a realistic forward/backward rather than in isolation
    return nn.Sequential(nn.Conv2d(3, 3, 1), act, nn.Conv2d(3, 3, 1), act, nn.Conv2d(3, 3, 1), act)


def sync_conv_weights(models):
    ref = [m for m in models[0].modules() if isinstance(m, nn.Conv2d)]
    for mod in models[1:]:
        for a, b in zip([m for m in mod.modules() if isinstance(m, nn.Conv2d)], ref):
            a.weight.data.copy_(b.weight.data); a.bias.data.copy_(b.bias.data)


def check_correct(name, model, ref_model, x):
    """Same forward values and same input-gradient as the eager reference."""
    x1 = x.detach().clone().requires_grad_(True)
    x2 = x.detach().clone().requires_grad_(True)
    y1 = ref_model(x1); y2 = model(x2)
    fe = (y1 - y2).abs().max().item()
    y1.sum().backward(); y2.sum().backward()
    ge = (x1.grad - x2.grad).abs().max().item()
    ok = fe < 1e-5 and ge < 1e-4
    print(f"  check {name:16s} max|dy|={fe:.2e}  max|dgrad|={ge:.2e}  {'OK' if ok else 'MISMATCH'}")
    return ok, fe, ge


class Timer:
    """CUDA-event timing on a GPU; wall-clock timing on the CPU (functional check only)."""
    def __init__(self, cuda):
        self.cuda = cuda

    def one(self, model, x):
        if self.cuda:
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record(); y = model(x); y.sum().backward(); e.record(); torch.cuda.synchronize()
            return s.elapsed_time(e)
        t0 = time.perf_counter(); y = model(x); y.sum().backward()
        return 1000.0 * (time.perf_counter() - t0)

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()


def time_fn(model, x, iters, warmup, timer):
    for _ in range(warmup):
        y = model(x); y.sum().backward()
    timer.sync()
    times = [timer.one(model, x) for _ in range(iters)]
    q = statistics.quantiles(times, n=4)
    return statistics.median(times), q[0], q[2], times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", type=int, nargs="+", default=[128, 3, 32, 32])
    ap.add_argument("--iters", type=int, default=200, help="timed passes per variant and round")
    ap.add_argument("--warmup", type=int, default=30, help="untimed passes before each timed block")
    ap.add_argument("--rounds", type=int, default=5, help="repetitions of the full interleaved schedule")
    ap.add_argument("--pause", type=float, default=0.5, help="idle seconds between variants")
    ap.add_argument("--seed", type=int, default=0, help="seed of the per-round shuffle")
    ap.add_argument("--outdir", default="results_timing")
    ap.add_argument("--cpu", action="store_true", help="functional check on the CPU (timings not meaningful)")
    args = ap.parse_args()

    cuda = torch.cuda.is_available() and not args.cpu
    if not cuda and not args.cpu:
        raise SystemExit("CUDA GPU required (use --cpu for a functional check only)")
    dev = "cuda" if cuda else "cpu"
    torch.manual_seed(0)
    x = torch.randn(*args.shape, device=dev, requires_grad=True)
    gpu = torch.cuda.get_device_name(0) if cuda else "CPU (" + platform.processor() + ")"
    env = [f"device: {gpu}", f"torch: {torch.__version__}",
           f"cuda: {torch.version.cuda if cuda else 'n/a'}",
           f"python: {platform.python_version()}", f"os: {platform.platform()}",
           f"shape: {tuple(args.shape)}", f"iters: {args.iters}  warmup: {args.warmup}  rounds: {args.rounds}  pause: {args.pause}",
           f"time: {time.strftime('%Y-%m-%d %H:%M:%S')}"]
    print("\n".join(env))

    eager = make_stack(LapLUEager()).to(dev)
    variants = {
        "relu": make_stack(nn.ReLU()).to(dev),
        "silu": make_stack(nn.SiLU()).to(dev),
        "gelu": make_stack(nn.GELU()).to(dev),
        "elu": make_stack(nn.ELU()).to(dev),
        "laplu_eager": eager,
        "laplu_customgrad": make_stack(LapLUCustomGrad()).to(dev),
        "laplu_jit": make_stack(LapLUJit()).to(dev),
    }
    if cuda:
        try:
            variants["laplu_compiled"] = torch.compile(make_stack(LapLUEager()).to(dev))
            # force compilation now so a Triton failure is caught here, not during timing
            variants["laplu_compiled"](x).sum().backward()
        except Exception as e:
            print("torch.compile skipped:", str(e).splitlines()[0][:100])
            variants.pop("laplu_compiled", None)
    sync_conv_weights(list(variants.values()))

    print("\ncorrectness against eager LapLU (identical conv weights):")
    checks = {}
    for name in ("laplu_customgrad", "laplu_jit", "laplu_compiled"):
        if name in variants:
            # run a few times first so the TorchScript profiling executor has fused
            for _ in range(3): variants[name](x).sum().backward()
            ok, fe, ge = check_correct(name, variants[name], eager, x)
            checks[name] = (fe, ge)
            if not ok:
                raise SystemExit(f"{name} does not match eager LapLU; not timing it")

    timer = Timer(cuda)
    names = list(variants.keys())
    rng = random.Random(args.seed)
    # one untimed pass over every variant so that all kernels are compiled/cached
    for n in names:
        time_fn(variants[n], x, 5, 5, timer)

    print(f"\ntiming: {args.rounds} rounds, variants shuffled within each round, "
          f"{args.iters} timed passes each (median ms)")
    per_round = {n: [] for n in names}      # per-round medians
    all_times = {n: [] for n in names}      # every timed pass
    round_rows = []
    for r in range(1, args.rounds + 1):
        order = names[:]
        rng.shuffle(order)
        print(f"  round {r}: order = {', '.join(order)}")
        for pos, n in enumerate(order, 1):
            if args.pause > 0:
                time.sleep(args.pause)
            med, q1, q3, times = time_fn(variants[n], x, args.iters, args.warmup, timer)
            per_round[n].append(med); all_times[n].extend(times)
            round_rows.append((r, pos, n, med, q1, q3))
            print(f"    {n:16s} {med:8.4f} ms   IQR [{q1:.4f}, {q3:.4f}]")

    print("\nsummary over all rounds (median of all passes; range = min..max of the per-round medians):")
    summary = []
    for n in names:
        allm = statistics.median(all_times[n])
        q = statistics.quantiles(all_times[n], n=4)
        lo, hi = min(per_round[n]), max(per_round[n])
        summary.append((n, allm, q[0], q[2], lo, hi, len(all_times[n])))
        print(f"  {n:16s} {allm:8.4f} ms   IQR [{q[0]:.4f}, {q[2]:.4f}]   per-round medians {lo:.4f} .. {hi:.4f}")

    t = {s[0]: s[1] for s in summary}
    print("\noverhead of the LapLU variants relative to each built-in kernel (median over all rounds),")
    print("with the range implied by the per-round medians:")
    lap = [n for n in ("laplu_eager", "laplu_customgrad", "laplu_jit", "laplu_compiled") if n in t]
    overhead_rows = []
    for base in ("relu", "silu", "gelu", "elu"):
        for n in lap:
            ov = t[n] / t[base] - 1.0
            lo = min(per_round[n]) / max(per_round[base]) - 1.0
            hi = max(per_round[n]) / min(per_round[base]) - 1.0
            overhead_rows.append((n, base, ov, lo, hi))
            print(f"  {n:16s} vs {base:5s} {100*ov:+7.1f}%   (range {100*lo:+.1f}% .. {100*hi:+.1f}%)")
    if "laplu_jit" in t:
        ov_e = t["laplu_eager"] / t["silu"] - 1.0; ov_j = t["laplu_jit"] / t["silu"] - 1.0
        if ov_e > 0:
            print(f"\n  fusion removes {100*(1-ov_j/ov_e):.1f}% of the eager overhead relative to silu "
                  f"(same definition as in timing_fused.csv)")

    os.makedirs(args.outdir, exist_ok=True)
    p1 = os.path.join(args.outdir, "timing_fused_v2_rounds.csv")
    with open(p1, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["round", "position", "variant", "median_ms", "q1_ms", "q3_ms"]); w.writerows(round_rows)
    p2 = os.path.join(args.outdir, "timing_fused_v2_summary.csv")
    with open(p2, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "median_ms_all", "q1_ms_all", "q3_ms_all", "round_median_min_ms", "round_median_max_ms", "n_passes"])
        w.writerows(summary)
        w.writerow([])
        w.writerow(["variant", "baseline", "overhead", "overhead_min", "overhead_max"])
        for r in overhead_rows:
            w.writerow([r[0], r[1], f"{r[2]:.4f}", f"{r[3]:.4f}", f"{r[4]:.4f}"])
    p3 = os.path.join(args.outdir, "timing_fused_v2_env.txt")
    with open(p3, "w") as f:
        f.write("\n".join(env) + "\n")
        for n, (fe, ge) in checks.items():
            f.write(f"check {n}: max|dy|={fe:.3e} max|dgrad|={ge:.3e}\n")
    print("\nwrote", p1, p2, p3)


if __name__ == "__main__":
    main()
