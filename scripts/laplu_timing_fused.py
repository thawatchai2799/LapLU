"""
Controlled wall-clock timing of LapLU on a GPU WITHOUT Triton (e.g. Windows).

Compares, per batch (forward + backward, CUDA-event timed, medians):
    relu, silu            fused built-in kernels (reference)
    laplu_eager           ReLU(x) - 0.5|x|exp(-|x|/b) as a composition of tensor ops,
                          backward traced by autograd (the implementation used for
                          every reported experiment)
    laplu_customgrad      same forward, but a custom autograd.Function with the
                          closed-form derivative and a single saved intermediate,
                          which removes the traced backward graph
    laplu_jit             TorchScript version: the TorchScript CUDA fuser (NNC) fuses
                          the elementwise chain into one kernel; no Triton needed
    laplu_compiled        torch.compile (inductor); skipped automatically if Triton
                          is not available

Before timing, the script checks that every variant reproduces the eager
forward values and gradients (max abs error printed), so no variant can look
fast by being wrong.

Usage (in the training venv, on an otherwise idle GPU):
    python laplu_timing_fused.py
    python laplu_timing_fused.py --shape 256 3 32 32 --iters 300
Writes timing_fused.csv to --outdir. ASCII output only.
"""
import argparse, csv, os, statistics, warnings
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
    return ok


def time_fn(model, x, iters, warmup):
    for _ in range(warmup):
        y = model(x); y.sum().backward()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); y = model(x); y.sum().backward(); e.record(); torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    q = statistics.quantiles(times, n=4)
    return statistics.median(times), q[0], q[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", type=int, nargs="+", default=[128, 3, 32, 32])
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--outdir", default="results_timing")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")
    dev = "cuda"; torch.manual_seed(0)
    x = torch.randn(*args.shape, device=dev, requires_grad=True)
    print("device:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| shape", tuple(args.shape))

    eager = make_stack(LapLUEager()).to(dev)
    variants = {
        "relu": make_stack(nn.ReLU()).to(dev),
        "silu": make_stack(nn.SiLU()).to(dev),
        "laplu_eager": eager,
        "laplu_customgrad": make_stack(LapLUCustomGrad()).to(dev),
        "laplu_jit": make_stack(LapLUJit()).to(dev),
    }
    try:
        variants["laplu_compiled"] = torch.compile(make_stack(LapLUEager()).to(dev))
        # force compilation now so a Triton failure is caught here, not during timing
        variants["laplu_compiled"](x).sum().backward()
    except Exception as e:
        print("torch.compile skipped:", str(e).splitlines()[0][:100])
        variants.pop("laplu_compiled", None)
    sync_conv_weights(list(variants.values()))

    print("\ncorrectness against eager LapLU (identical conv weights):")
    for name in ("laplu_customgrad", "laplu_jit", "laplu_compiled"):
        if name in variants:
            # run twice first so the TorchScript profiling executor has fused
            for _ in range(3): variants[name](x).sum().backward()
            if not check_correct(name, variants[name], eager, x):
                raise SystemExit(f"{name} does not match eager LapLU; not timing it")

    print("\ntiming (median forward+backward per batch):")
    rows = []
    for name, model in variants.items():
        med, q1, q3 = time_fn(model, x, args.iters, args.warmup)
        rows.append((name, med, q1, q3))
        print(f"  {name:16s} {med:8.4f} ms   IQR [{q1:.4f}, {q3:.4f}]")

    t = {r[0]: r[1] for r in rows}
    base = t["silu"]
    print(f"\noverhead relative to silu (fused built-in):")
    ov_eager = t["laplu_eager"] / base - 1.0
    for name in ("laplu_eager", "laplu_customgrad", "laplu_jit", "laplu_compiled"):
        if name in t:
            ov = t[name] / base - 1.0
            removed = "" if name == "laplu_eager" or ov_eager <= 0 else f"   removes {100*(1-ov/ov_eager):5.1f}% of the eager overhead"
            print(f"  {name:16s} {100*ov:+6.1f}%{removed}")

    os.makedirs(args.outdir, exist_ok=True)
    p = os.path.join(args.outdir, "timing_fused.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["variant", "median_ms", "q1_ms", "q3_ms"]); w.writerows(rows)
    print("\nwrote", p)


if __name__ == "__main__":
    main()
