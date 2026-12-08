"""Precision, recall, F1 from per-stay counts and a paired bootstrap over stays (2,000 resamples, seed 2026),
as in the paper. Each stay is a dict: correct, wrong (Follow-up lines) and listed_open, open (reference items)."""
import random


def prf(stays):
    c = sum(s["correct"] for s in stays); w = sum(s["wrong"] for s in stays)
    lo = sum(s["listed_open"] for s in stays); o = sum(s["open"] for s in stays)
    p = c / (c + w) if c + w else 0.0
    r = lo / o if o else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def paired_bootstrap(a, b, metric="f1", n=2000, seed=2026):
    """95% interval of metric(a) - metric(b); a and b hold the same stays in the same order."""
    rng = random.Random(seed); k = len(a); d = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        d.append(prf([a[i] for i in idx])[metric] - prf([b[i] for i in idx])[metric])
    d.sort()
    return d[int(0.025 * n)], d[int(0.975 * n) - 1]


if __name__ == "__main__":
    rng = random.Random(0)   # invented counts, only to show the call
    ours = [{"correct": rng.randint(1, 4), "wrong": rng.randint(0, 1), "listed_open": 2, "open": 3} for _ in range(200)]
    base = [{"correct": s["correct"], "wrong": s["wrong"] + rng.randint(0, 2), "listed_open": 2, "open": 3} for s in ours]
    print("ours", {k: round(v, 3) for k, v in prf(ours).items()})
    print("baseline", {k: round(v, 3) for k, v in prf(base).items()})
    lo, hi = paired_bootstrap(ours, base, "precision")
    print(f"precision difference, 95% interval: [{lo:.3f}, {hi:.3f}]")
