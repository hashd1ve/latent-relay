"""Read res/depth.json: breakpoints per hop, cost of a hop, and whether the 1.7B fails like a truncated 8B.

    python analyze_depth.py res/depth.json
"""
import json
import random
import sys

CHANCE = 100 / 6


def pct(v):
    return 100 * sum(v) / max(1, len(v))


def l50(layers, accs, full):
    """First crossing below the midpoint between full-read accuracy and chance, linearly interpolated."""
    mid = (full + CHANCE) / 2
    if full - CHANCE < 10:
        return None, mid
    prev_l, prev_a = layers[0], accs[0]
    for l, a in zip(layers[1:], accs[1:]):
        if a < mid <= prev_a:
            return prev_l + (prev_a - mid) / (prev_a - a) * (l - prev_l), mid
        prev_l, prev_a = l, a
    return None, mid


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def kappa_ci(a, b, n=2000, seed=0):
    rng = random.Random(seed)
    k = len(a)
    ks = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        ks.append(kappa([a[i] for i in idx], [b[i] for i in idx]))
    ks.sort()
    return ks[int(0.025 * n)], ks[int(0.975 * n)]


def main(path):
    R = json.load(open(path))
    small, large = "Qwen3-1.7B-Base", "Qwen3-8B-Base"
    print(f"n = {R['n']}, chance {CHANCE:.1f}")
    bp = {}
    for mname in (small, large):
        layers = R["layers"][mname]
        print(f"\n{mname}  (depth {28 if mname == small else 36})")
        for hop in (1, 2, 3):
            r = R[mname][f"hop{hop}"]
            accs = [pct(r[f"all@{L}"]) for L in layers]
            lures = [pct(r[f"lure@{L}"]) for L in layers]
            full = pct(r["full"])
            b, mid = l50(layers, accs, full)
            bp[mname, hop] = b
            print(f"  hop {hop}: full {full:5.1f} (lure {pct(r['full_lure']):4.1f})  L50 "
                  f"{'n/a' if b is None else f'{b:4.1f}'}   " +
                  "  ".join(f"{L}:{a:.0f}" for L, a in zip(layers, accs)))
            if hop == 3:
                print("          lure by layer: " + "  ".join(f"{L}:{u:.0f}" for L, u in zip(layers, lures)))
        diffs = [bp[mname, h] - bp[mname, h + 1] for h in (1, 2)
                 if bp[mname, h] is not None and bp[mname, h + 1] is not None]
        print(f"  cost of a hop (L50 differences): {[round(d, 1) for d in diffs]}")

    print("\nsmall = truncated large?")
    for hop in (2, 3):
        s = R[small][f"hop{hop}"]
        L8 = R["layers"][large]
        target = pct(s["full"])
        best = min(L8, key=lambda L: abs(pct(R[large][f"hop{hop}"][f"all@{L}"]) - target))
        g = R[large][f"hop{hop}"]
        a, b = s["full"], g[f"all@{best}"]
        k = kappa(a, b)
        lo, hi = kappa_ci(a, b)
        both_wrong = [i for i in range(len(a)) if not a[i] and not b[i]]
        same_wrong = sum(s["full_pred"][i] == g[f"pred@{best}"][i] for i in both_wrong)
        # reference: the 8B's own full read against its truncation (different-depth, same model)
        k_ref = kappa(g["full"], b)
        fw = R["forward"][str(hop)]
        def by_order(v):
            f = [v[i] for i in range(len(v)) if fw[i]]
            nf = [v[i] for i in range(len(v)) if not fw[i]]
            return pct(f), pct(nf), len(f), len(nf)
        print(f"  hop {hop}: 1.7B full {target:.1f}; 8B closest at injection layer {best}: {pct(b):.1f}")
        print(f"    kappa(correct) = {k:.2f} [{lo:.2f}, {hi:.2f}]   (8B full vs 8B@{best}: {k_ref:.2f})")
        print(f"    both wrong on {len(both_wrong)}: same wrong country {same_wrong} "
              f"({100 * same_wrong / max(1, len(both_wrong)):.0f} %, chance 20 %)")
        for name, v in (("1.7B full", a), (f"8B@{best}", b), ("8B full", g["full"])):
            f, nf, nfw, nnf = by_order(v)
            print(f"    {name:9s} accuracy: chain in forward order {f:5.1f} (n={nfw})  not {nf:5.1f} (n={nnf})  "
                  f"diff {f - nf:+.1f}")


if __name__ == "__main__":
    main(sys.argv[1])
