"""Phase F: the depth meter across Qwen3 sizes. Reads res/depth.json (1.7B, 8B) and res/depth_{0.6B,4B,14B}.json.

    python analyze_sizes.py
"""
import json
import os
import statistics

from analyze_depth import CHANCE, l50, pct

SPEC = {  # name: (params in B, layers, width)
    "Qwen3-0.6B-Base": (0.6, 28, 1024), "Qwen3-1.7B-Base": (1.7, 28, 2048), "Qwen3-4B-Base": (4, 36, 2560),
    "Qwen3-8B-Base": (8, 36, 4096), "Qwen3-14B-Base": (14, 40, 5120),
}


def load():
    runs = {}
    for f in ("res/depth.json", "res/depth_0.6B.json", "res/depth_4B.json", "res/depth_14B.json"):
        if not os.path.exists(f):
            continue
        R = json.load(open(f))
        for name in SPEC:
            if name in R:
                runs[name] = (R["layers"][name], R[name])
    return runs


def main():
    runs = load()
    rows = []
    print(f"{'model':16s} {'P':>5s} {'L':>3s} {'d':>5s} | full 1/2/3-hop      | L50 1/2/3            | cost 1→2 2→3 | a'2/a'1")
    for name in sorted(runs, key=lambda n: SPEC[n][0]):
        layers, R = runs[name]
        full = [pct(R[f"hop{h}"]["full"]) for h in (1, 2, 3)]
        b = [l50(layers, [pct(R[f"hop{h}"][f"all@{L}"]) for L in layers], full[h - 1])[0] for h in (1, 2, 3)]
        cost = [b[0] - b[1] if b[0] is not None and b[1] is not None else None,
                b[1] - b[2] if b[1] is not None and b[2] is not None else None]
        ap = [(a - CHANCE) / (100 - CHANCE) for a in full]
        ratio = ap[1] / ap[0] if ap[0] > 0 else float("nan")
        rows.append((name, cost, ratio, b))
        P, Lyr, d = SPEC[name]

        def f(x):
            return "  n/a" if x is None else f"{x:5.1f}"
        print(f"{name:16s} {P:5.1f} {Lyr:3d} {d:5d} | {full[0]:5.1f} {full[1]:5.1f} {full[2]:5.1f} | "
              f"{f(b[0])} {f(b[1])} {f(b[2])} | {f(cost[0])} {f(cost[1])} | {ratio:.2f}")
    costs = [c for _, cs, _, _ in rows for c in cs if c is not None]
    if costs:
        m = statistics.mean(costs)
        print(f"\nall measurable hop costs: {[round(c, 1) for c in costs]}  mean {m:.2f}  "
              f"max deviation {max(abs(c - m) for c in costs):.2f}  (criterion: within ±1.5)")
    for a, b in (("Qwen3-0.6B-Base", "Qwen3-1.7B-Base"), ("Qwen3-4B-Base", "Qwen3-8B-Base")):
        ca = [r for r in rows if r[0] == a]
        cb = [r for r in rows if r[0] == b]
        if ca and cb and ca[0][1][0] is not None and cb[0][1][0] is not None:
            print(f"same depth {a} vs {b}: 1→2 cost {ca[0][1][0]:.1f} vs {cb[0][1][0]:.1f} "
                  f"(criterion: differ by ≤ 1.5)")
    ratios = [r[2] for r in rows]
    inc = sum(ratios[i + 1] > ratios[i] for i in range(len(ratios) - 1))
    print(f"a'2/a'1 by size: {[round(x, 2) for x in ratios]}  increases at {inc} of {len(ratios) - 1} steps")


if __name__ == "__main__":
    main()
