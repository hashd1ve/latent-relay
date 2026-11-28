"""Read res/dca_*.json with the pre-registered criterion of phase G.

    python analyze_dca.py
"""
import json
import os
import random


def boot(a, b, n=4000, seed=0):
    rng = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    k = len(d)
    ms = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return 100 * sum(d) / k, 100 * ms[int(0.025 * n)], 100 * ms[int(0.975 * n)]


def pct(v):
    return 100 * sum(v) / len(v)


def main():
    res = {}
    for m in ("Qwen3-14B-Base", "Qwen3-8B-Base", "Qwen3-4B-Base"):
        f = f"res/dca_{m}.json"
        if os.path.exists(f):
            res[m] = json.load(open(f))
    for m, R in res.items():
        L = R["l_pre"]
        print(f"\n{m} (L_pre = {L}, n = {R['n']}, seed {R['seed']})")
        for key in ("cond_hop1", "cond_hop2", "cond_hop3", "blind_hop2", "blind_hop3"):
            if key not in R:
                continue
            c, u = R[key]["correct"], R[key]["lure"]
            sweep = "  ".join(f"{a.split('@')[1]}:{pct(v):.0f}" for a, v in c.items() if a.startswith("mask@"))
            g, lo, hi = boot(c[f"mask@{L}"], c["full"])
            gp, lop, hip = boot(c[f"maskpre@{L}"], c["full"])
            print(f"  {key:10s} full {pct(c['full']):5.1f} (lure {pct(u['full']):4.1f})  mask@{L} {pct(c[f'mask@{L}']):5.1f} "
                  f"(lure {pct(u[f'mask@{L}']):4.1f})  gain {g:+5.1f} [{lo:+.1f}, {hi:+.1f}]  "
                  f"maskpre {gp:+5.1f} [{lop:+.1f}, {hip:+.1f}]")
            print(f"             sweep {sweep}")
    print("\ncriterion")
    if "Qwen3-14B-Base" in res:
        R = res["Qwen3-14B-Base"]; L = R["l_pre"]; c = R["cond_hop2"]["correct"]
        g, lo, hi = boot(c[f"mask@{L}"], c["full"])
        gp, _, _ = boot(c[f"maskpre@{L}"], c["full"])
        print(f"  1. primary 14B cond 2-hop: {g:+.1f} [{lo:+.1f}, {hi:+.1f}]  -> {'PASS' if g >= 8 and lo > 0 else 'FAIL'}")
        print(f"  3. specificity: maskpre {gp:+.1f} vs mask {g:+.1f} -> {'PASS' if gp <= g / 2 else 'FAIL'}")
        cb = R["blind_hop2"]["correct"]
        g, lo, hi = boot(cb[f"mask@{L}"], cb["full"])
        print(f"  5. secondary 14B blind 2-hop: {g:+.1f} [{lo:+.1f}, {hi:+.1f}] -> {'PASS' if lo > 0 else 'FAIL'}")
    for m in ("Qwen3-8B-Base", "Qwen3-4B-Base"):
        if m in res:
            R = res[m]; L = R["l_pre"]; c = R["cond_hop2"]["correct"]
            g, lo, hi = boot(c[f"mask@{L}"], c["full"])
            print(f"  2. replication {m}: {g:+.1f} [{lo:+.1f}, {hi:+.1f}] -> {'PASS' if lo > 0 else 'FAIL'}")
    for m, R in res.items():
        L = R["l_pre"]; c = R["cond_hop1"]["correct"]
        g, lo, hi = boot(c[f"mask@{L}"], c["full"])
        print(f"  4. no harm 1-hop {m}: {g:+.1f} [{lo:+.1f}, {hi:+.1f}] -> {'PASS' if g >= -2 else 'FAIL'}")


if __name__ == "__main__":
    main()
