"""Read cross.json: accuracy on all examples and on D* (small wrong on both orders, large right on both),
with paired bootstrap CIs against the controls.

    python analyze.py res/cross.json
"""
import json
import random
import sys


def boot(a, b, n=4000, seed=0):
    """Paired bootstrap 95 % CI of mean(a) - mean(b), in points."""
    rng = random.Random(seed)
    k = len(a)
    d = [x - y for x, y in zip(a, b)]
    ms = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return 100 * sum(d) / k, 100 * ms[int(0.025 * n)], 100 * ms[int(0.975 * n)]


def main(path):
    R = json.load(open(path))
    pairs = R["pairs"]
    h1, h2 = R["per_example"]["hop1"], R["per_example"]["hop2"]
    dstar = [i for i in range(len(h2["small"]))
             if not h2["small"][i] and not h2["small_order2"][i] and h2["large"][i] and h2["large_order2"][i]]
    print(f"n={len(h2['small'])}  D* = {len(dstar)} examples")
    print(f"hop2 all: small {R['hop2']['small']}  large {R['hop2']['large']}  noinject {R['hop2']['noinject']}")
    print("fit:", json.dumps(R["fit"]))
    for h in ("hop1", "hop2"):
        print(f"attn overlap {h}:", json.dumps(R[f"attn_overlap_{h}"]))
    arms = sorted({k.split("@")[0] for k in h2 if "@" in k and not k.split("@")[0].endswith("_dis")})
    print("\naccuracy (hop1 all | hop2 all | hop2 D*)   lure rate on D* in brackets")
    for p in pairs:
        print(f"-- pair sender:receiver {p}")
        for a in arms:
            k = f"{a}@{p}"
            on = [h2[k][i] for i in dstar]
            lure = [h2[f"{a}_dis@{p}"][i] for i in dstar]
            print(f"   {a:12s} {R['hop1'][k]:6.1f} | {R['hop2'][k]:6.1f} | {100 * sum(on) / len(on):6.1f}"
                  f"  [{100 * sum(lure) / len(lure):5.1f}]")
    best = max(pairs, key=lambda p: R["hop1"][f"proc_plus@{p}"])
    print(f"\npre-registered pair (best hop1 proc_plus): {best}")
    noinj = [h2["noinject"][i] for i in dstar]
    for a in ("proc_plus", "proc_attn", "proc_all", "ridge_plus", "ridge_all"):
        x = [h2[f"{a}@{best}"][i] for i in dstar]
        for c, ref in (("noinject", noinj), ("shuf_plus", [h2[f"shuf_plus@{best}"][i] for i in dstar]),
                       ("rand_plus", [h2[f"rand_plus@{best}"][i] for i in dstar])):
            m, lo, hi = boot(x, ref)
            print(f"   D* {a} - {c}: {m:+.1f} [{lo:+.1f}, {hi:+.1f}]")


if __name__ == "__main__":
    main(sys.argv[1])
