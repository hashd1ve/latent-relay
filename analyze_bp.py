"""Read res/backpatch.json with the pre-registered rules: choose on dev, read on test.

    python analyze_bp.py res/backpatch.json res/cross.json
"""
import json
import random
import sys


def boot(a, b, n=4000, seed=0):
    rng = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    k = len(d)
    ms = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return 100 * sum(d) / k, 100 * ms[int(0.025 * n)], 100 * ms[int(0.975 * n)]


def pct(v):
    return 100 * sum(v) / max(1, len(v))


def main(path, cross_path):
    R = json.load(open(path))
    C = json.load(open(cross_path))["per_example"]["hop2"]
    dev, test, test1 = R["dev_hop2"], R["test_hop2"], R["test_hop1"]
    for name, r in (("dev_hop2", dev), ("test_hop2", test), ("test_hop1", test1)):
        agree = sum(a == b for a, b in zip(r["none"], r["base"]))
        print(f"{name}: base {pct(r['base']):.1f}  lure {pct(r['base_lure']):.1f}  cached rerun agrees {agree}/{len(r['base'])}"
              f"  max|dlogit| none {max(r['none_dlogit']):.3f} ident {max(r['ident_dlogit']):.3f}")
    dfail = [i for i, x in enumerate(dev["base"]) if not x]
    # D* as in phase B (1.7B wrong on both orders, 8B right on both), intersected with "wrong here" (SDPA vs eager)
    dstar = [i for i in range(len(test["base"])) if not C["small"][i] and not C["small_order2"][i]
             and C["large"][i] and C["large_order2"][i] and not test["base"][i]]
    print(f"dev failures {len(dfail)}, test D* {len(dstar)}")
    real = [k[:-5] for k in dev["cfg"] if k.endswith("|real")]

    def on(r, key, idx):
        return [r["cfg"][key][i] for i in idx]

    # mechanism: best real on dev failures
    mech = max(real, key=lambda k: pct(on(dev, k + "|real", dfail)))
    print(f"\nmechanism setting (best on dev failures): {mech}  dev {pct(on(dev, mech + '|real', dfail)):.1f}")
    x = on(test, mech + "|real", dstar)
    print(f"  test D*: real {pct(x):.1f}  noise {pct(on(test, mech + '|noise', dstar)):.1f}  shuf {pct(on(test, mech + '|shuf', dstar)):.1f}"
          f"  lure {pct(on(test, mech + '|real|lure', dstar)):.1f}")
    for c in ("noise", "shuf"):
        m, lo, hi = boot(x, on(test, f"{mech}|{c}", dstar))
        print(f"  real - {c}: {m:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    # practical: best real on all of dev
    alld = list(range(len(dev["base"])))
    prac = max(real, key=lambda k: pct(dev["cfg"][k + "|real"]))
    print(f"\npractical setting (best dev overall): {prac}  dev {pct(dev['cfg'][prac + '|real']):.1f} vs base {pct(dev['base']):.1f}")
    allt = list(range(len(test["base"])))
    m, lo, hi = boot(test["cfg"][prac + "|real"], test["base"])
    print(f"  test 2-hop overall: {pct(test['cfg'][prac + '|real']):.1f} vs base {pct(test['base']):.1f}: {m:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    m, lo, hi = boot(test1["cfg"][prac + "|real"], test1["base"])
    print(f"  test 1-hop overall: {pct(test1['cfg'][prac + '|real']):.1f} vs base {pct(test1['base']):.1f}: {m:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    right = [i for i in allt if test["base"][i]]
    print(f"  on the {len(right)} test cases already right: {pct(on(test, prac + '|real', right)):.1f} stay right")
    # Biran's any-pair metric on test D*, per position, real vs noise
    print("\nany-pair metric on test D* (fixed if any of the 35 pairs gives the right city):")
    for p in R["positions"]:
        for c in ("real", "noise", "shuf"):
            keys = [k for k in test["cfg"] if k.startswith(p + "|") and k.endswith("|" + c)]
            fixed = [int(any(test["cfg"][k][i] for k in keys)) for i in dstar]
            print(f"  {p:4s} {c:5s}: {pct(fixed):.1f}")
    # per position: best real-minus-noise on test D* over the grid (exploratory, not a selection)
    print("\ntest D*, real - noise, by setting (top 8):")
    diffs = sorted(((pct(on(test, k + "|real", dstar)) - pct(on(test, k + "|noise", dstar)), k) for k in real), reverse=True)
    for d, k in diffs[:8]:
        print(f"  {k:14s} real {pct(on(test, k + '|real', dstar)):5.1f}  noise {pct(on(test, k + '|noise', dstar)):5.1f}  {d:+.1f}")
    print("\ndev failures, best real by position:")
    for p in R["positions"]:
        ks = [k for k in real if k.startswith(p + "|")]
        b = max(ks, key=lambda k: pct(on(dev, k + "|real", dfail)))
        print(f"  {p}: {b} real {pct(on(dev, b + '|real', dfail)):.1f} noise {pct(on(dev, b + '|noise', dfail)):.1f} "
              f"shuf {pct(on(dev, b + '|shuf', dfail)):.1f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
