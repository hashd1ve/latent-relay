"""Read res/hopping.json with the pre-registered criterion of phase H.

    python analyze_hopping.py [--show N]
"""
import json
import random
import sys

CONDS = ("real", "noise", "shuf")


def boot(a, b, n=4000, seed=0):
    rng = random.Random(seed)
    d = [float(x) - float(y) for x, y in zip(a, b)]
    k = len(d)
    ms = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return 100 * sum(d) / k, 100 * ms[int(0.025 * n)], 100 * ms[int(0.975 * n)]


def pct(v):
    return 100 * sum(v) / max(1, len(v))


def main():
    R = json.load(open("res/hopping.json"))
    ok, n = R["ok"], len(R["cases"])
    print(f"{R['model']}: screened {R['screened']}, eligible failures {R['eligible']}, cases {n}")
    print("screen rates: " + "  ".join(f"{k} {100 * v:.1f}" for k, v in R["screen_rates"].items()))
    print(f"instrument: unpatched rerun right on {sum(ok['none'])}/{n} (must be 0), identity patch = unpatched on "
          f"{sum(a == b for a, b in zip(R['gen']['ident'], R['gen']['none']))}/{n}")

    def keys(pos, cond):
        return [k for k in ok if k.count("|") == 3 and k.split("|")[0] in pos and k.endswith("|" + cond)]

    anyp = {}
    print("\nany-pair rate (their metric) and mean per-pair rate (no selection)")
    for pos in (("t1",), ("t2",), ("t1", "t2")):
        for c in CONDS:
            kk = keys(pos, c)
            anyp[(pos, c)] = [any(ok[k][i] for k in kk) for i in range(n)]
            mean = sum(sum(ok[k]) for k in kk) / len(kk) / n
            print(f"  {'+'.join(pos):6s} {c:5s} any-pair {pct(anyp[(pos, c)]):5.1f}   per pair {100 * mean:4.1f}   "
                  f"({len(kk)} settings)")
        g, lo, hi = boot(anyp[(pos, "real")], anyp[(pos, "noise")])
        print(f"  {'+'.join(pos):6s} real − noise any-pair {g:+.1f} [{lo:+.1f}, {hi:+.1f}]")

    dev = R["dev"]
    di = [i for i in range(n) if dev[i]]
    ti = [i for i in range(n) if not dev[i]]
    real = keys(("t1", "t2"), "real")
    best = max(real, key=lambda k: (sum(ok[k][i] for i in di), k))
    base = best[:-len("real")]
    print(f"\nmechanism: best on dev ({len(di)} cases) = {best}  dev {pct([ok[best][i] for i in di]):.1f}")
    for c in CONDS:
        print(f"  test ({len(ti)} cases) {c:5s} {pct([ok[base + c][i] for i in ti]):5.1f}")
    g, lo, hi = boot([ok[base + 'real'][i] for i in ti], [ok[base + 'noise'][i] for i in ti])
    print(f"  test real − noise {g:+.1f} [{lo:+.1f}, {hi:+.1f}] -> {'PASS' if lo > 0 else 'FAIL'}")
    bn = max(keys(("t1", "t2"), "noise"), key=lambda k: (sum(ok[k][i] for i in di), k))
    print(f"  (for scale: best noise setting on dev {bn} reads {pct([ok[bn][i] for i in ti]):.1f} on test)")

    print("\ncriterion")
    for pos in (("t2",), ("t1", "t2")):
        r, z = pct(anyp[(pos, "real")]), pct(anyp[(pos, "noise")])
        ratio = z / r if r else float("nan")
        verdict = "INFLATED" if ratio >= 0.5 else ("FINE" if ratio <= 0.25 else "PARTLY INFLATED")
        print(f"  {'+'.join(pos):6s} noise/real any-pair = {z:.1f}/{r:.1f} = {ratio:.2f} -> {verdict}")

    show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 0
    rng = random.Random(1)
    for i in sorted(rng.sample(range(n), min(show, n))):
        c = R["cases"][i]
        print(f"\n[{i}] {c['prompt']}  -> e3 {c['e3']!r} (bridge {c['e2']!r}, {c['e2_type']})")
        print(f"   unpatched: {c['base']!r}")
        for cond in ("real", "noise"):
            hits = [k for k in keys(("t1", "t2"), cond) if ok[k][i]]
            ex = R["gen"][hits[0]][i] if hits else ""
            print(f"   {cond:5s}: {len(hits):3d} settings fix it; e.g. {hits[0] if hits else '-'}: {ex!r}")


if __name__ == "__main__":
    main()
