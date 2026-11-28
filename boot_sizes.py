"""Bootstrap CIs (over documents) for L50 per hop and for the hop costs, every model in res/depth*.json."""
import random
import sys

from analyze_depth import l50
from analyze_sizes import SPEC, load


def curve(R, hop, layers, idx):
    full = 100 * sum(R[f"hop{hop}"]["full"][i] for i in idx) / len(idx)
    accs = [100 * sum(R[f"hop{hop}"][f"all@{L}"][i] for i in idx) / len(idx) for L in layers]
    return l50(layers, accs, full)[0]


def main(B=1000):
    runs = load()
    rng = random.Random(0)
    for name in sorted(runs, key=lambda n: SPEC[n][0]):
        layers, R = runs[name]
        n = len(R["hop1"]["full"])
        samples = {k: [] for k in ("l1", "l2", "l3", "c12", "c23")}
        for _ in range(B):
            idx = [rng.randrange(n) for _ in range(n)]
            b = [curve(R, h, layers, idx) for h in (1, 2, 3)]
            for k, v in (("l1", b[0]), ("l2", b[1]), ("l3", b[2])):
                if v is not None:
                    samples[k].append(v)
            if b[0] is not None and b[1] is not None:
                samples["c12"].append(b[0] - b[1])
            if b[1] is not None and b[2] is not None:
                samples["c23"].append(b[1] - b[2])
        out = []
        for k, v in samples.items():
            if len(v) < 0.8 * B:
                out.append(f"{k} n/a")
                continue
            v.sort()
            out.append(f"{k} [{v[int(0.025 * len(v))]:.1f}, {v[int(0.975 * len(v))]:.1f}]")
        print(f"{name:16s} " + "  ".join(out))


if __name__ == "__main__":
    main()
