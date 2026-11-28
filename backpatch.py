"""Phase D: back-patching at the answer on in-context two-hop questions, Qwen3-1.7B-Base, no training.

For a position in the answer line, record its residual at a deep layer j and write it back into the same
position at a shallower layer i (< j); everything else is the normal forward pass. Controls at every setting:
`noise` (layer-i state plus a random vector of the same norm as the real push) and `shuf` (another example's
layer-j state). The document and question are run once per example and cached; only the answer line is rerun.

    python backpatch.py        # dev (seed 5) and test (seed 3) grids on 2-hop, test grid on 1-hop -> res/backpatch.json

See NOTES.md, phase D, for the pre-registered criterion.
"""
import copy
import os
import time

import torch
from transformers import AutoTokenizer

from relay import DEV, LARGE, SMALL, Model, acc, build, correct, dataset, distracted, full_seq, save

J = [6, 9, 12, 15, 18, 21, 24]
PAIRS = [(i, j) for j in J for i in range(0, j, 3)]
TARGETS = sorted({i for i, _ in PAIRS})
POS = ("t2", "t1", "cue")
N = int(os.environ.get("N", 300))


def cue_index(b, pos):
    """Indices into b["cue"] of the positions patched."""
    if pos == "t2":
        return [len(b["cue"]) - 1]
    if pos == "t1":
        return [b["cue"].index(b["t1"])]
    return list(range(len(b["cue"])))


def record_cue(m, bs):
    """Full forward of every prompt; keeps, for every layer input, the states at the answer-line positions."""
    layers = tuple(range(m.n_layers))
    out = []
    for k in range(0, len(bs), 32):
        chunk = bs[k:k + 32]
        rs = m.run([full_seq(b) for b in chunk], record=layers)
        for r, b in zip(rs, chunk):
            out.append(dict(rec={l: r["rec"][l][b["cue"]].clone() for l in layers}, logits=r["logits"]))
        del rs
    return out


@torch.inference_mode()
def prefix_cache(m, b):
    P = b["cue"][0]
    ids = torch.tensor([b["ids"][:P]], device=DEV)
    out = m.lm.model(input_ids=ids, position_ids=torch.arange(P, device=DEV)[None],
                     attention_mask=torch.ones((1, P), dtype=torch.long, device=DEV), use_cache=True)
    return out.past_key_values


@torch.inference_mode()
def cue_batch(m, b, cache, layer, rows):
    """Rerun the answer line for every row on top of the cached prefix. rows: (cue indices, values) or None."""
    P, C, B = b["cue"][0], len(b["cue"]), len(rows)
    c = copy.deepcopy(cache)
    c.batch_repeat_interleave(B)
    ids = torch.tensor([b["ids"][P:]] * B, device=DEV)
    pos = torch.arange(P, P + C, device=DEV).expand(B, C)
    att = torch.ones((B, P + C), dtype=torch.long, device=DEV)
    mask = torch.zeros((B, C), dtype=torch.bool, device=DEV)
    vals = torch.zeros((B, C, m.d), dtype=torch.bfloat16, device=DEV)
    for r, row in enumerate(rows):
        if row is not None:
            idx, v = row
            mask[r, idx] = True
            vals[r, idx] = v.to(DEV, torch.bfloat16)
    m.inject = (layer, mask, vals) if bool(mask.any()) else None
    h = m.lm.model(input_ids=ids, attention_mask=att, position_ids=pos, past_key_values=c,
                   use_cache=True).last_hidden_state
    m.inject = None
    W = m.lm.lm_head.weight
    return (h[:, -1].float() @ W[b["cand"]].float().T).cpu()


def grid(m, bs, rec, seed):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    res = {"base": [correct(dict(logits=r["logits"]), b) for r, b in zip(rec, bs)], "none": [], "ident": []}
    res["base_lure"] = [distracted(dict(logits=r["logits"]), b) for r, b in zip(rec, bs)]
    cfg = {}
    t0 = time.time()
    for n, b in enumerate(bs):
        cache = prefix_cache(m, b)
        k = (n + 1) % len(bs)
        bd = bs[k]
        for i in TARGETS:
            rows, keys = [], []
            if i == 0:
                rows.append(None), keys.append("none")
            if i == 12:  # identity: the recorded layer-12 states written back at layer 12
                rows.append((list(range(len(b["cue"]))), rec[n]["rec"][12])), keys.append("ident")
            for (ii, j) in PAIRS:
                if ii != i:
                    continue
                for p in POS:
                    idx = cue_index(b, p)
                    real = rec[n]["rec"][j][idx]
                    hi = rec[n]["rec"][i][idx].float()
                    d = real.float() - hi
                    g = torch.randn(d.shape, generator=gen, device=DEV)
                    g = g / g.norm(dim=-1, keepdim=True) * d.norm(dim=-1, keepdim=True)
                    if p == "t2":
                        didx = cue_index(bd, "t2")
                    elif p == "t1":
                        didx = cue_index(bd, "t1")
                    else:   # align the two answer lines from the end
                        mm = min(len(b["cue"]), len(bd["cue"]))
                        idx = list(range(len(b["cue"]) - mm, len(b["cue"])))
                        didx = list(range(len(bd["cue"]) - mm, len(bd["cue"])))
                    rows.append((cue_index(b, p), real)), keys.append(f"{p}|{i}|{j}|real")
                    rows.append((cue_index(b, p), hi + g)), keys.append(f"{p}|{i}|{j}|noise")
                    rows.append((idx, rec[k]["rec"][j][didx])), keys.append(f"{p}|{i}|{j}|shuf")
            lg = cue_batch(m, b, cache, i, rows)
            for key, z in zip(keys, lg):
                r = dict(logits=z)
                if key in ("none", "ident"):
                    res[key].append(correct(r, b))
                    if key == "none":
                        res.setdefault("none_dlogit", []).append(float((z - rec[n]["logits"]).abs().max()))
                    else:
                        res.setdefault("ident_dlogit", []).append(float((z - rec[n]["logits"]).abs().max()))
                    continue
                cfg.setdefault(key, []).append(correct(r, b))
                cfg.setdefault(key + "|lure", []).append(distracted(r, b))
        del cache
        if n == 15:
            agree = sum(a == b_ for a, b_ in zip(res["none"], res["base"]))
            print(f"  check after 16 examples: cached-prefix rerun agrees with the full forward {agree}/16, "
                  f"max |dlogit| none {max(res['none_dlogit']):.3f}, ident {max(res['ident_dlogit']):.3f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
            assert agree >= 15, "cached rerun does not reproduce the full forward"
    res["cfg"] = cfg
    return res


def main():
    tok = AutoTokenizer.from_pretrained(LARGE)
    m = Model(SMALL)
    out = dict(pairs=PAIRS, positions=POS, n=N)
    for name, seed, hop in (("dev_hop2", 5, 2), ("test_hop2", 3, 2), ("test_hop1", 3, 1)):
        t0 = time.time()
        exs = dataset(seed, N, tok)
        bs = [build(e, hop, 0, tok) for e in exs]
        rec = record_cue(m, bs)
        r = grid(m, bs, rec, seed)
        out[name] = r
        best = max((k for k in r["cfg"] if k.endswith("|real")), key=lambda k: sum(r["cfg"][k]))
        print(f"{name}: base {acc(r['base'])} (lure {acc(r['base_lure'])}), none {acc(r['none'])}, "
              f"best real overall {best} {acc(r['cfg'][best])}  ({time.time() - t0:.0f} s)", flush=True)
        del rec
        torch.cuda.empty_cache()
    save("backpatch.json", out)


if __name__ == "__main__":
    main()
