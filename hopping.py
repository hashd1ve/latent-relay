"""Phase H: the back-patching metric of Hopping Too Late in its own setting, with controls.

Parametric two-hop queries from their dataset (two_hop.csv), open generation (10 greedy tokens), right if an
alias of e3 appears. For each case the model failed (first and second hop right in isolation, two-hop wrong,
both shortcut prompts wrong), patch the residual of a deeper layer s back into a shallower layer t at the
same position, for every pair on a grid, and generate. Controls at every setting: `noise` (the layer-t state
plus a random vector of norm |h_s - h_t|) and `shuf` (another case's layer-s state at the same position).

    MODELS=Qwen/Qwen3-8B-Base python relay.py hopping      # -> res/hopping.json

See NOTES.md, phase H, for the pre-registered criterion.
"""
import ast
import csv
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from relay import DEV, save

NAME = os.environ.get("MODELS", "Qwen/Qwen3-8B-Base").split(",")[0]
DATA = os.environ.get("DATA", "two_hop.csv")
SCREEN = int(os.environ.get("SCREEN", 6000))
PER_TYPE = int(os.environ.get("PER_TYPE", 50))
MAX_CASES = int(os.environ.get("MAX_CASES", 200))
GRID = [int(x) for x in os.environ.get("GRID", "2,5,8,11,14,17,20,23,26,29,32,35").split(",")]
PAIRS = [(s, t) for s in GRID for t in GRID if s > t]
POS = ("t1", "t2")
NEW = 10
BS = int(os.environ.get("BS", 512))
SEED = 0


def answers(row, key):
    al = [a for a in ast.literal_eval(row[f"{key}_aliases"]) if len(a) > 1]
    return [row[f"{key}_label"]] + al


def hit(pred, ans):
    p = pred.lower()
    return any(a.lower() in p for a in ans)


class Patcher:
    """Causal LM with a forward pre-hook on every decoder layer: records the prefill residual at chosen layers,
    and overwrites it at chosen (row, position) cells, per layer. Decode steps (one token) are untouched."""

    def __init__(self, name):
        self.lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(DEV).eval()
        self.layers = self.lm.model.layers
        self.d = self.lm.config.hidden_size
        self.patch, self.record, self.rec = {}, (), {}
        for i, layer in enumerate(self.layers):
            layer.register_forward_pre_hook(self._hook(i), with_kwargs=True)

    def _hook(self, i):
        def hook(mod, args, kwargs):
            pos_arg = len(args) > 0
            hs = args[0] if pos_arg else kwargs["hidden_states"]
            if hs.shape[1] == 1:
                return None
            if i in self.record:
                self.rec[i] = hs.detach()
            if i not in self.patch:
                return None
            m, v = self.patch[i]
            hs = torch.where(m[..., None], v.to(hs.dtype), hs)
            if pos_arg:
                return (hs,) + tuple(args[1:]), kwargs
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = hs
            return args, kwargs
        return hook

    @torch.inference_mode()
    def generate(self, prompts, patches=None, record=()):
        """Greedy NEW tokens, left padding. prompts: token lists. patches: per row None or (layer, index, vector),
        index into that row's own prompt. Returns the decoded continuations (and recorded states if asked)."""
        B, T = len(prompts), max(map(len, prompts))
        ids = torch.full((B, T), 151643, dtype=torch.long)
        att = torch.zeros((B, T), dtype=torch.long)
        for r, p in enumerate(prompts):
            ids[r, T - len(p):] = torch.tensor(p)
            att[r, T - len(p):] = 1
        ids, att = ids.to(DEV), att.to(DEV)
        pos = (att.cumsum(1) - 1).clamp(min=0)
        self.patch = {}
        for r, pt in enumerate(patches or []):
            if pt is None:
                continue
            layer, idx, vec = pt
            if layer not in self.patch:
                self.patch[layer] = (torch.zeros((B, T), dtype=torch.bool, device=DEV),
                                     torch.zeros((B, T, self.d), dtype=torch.bfloat16, device=DEV))
            m, v = self.patch[layer]
            c = T - len(prompts[r]) + idx
            m[r, c] = True
            v[r, c] = vec.to(DEV, torch.bfloat16)
        self.record, self.rec = tuple(record), {}
        cache = DynamicCache()
        out = self.lm.model(input_ids=ids, attention_mask=att, position_ids=pos, past_key_values=cache, use_cache=True)
        self.patch, self.record = {}, ()
        rec = {k: v[:, :] for k, v in self.rec.items()}
        self.rec = {}
        W = self.lm.lm_head
        nxt = W(out.last_hidden_state[:, -1]).argmax(-1)
        toks = [nxt]
        for _ in range(NEW - 1):
            att = torch.cat([att, torch.ones((B, 1), dtype=torch.long, device=DEV)], 1)
            pos = pos[:, -1:] + 1
            out = self.lm.model(input_ids=nxt[:, None], attention_mask=att, position_ids=pos, past_key_values=cache,
                                use_cache=True)
            nxt = W(out.last_hidden_state[:, -1]).argmax(-1)
            toks.append(nxt)
        gen = torch.stack(toks, 1).cpu().tolist()
        texts = [t.strip().replace("\n", " ") for t in self.tok.batch_decode(gen, skip_special_tokens=True)]
        return (texts, rec, T) if record else texts


def screen(m, tok, rows):
    """Their filter, on our model: returns the cases that fail the two-hop query but know both hops."""
    prompts, keys = [], []
    for n, r in enumerate(rows):
        r1, r2, e1, e2 = r["r1_template"], r["r2_template"], r["e1_label"], r["e2_label"]
        for kind, p in (("two", r["source_prompt"]), ("first", f"{r1.format(e1)} is"), ("second", f"{r2.format(e2)} is"),
                        ("ent", f"{r2.format(e1)} is"), ("rel", f"{r2.format(r1.format(''))}"[:-4])):
            prompts.append(p), keys.append((n, kind))
    order = sorted(range(len(prompts)), key=lambda k: len(prompts[k]))
    gens = [None] * len(prompts)
    t0 = time.time()
    for k in range(0, len(order), BS):
        chunk = order[k:k + BS]
        out = m.generate([tok(prompts[c], add_special_tokens=False)["input_ids"] for c in chunk])
        for c, g in zip(chunk, out):
            gens[c] = g
    print(f"screened {len(rows)} queries x 5 prompts in {time.time() - t0:.0f} s", flush=True)
    res = [dict() for _ in rows]
    for (n, kind), g in zip(keys, gens):
        res[n][kind] = g
    ok = []
    for n, r in enumerate(rows):
        e2a, e3a = answers(r, "e2"), answers(r, "e3")
        s = res[n]
        flags = dict(two=hit(s["two"], e3a), first=hit(s["first"], e2a), second=hit(s["second"], e3a),
                     ent=hit(s["ent"], e3a), rel=hit(s["rel"], e3a))
        res[n]["flags"] = flags
        if flags["first"] and flags["second"] and not flags["two"] and not flags["ent"] and not flags["rel"]:
            ok.append(n)
    tot = {k: sum(x["flags"][k] for x in res) for k in ("two", "first", "second", "ent", "rel")}
    print(f"screen: {tot}; eligible failures {len(ok)}", flush=True)
    return ok, res


def positions(tok, r):
    """Token indices of t1 (last token of e1) and t2 (last token) in the two-hop prompt."""
    p = r["source_prompt"]
    enc = tok(p, add_special_tokens=False, return_offsets_mapping=True)
    span = r["r1_template"].format(r["e1_label"])
    end = p.index(span) + len(span) - 1
    t1 = next(k for k, (s, e) in enumerate(enc["offset_mapping"]) if s <= end < e)
    return enc["input_ids"], dict(t1=t1, t2=len(enc["input_ids"]) - 1)


def main():
    tok = AutoTokenizer.from_pretrained(NAME)
    csv.field_size_limit(10 ** 9)
    rows = list(csv.DictReader(open(DATA)))
    rng = random.Random(SEED)
    rows = rng.sample(rows, min(SCREEN, len(rows)))
    m = Patcher(NAME)
    m.tok = tok
    ok, scr = screen(m, tok, rows)
    by_type = {}
    for n in ok:
        by_type.setdefault(rows[n]["e2_type"], []).append(n)
    cases = [n for v in by_type.values() for n in rng.sample(v, min(PER_TYPE, len(v)))]
    cases = sorted(rng.sample(cases, min(MAX_CASES, len(cases))))
    print(f"cases: {len(cases)} from {len(by_type)} bridge types", flush=True)

    # record the grid layers at t1 and t2 for every case (one prompt per row, no padding issues)
    data = []
    for n in cases:
        ids, ps = positions(tok, rows[n])
        texts, rec, _ = m.generate([ids], record=GRID)
        data.append(dict(n=n, ids=ids, pos=ps, base=texts[0],
                         h={(k, p): rec[k][0, ps[p]].clone() for k in GRID for p in POS}))
    gen = torch.Generator(device=DEV).manual_seed(SEED)
    keys = ["none", "ident"] + [f"{p}|{s}|{t}|{c}" for p in POS for (s, t) in PAIRS for c in ("real", "noise", "shuf")]
    out_ok = {k: [] for k in keys}
    out_gen = {k: [] for k in keys}
    t0 = time.time()
    for q, d in enumerate(data):
        o = data[(q + 1) % len(data)]
        e3a = answers(rows[d["n"]], "e3")
        pts = [None, (17, d["pos"]["t2"], d["h"][(17, "t2")])]
        for p in POS:
            for (s, t) in PAIRS:
                hs, ht = d["h"][(s, p)].float(), d["h"][(t, p)].float()
                g = torch.randn(hs.shape, generator=gen, device=DEV)
                g = g / g.norm() * (hs - ht).norm()
                pts += [(t, d["pos"][p], hs), (t, d["pos"][p], ht + g), (t, d["pos"][p], o["h"][(s, p)])]
        texts = []
        for k in range(0, len(pts), BS):
            texts += m.generate([d["ids"]] * len(pts[k:k + BS]), pts[k:k + BS])
        for key, g in zip(keys, texts):
            out_ok[key].append(hit(g, e3a))
            out_gen[key].append(g)
        if q == 7:
            agree = sum(a == x["base"] for a, x in zip(out_gen["none"], data))
            same = sum(a == b for a, b in zip(out_gen["ident"], out_gen["none"]))
            print(f"  check after 8 cases: unpatched rerun = recorded run {agree}/8, identity patch = unpatched {same}/8"
                  f"  ({(time.time() - t0) / 8:.1f} s per case)", flush=True)
            assert agree >= 7 and same >= 7
    split = [rng.random() < 0.5 for _ in data]
    res = dict(model=NAME, grid=GRID, pairs=PAIRS, positions=POS, screened=len(rows), eligible=len(ok),
               cases=[dict(id=rows[d["n"]]["id"], prompt=rows[d["n"]]["source_prompt"], e2=rows[d["n"]]["e2_label"],
                           e3=rows[d["n"]]["e3_label"], e2_type=rows[d["n"]]["e2_type"], base=d["base"],
                           screen={k: v for k, v in scr[d["n"]].items()}) for d in data],
               dev=split, ok=out_ok, gen=out_gen,
               screen_rates={k: sum(x["flags"][k] for x in scr) / len(scr) for k in ("two", "first", "second", "ent", "rel")})
    print(f"done {len(data)} cases in {time.time() - t0:.0f} s", flush=True)
    save("hopping.json", res)


if __name__ == "__main__":
    main()
