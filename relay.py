"""Latent evidence relay: a frozen receiver answers from residual states of a sender's prefill.

    python relay.py pilot            # accuracy of both models on the full prompt, to size the task
    python relay.py check            # instrument checks (must pass before anything else is read)
    python relay.py self             # phase A: self-relay 8B -> 8B, injection layer x selection
    python relay.py cross            # phase B: 1.7B -> 8B with closed-form maps

Results go to $OUT (default res/) as JSON. See NOTES.md for the design and the pre-registered criteria.
"""
import json
import os
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SMALL = "Qwen/Qwen3-1.7B-Base"
LARGE = "Qwen/Qwen3-8B-Base"
OUT = os.environ.get("OUT", "res")
N_ENT = int(os.environ.get("N_ENT", 6))
BATCH = int(os.environ.get("BATCH", 16))
DEV = "cuda"

# ---------------------------------------------------------------- data

ONSETS = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z",
          "br", "dr", "gr", "kr", "tr", "st", "th", "pl", "fl", "sk"]
VOWELS = ["a", "e", "i", "o", "u", "ai", "ei", "ou", "ae"]
CODAS = ["", "", "", "n", "r", "l", "s", "m", "x", "th", "nd"]
SUFFIX = ["Holdings", "Systems", "Labs", "Group", "Works", "Partners", "Industries", "Logistics"]
TEMPL = {
    "works": ["{p} works for {c}.", "{p} is employed by {c}.", "{p} has a job at {c}."],
    "hq": ["{c} is headquartered in {x}.", "{c} has its headquarters in {x}.", "The headquarters of {c} are in {x}."],
    "born": ["{p} was born in {x}.", "{p} grew up in {x}.", "{p} is a native of {x}."],
}
QUESTION = {2: "In which city is the company that {p} works for headquartered?",
            1: "In which city is {c} headquartered?"}
CUE = {2: "Answer: The company that {p} works for is headquartered in",
       1: "Answer: {c} is headquartered in"}
HEAD = "Read the facts below, then answer the question.\nQuestion: {q}\n\nFacts:\n"
HEAD_BLIND = "Read the facts below, then answer the question.\n\nFacts:\n"
TAIL = "\n\nQuestion: {q}\n{cue}"


def word(rng, nsyl):
    return "".join(rng.choice(ONSETS) + rng.choice(VOWELS) + rng.choice(CODAS) for _ in range(nsyl)).capitalize()


def unique(rng, make, n, used):
    out = []
    while len(out) < n:
        w = make()
        if w not in used:
            used.add(w)
            out.append(w)
    return out


def make_example(rng, tok, n=N_ENT):
    used = set()
    people = unique(rng, lambda: word(rng, 2) + " " + word(rng, rng.choice([1, 2])), n, used)
    companies = unique(rng, lambda: word(rng, 2) + " " + rng.choice(SUFFIX), n, used)
    while True:  # cities must have distinct first tokens after a space: that is how answers are scored
        cities = unique(rng, lambda: word(rng, rng.choice([2, 3])), n, set(used))
        cand = [tok(" " + c, add_special_tokens=False)["input_ids"][0] for c in cities]
        if len(set(cand)) == n:
            break
    emp = rng.sample(range(n), n)       # person i works for company emp[i]
    hq = rng.sample(range(n), n)        # company j is headquartered in city hq[j]
    born = [rng.choice([x for x in range(n) if x != hq[emp[i]]]) for i in range(n)]
    facts = []
    for i in range(n):
        facts.append(dict(kind="works", key=i, obj=companies[emp[i]], subj=people[i],
                          text=rng.choice(TEMPL["works"]).format(p=people[i], c=companies[emp[i]])))
        facts.append(dict(kind="born", key=i, obj=cities[born[i]], subj=people[i],
                          text=rng.choice(TEMPL["born"]).format(p=people[i], x=cities[born[i]])))
    for j in range(n):
        facts.append(dict(kind="hq", key=j, obj=cities[hq[j]], subj=companies[j],
                          text=rng.choice(TEMPL["hq"]).format(c=companies[j], x=cities[hq[j]])))
    t = rng.randrange(n)
    orders = [rng.sample(range(len(facts)), len(facts)) for _ in range(2)]
    return dict(people=people, companies=companies, cities=cities, emp=emp, hq=hq, born=born, facts=facts,
                target=t, gold=hq[emp[t]], distractor=born[t], cand=cand, orders=orders)


def build(ex, hop, variant, tok, blind=False):
    """Token ids of the full prompt, with the positions of the document and of the gold fact lines.

    blind: the question is not shown before the facts, so the document is read without knowing what will be asked."""
    p = ex["people"][ex["target"]]
    c = ex["companies"][ex["emp"][ex["target"]]]
    q = QUESTION[hop].format(p=p, c=c)
    head = HEAD_BLIND if blind else HEAD.format(q=q)
    lines = [ex["facts"][i] for i in ex["orders"][variant]]
    gold_keys = {("hq", ex["emp"][ex["target"]])}
    if hop == 2:
        gold_keys.add(("works", ex["target"]))
    # gold_plus: the lines a 2-hop answer needs plus the two that make the shortcut tempting: where the person
    # was born (city Y) and the company headquartered in Y. With only the gold lines, one city is in view and
    # "name the city you see" answers without composing anything.
    t = ex["target"]
    lure = ex["hq"].index(ex["born"][t])
    plus_keys = {("hq", ex["emp"][t]), ("works", t), ("born", t), ("hq", lure)}
    spans, objs, subjs, cur = [], [], [], len(head)
    for f in lines:
        k = (f["kind"], f["key"])
        spans.append((cur, cur + len(f["text"]), k in gold_keys, k in plus_keys))
        ob_b = cur + len(f["text"]) - 1                      # every line ends with "<object>."
        objs.append((ob_b - len(f["obj"]), ob_b))
        sa = cur + f["text"].index(f["subj"])
        subjs.append((sa, sa + len(f["subj"])))
        assert f["text"].endswith(f["obj"] + ".")
        cur += len(f["text"]) + 1
    doc_end = cur - 1
    text = head + "\n".join(f["text"] for f in lines) + TAIL.format(q=q, cue=CUE[hop].format(p=p, c=c))
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    doc, oracle, last, plus = [], [], [], []
    for i, (s, e) in enumerate(offs):
        if len(head) <= s < doc_end:
            doc.append(i)
            for (a, b, g, pl) in spans:
                if a <= s < b and g:
                    oracle.append(i)
                    if e >= b:
                        last.append(i)
                if a <= s < b and pl:
                    plus.append(i)
    assert doc and oracle and len(last) == len(gold_keys), (len(doc), len(oracle), last)
    obj_all, obj_last = [], []
    for (oa, ob) in objs:   # tokens overlapping the object's characters (Qwen tokens carry the leading space)
        toks = [i for i in doc if offs[i][0] < ob and offs[i][1] > oa]
        assert toks
        obj_all += toks
        obj_last.append(toks[-1])
    subj_last = []
    for (sa, sb) in subjs:
        toks = [i for i in doc if offs[i][0] < sb and offs[i][1] > sa]
        assert toks
        subj_last.append(toks[-1])
    # the answer line, and the last token of the question's entity inside it (person on 2-hop, company on 1-hop)
    cue_start = text.rfind("\n") + 1
    cue = [i for i, (s_, e_) in enumerate(offs) if s_ >= cue_start]
    ent = p if hop == 2 else c
    ea = text.rfind(ent)
    t1 = [i for i, (s_, e_) in enumerate(offs) if s_ < ea + len(ent) and e_ > ea][-1]
    assert t1 in cue
    return dict(ids=ids, cue=cue, t1=t1, doc=doc, oracle=oracle, last=last, gold_plus=plus, obj_all=sorted(obj_all),
                obj_last=sorted(obj_last), subj_obj_last=sorted(set(subj_last + obj_last)), cand=ex["cand"], gold=ex["gold"], distractor=ex["distractor"])


def dataset(seed, n, tok):
    rng = random.Random(seed)
    return [make_example(rng, tok) for _ in range(n)]


# ---------------------------------------------------------------- model wrapper

class Model:
    """Frozen causal LM with a pre-hook on every decoder layer: records layer inputs or overwrites them."""

    def __init__(self, name, attn="sdpa"):
        self.lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation=attn).to(DEV).eval()
        self.layers = self.lm.model.layers
        self.n_layers = len(self.layers)
        self.d = self.lm.config.hidden_size
        self.record, self.recorded = set(), {}
        self.inject = None          # (layer, mask B x T bool, values B x T x d)
        self.attn_record, self.attn = set(), {}
        for i, layer in enumerate(self.layers):
            layer.register_forward_pre_hook(self._pre(i))
            layer.self_attn.register_forward_hook(self._attn_hook(i))

    def _pre(self, i):
        def hook(mod, args):
            hs = args[0]
            if self.inject is not None and self.inject[0] == i:
                _, m, v = self.inject
                hs = torch.where(m[..., None], v.to(hs.dtype), hs)
            if i in self.record:
                self.recorded[i] = hs.detach()
            if self.inject is not None and self.inject[0] == i:
                return (hs,) + tuple(args[1:])
            return None
        return hook

    def _attn_hook(self, i):
        def hook(mod, args, out):
            if i in self.attn_record and isinstance(out, tuple) and len(out) > 1 and out[1] is not None:
                self.attn[i] = out[1].detach()
        return hook

    @torch.inference_mode()
    def run(self, seqs, record=(), inject_layer=None, attn_layers=()):
        """seqs: dicts with ids, pos, cand and optionally slots (indices) + vals (k x d) to inject at inject_layer.

        Returns per sequence: candidate logits (float, cpu), and if asked, the recorded layer inputs and the
        attention rows of the last real position (heads averaged), both trimmed to the real length.
        """
        out = []
        for b0 in range(0, len(seqs), BATCH):
            chunk = seqs[b0:b0 + BATCH]
            B, T = len(chunk), max(len(s["ids"]) for s in chunk)
            ids = torch.full((B, T), 151643, dtype=torch.long)
            pos = torch.zeros((B, T), dtype=torch.long)
            att = torch.zeros((B, T), dtype=torch.long)
            for b, s in enumerate(chunk):
                n = len(s["ids"])
                ids[b, :n] = torch.tensor(s["ids"])
                pos[b, :n] = torch.tensor(s["pos"])
                pos[b, n:] = torch.arange(s["pos"][-1] + 1, s["pos"][-1] + 1 + T - n)
                att[b, :n] = 1
            ids, pos, att = ids.to(DEV), pos.to(DEV), att.to(DEV)
            self.inject = None
            if inject_layer is not None and any(s.get("vals") is not None for s in chunk):
                m = torch.zeros((B, T), dtype=torch.bool, device=DEV)
                v = torch.zeros((B, T, self.d), dtype=torch.bfloat16, device=DEV)
                for b, s in enumerate(chunk):
                    if s.get("vals") is not None:
                        sl = torch.tensor(s["slots"], device=DEV)
                        m[b, sl] = True
                        v[b, sl] = s["vals"].to(DEV, torch.bfloat16)
                self.inject = (inject_layer, m, v)
            self.record, self.recorded = set(record), {}
            self.attn_record, self.attn = set(attn_layers), {}
            kw = dict(output_attentions=True) if attn_layers else {}
            h = self.lm.model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False, **kw).last_hidden_state
            self.inject = None
            W = self.lm.lm_head.weight
            for b, s in enumerate(chunk):
                n = len(s["ids"])
                r = dict(logits=(h[b, n - 1].float() @ W[s["cand"]].float().T).cpu())
                if record:
                    r["rec"] = {l: self.recorded[l][b, :n] for l in record}
                if attn_layers:
                    r["attn"] = {l: self.attn[l][b, :, n - 1, :n].float().mean(0) for l in attn_layers}
                out.append(r)
            self.recorded, self.attn = {}, {}
        return out


# ---------------------------------------------------------------- relay sequences

PLACEHOLDER = None


def placeholder(tok):
    global PLACEHOLDER
    if PLACEHOLDER is None:
        PLACEHOLDER = tok("_", add_special_tokens=False)["input_ids"][0]
    return PLACEHOLDER


def full_seq(b):
    return dict(ids=b["ids"], pos=list(range(len(b["ids"]))), cand=b["cand"])


def relay_seq(b, sel, tok, vals=None, sel_pos=None):
    """prefix + [slots at the selected document positions] + suffix, with original position ids.

    sel: positions (into b's full sequence) that become slots. vals: k x d states to inject (None = placeholder
    only). sel_pos: position ids for the slots if they differ from sel (the shuffled control)."""
    d0, d1 = b["doc"][0], b["doc"][-1] + 1
    pre, suf = list(range(d0)), list(range(d1, len(b["ids"])))
    ids = [b["ids"][i] for i in pre] + [placeholder(tok)] * len(sel) + [b["ids"][i] for i in suf]
    pos = pre + list(sel_pos if sel_pos is not None else sel) + suf
    slots = list(range(len(pre), len(pre) + len(sel)))
    return dict(ids=ids, pos=pos, cand=b["cand"], slots=slots, vals=vals)


def correct(r, b):
    return int(int(r["logits"].argmax()) == b["gold"])


def distracted(r, b):
    return int(int(r["logits"].argmax()) == b["distractor"])


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1)
    print("saved", os.path.join(OUT, name), flush=True)


def acc(v):
    return round(100 * sum(v) / max(1, len(v)), 1)


# ---------------------------------------------------------------- phases

def pilot():
    tok = AutoTokenizer.from_pretrained(LARGE)
    exs = dataset(0, 100, tok)
    res = {}
    for name in (SMALL, LARGE):
        m = Model(name)
        for hop in (1, 2):
            bs = [build(e, hop, 0, tok) for e in exs]
            rs = m.run([full_seq(b) for b in bs])
            res[f"{name}|hop{hop}"] = dict(acc=acc([correct(r, b) for r, b in zip(rs, bs)]),
                                           distractor=acc([distracted(r, b) for r, b in zip(rs, bs)]))
            print(name, hop, res[f"{name}|hop{hop}"], flush=True)
        del m
        torch.cuda.empty_cache()
    print("example prompt:\n" + tok.decode(build(exs[0], 2, 0, tok)["ids"]))
    save(f"pilot_n{N_ENT}.json", res)


def check():
    tok = AutoTokenizer.from_pretrained(LARGE)
    exs = dataset(0, 16, tok)
    m = Model(LARGE)
    bs = [build(e, 2, 0, tok) for e in exs]
    L = 18
    batched = m.run([full_seq(b) for b in bs], record=(L,))
    single = [m.run([full_seq(b)], record=(L,))[0] for b in bs]
    rel = max(float((a["rec"][L].float() - s["rec"][L].float()).norm() / s["rec"][L].float().norm())
              for a, s in zip(batched, single))
    agree = sum(int(a["logits"].argmax() == s["logits"].argmax()) for a, s in zip(batched, single))
    print(f"batched vs single: max rel_l2 at layer {L} = {rel:.2e}, argmax agree {agree}/{len(bs)}")
    # identity injection: overwrite every document position of the unmodified prompt with its own state
    # (compared with the batched run, same batch composition: must be exact)
    ident = m.run([dict(full_seq(b), slots=b["doc"], vals=a["rec"][L][b["doc"]]) for b, a in zip(bs, batched)],
                  inject_layer=L)
    dl = max(float((a["logits"] - s["logits"]).abs().max()) for a, s in zip(ident, batched))
    print(f"identity injection at layer {L}: max |dlogit| = {dl:.3e}")
    # all_doc at layer 0 must be the full forward (the slot states at the input of layer 0 are the embeddings)
    emb = [m.run([full_seq(b)], record=(0,))[0]["rec"][0] for b in bs]
    l0 = m.run([relay_seq(b, b["doc"], tok, vals=e[b["doc"]]) for b, e in zip(bs, emb)], inject_layer=0)
    dl0 = max(float((a["logits"] - s["logits"]).abs().max()) for a, s in zip(l0, batched))
    ag0 = sum(int(a["logits"].argmax() == s["logits"].argmax()) for a, s in zip(l0, batched))
    print(f"all_doc relay at layer 0: max |dlogit| = {dl0:.3e}, argmax agree {ag0}/{len(bs)}")
    save("check.json", dict(batched_rel_l2=rel, batched_agree=agree, identity_dlogit=dl, layer0_dlogit=dl0,
                            layer0_agree=ag0, n=len(bs)))


def selections(b, rng):
    k = len(b["oracle"])
    return dict(all_doc=b["doc"], oracle=b["oracle"], oracle_last=b["last"], gold_plus=b["gold_plus"],
                random_k=sorted(rng.sample(b["doc"], k)))


SELF_ARMS = os.environ.get("ARMS", "all_doc,oracle,oracle_last,random_k,gold_plus").split(",")


def self_relay():
    N = int(os.environ.get("N", 200))
    layers = [int(x) for x in os.environ.get("LAYERS", "0,6,9,12,18,24,30").split(",")]
    tok = AutoTokenizer.from_pretrained(LARGE)
    exs = dataset(1, N, tok)
    m = Model(LARGE)
    res = dict(layers=layers, n=N, per_example={})
    for hop in (1, 2):
        t0 = time.time()
        bs = [build(e, hop, 0, tok) for e in exs]
        full = m.run([full_seq(b) for b in bs], record=tuple(layers))
        full1 = m.run([full_seq(build(e, hop, 1, tok)) for e in exs])
        rng = random.Random(hop)
        sels = [selections(b, rng) for b in bs]
        rows = dict(full=[correct(r, b) for r, b in zip(full, bs)],
                    full_order2=[correct(r, b) for r, b in zip(full1, bs)])
        rows["full_distractor"] = [distracted(r, b) for r, b in zip(full, bs)]
        for name in ("oracle", "all_doc"):
            rs = m.run([relay_seq(b, s[name], tok) for b, s in zip(bs, sels)])
            rows[f"noinject_{name}"] = [correct(r, b) for r, b in zip(rs, bs)]
        for L in layers:
            for name in SELF_ARMS:
                seqs = [relay_seq(b, s[name], tok, vals=f["rec"][L][s[name]]) for b, s, f in zip(bs, sels, full)]
                rs = m.run(seqs, inject_layer=L)
                rows[f"{name}@{L}"] = [correct(r, b) for r, b in zip(rs, bs)]
                if name in ("oracle", "gold_plus", "all_doc"):
                    rows[f"{name}_distractor@{L}"] = [distracted(r, b) for r, b in zip(rs, bs)]
            # shuffled: the next example's oracle states, shifted to start where this document starts
            seqs = []
            for i, b in enumerate(bs):
                j = (i + 1) % N
                o = sels[j]["oracle"]
                shift = b["doc"][0] - bs[j]["doc"][0]
                seqs.append(relay_seq(b, o, tok, vals=full[j]["rec"][L][o], sel_pos=[p + shift for p in o]))
            rs = m.run(seqs, inject_layer=L)
            rows[f"shuffled@{L}"] = [correct(r, b) for r, b in zip(rs, bs)]
            print(f"hop {hop} layer {L}: " + "  ".join(f"{k.split('@')[0]} {acc(v)}" for k, v in rows.items()
                                                       if k.endswith(f"@{L}")), flush=True)
        res[f"hop{hop}"] = {k: acc(v) for k, v in rows.items()}
        res["per_example"][f"hop{hop}"] = rows
        print(f"hop {hop}: full {acc(rows['full'])}, noinject_oracle {acc(rows['noinject_oracle'])}, "
              f"noinject_all {acc(rows['noinject_all_doc'])}  ({time.time() - t0:.0f} s)", flush=True)
        del full
        torch.cuda.empty_cache()
    save(os.environ.get("TAG", "self") + ".json", res)


# ---------------------------------------------------------------- phase B

def fit_maps(X, Y, lam):
    """Closed-form maps from sender states X (n x ds) to receiver states Y (n x dl), all float32 on GPU."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vh = torch.linalg.svd(Yc.T @ Xc, full_matrices=False)       # dl x ds
    R = U @ Vh
    s = S.sum() / (Xc ** 2).sum()
    G = Xc.T @ Xc
    W = torch.linalg.solve(G + lam * G.diagonal().mean() * torch.eye(G.shape[0], device=G.device), Xc.T @ Yc)
    Q, _ = torch.linalg.qr(torch.randn(Y.shape[1], X.shape[1], device=X.device, generator=torch.Generator(X.device).manual_seed(0)))
    return dict(mx=mx, my=my, R=R, s=s, W=W, Q=Q)


def apply_map(M, X, kind):
    Xc = X.float() - M["mx"]
    if kind == "proc":
        return M["my"] + M["s"] * Xc @ M["R"].T
    if kind == "rand":
        return M["my"] + M["s"] * Xc @ M["Q"].T
    if kind == "ridge":
        return M["my"] + Xc @ M["W"]
    raise ValueError(kind)


def r2(M, X, Y, kind):
    P = apply_map(M, X, kind)
    return float(1 - ((P - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def cross():
    N = int(os.environ.get("N", 300))
    NCAL = int(os.environ.get("NCAL", 200))
    pairs = [tuple(int(y) for y in x.split(":")) for x in os.environ.get("PAIRS", "5:6,9:12,14:18,19:24").split(",")]
    tok = AutoTokenizer.from_pretrained(LARGE)
    exs, cal = dataset(3, N, tok), dataset(4, NCAL, tok)
    sl, ll = [p[0] for p in pairs], [p[1] for p in pairs]

    small = Model(SMALL, attn="eager")
    # calibration states (both question types, all positions but the first 4)
    calb = [build(e, h, 0, tok) for e in cal for h in (1, 2)]
    cs = small.run([full_seq(b) for b in calb], record=tuple(sl))
    Xs = {l: torch.cat([r["rec"][l][4:].float() for r in cs]) for l in sl}
    del cs
    # evaluation: sender reads the full prompt on both orders; states at the sender layers, attention rows
    data = {}
    for hop in (1, 2):
        bs = [build(e, hop, 0, tok) for e in exs]
        rs = small.run([full_seq(b) for b in bs], record=tuple(sl), attn_layers=tuple(range(small.n_layers)))
        r1 = small.run([full_seq(build(e, hop, 1, tok)) for e in exs])
        data[hop] = dict(bs=bs, srec=[{l: r["rec"][l][b["doc"]].clone() for l in sl} for r, b in zip(rs, bs)],
                         sattn=[torch.stack([r["attn"][l] for l in range(small.n_layers)]) for r in rs],
                         s0=[correct(r, b) for r, b in zip(rs, bs)], s1=[correct(r, b) for r, b in zip(r1, bs)],
                         sdis=[distracted(r, b) for r, b in zip(rs, bs)])
        del rs
    del small
    torch.cuda.empty_cache()

    large = Model(LARGE)
    cl = large.run([full_seq(b) for b in calb], record=tuple(ll))
    Ys = {l: torch.cat([r["rec"][l][4:].float() for r in cl]) for l in ll}
    del cl
    maps, fitq = {}, {}
    for a, b_ in pairs:
        X, Y = Xs[a], Ys[b_]
        keep = (X.norm(dim=1) < 5 * X.norm(dim=1).median()) & (Y.norm(dim=1) < 5 * Y.norm(dim=1).median())
        X, Y = X[keep], Y[keep]
        n_tr = int(0.9 * len(X))
        M = fit_maps(X[:n_tr], Y[:n_tr], lam=1e-2)
        maps[(a, b_)] = M
        fitq[f"{a}:{b_}"] = dict(n=int(len(X)), dropped=int((~keep).sum()),
                                 **{f"r2_{k}": round(r2(M, X[n_tr:], Y[n_tr:], k), 3) for k in ("proc", "ridge", "rand")})
        print("map", a, b_, fitq[f"{a}:{b_}"], flush=True)
    del Xs, Ys
    torch.cuda.empty_cache()

    res = dict(pairs=[f"{a}:{b}" for a, b in pairs], fit=fitq, n=N, per_example={})
    for hop in (1, 2):
        D = data[hop]
        bs = D["bs"]
        full = large.run([full_seq(b) for b in bs])
        full1 = large.run([full_seq(build(e, hop, 1, tok)) for e in exs])
        rows = dict(small=D["s0"], small_order2=D["s1"], small_distractor=D["sdis"],
                    large=[correct(r, b) for r, b in zip(full, bs)],
                    large_order2=[correct(r, b) for r, b in zip(full1, bs)])
        rs = large.run([relay_seq(b, b["gold_plus"], tok) for b in bs])
        rows["noinject"] = [correct(r, b) for r, b in zip(rs, bs)]
        rows["large_distractor"] = [distracted(r, b) for r, b in zip(full, bs)]
        overlap = {}
        for a, b_ in pairs:
            M = maps[(a, b_)]
            # attention selection: sender's last-position attention, averaged over its layers up to a
            attn_sel = []
            for b, A in zip(bs, D["sattn"]):
                w = A[: a + 1].mean(0)[b["doc"]]
                top = torch.topk(w, len(b["gold_plus"])).indices.tolist()
                attn_sel.append(sorted(b["doc"][i] for i in top))
            overlap[f"{a}:{b_}"] = dict(
                oracle=round(sum(len(set(s) & set(b["oracle"])) / len(b["oracle"]) for s, b in zip(attn_sel, bs)) / len(bs), 3),
                gold_plus=round(sum(len(set(s) & set(b["gold_plus"])) / len(b["gold_plus"]) for s, b in zip(attn_sel, bs)) / len(bs), 3))
            doc_index = [{p: i for i, p in enumerate(b["doc"])} for b in bs]

            def states(i, sel, kind):
                X = D["srec"][i][a][[doc_index[i][p] for p in sel]]
                return apply_map(M, X, kind)

            def arm(sel_of, kind):
                return [relay_seq(b, sel_of(i, b), tok, vals=states(i, sel_of(i, b), kind)) for i, b in enumerate(bs)]

            arms = {
                "proc_all": arm(lambda i, b: b["doc"], "proc"),
                "proc_plus": arm(lambda i, b: b["gold_plus"], "proc"),
                "proc_oracle": arm(lambda i, b: b["oracle"], "proc"),
                "proc_attn": arm(lambda i, b: attn_sel[i], "proc"),
                "ridge_all": arm(lambda i, b: b["doc"], "ridge"),
                "ridge_plus": arm(lambda i, b: b["gold_plus"], "ridge"),
                "rand_plus": arm(lambda i, b: b["gold_plus"], "rand"),
            }
            sh = []
            for i, b in enumerate(bs):
                j = (i + 1) % N
                o = bs[j]["gold_plus"]
                shift = b["doc"][0] - bs[j]["doc"][0]
                sh.append(relay_seq(b, o, tok, vals=states(j, o, "proc"), sel_pos=[p + shift for p in o]))
            arms["shuf_plus"] = sh
            for name, seqs in arms.items():
                rs = large.run(seqs, inject_layer=b_)
                rows[f"{name}@{a}:{b_}"] = [correct(r, b) for r, b in zip(rs, bs)]
                rows[f"{name}_dis@{a}:{b_}"] = [distracted(r, b) for r, b in zip(rs, bs)]
            print(f"hop {hop} pair {a}:{b_}: " + "  ".join(f"{k.split('@')[0]} {acc(v)}" for k, v in rows.items()
                                                           if k.endswith(f"@{a}:{b_}")) +
                  f"  (attn overlap {overlap[f'{a}:{b_}']})", flush=True)
        res[f"hop{hop}"] = {k: acc(v) for k, v in rows.items()}
        res[f"attn_overlap_hop{hop}"] = overlap
        res["per_example"][f"hop{hop}"] = rows
        print(f"hop {hop}: small {acc(rows['small'])}, large {acc(rows['large'])}, noinject {acc(rows['noinject'])}",
              flush=True)
    save("cross.json", res)


def lens():
    """Logit lens of the 1.7B on its own last position: is the right city ahead of the lure at some layer,
    on the questions it gets wrong? Restricted to the six candidate cities, as everywhere else."""
    tok = AutoTokenizer.from_pretrained(LARGE)
    exs = dataset(3, int(os.environ.get("N", 300)), tok)       # the phase B examples, so D* is the same set
    m = Model(SMALL)
    norm, W = m.lm.model.norm, m.lm.lm_head.weight
    layers = tuple(range(m.n_layers))
    res = {}
    for hop in (1, 2):
        bs = [build(e, hop, 0, tok) for e in exs]
        rs = m.run([full_seq(b) for b in bs], record=layers)
        per = []
        for r, b in zip(rs, bs):
            row = []
            for l in layers:
                h = norm(r["rec"][l][-1:].to(W.dtype))[0].float()
                z = h @ W[b["cand"]].float().T
                row.append(int(z.argmax()))
            h = norm(r["rec"][layers[-1]][-1:].to(W.dtype))   # sanity: the last recorded input is not the output
            row.append(int(r["logits"].argmax()))
            per.append(dict(top=row, gold=b["gold"], lure=b["distractor"]))
        res[f"hop{hop}"] = per
        print(f"hop {hop}: final-output acc {acc([p['top'][-1] == p['gold'] for p in per])}", flush=True)
    save("lens.json", res)


def facts():
    """Phase C: one vector per fact. Self-relay 8B -> 8B over a layer sweep, and 1.7B -> 8B (receiver at layer 9),
    with the document read conditioned on the question (cond) and blind to it (blind)."""
    N, NCAL = int(os.environ.get("N", 300)), int(os.environ.get("NCAL", 200))
    s_layers = [int(x) for x in os.environ.get("S_LAYERS", "9,14,19,24").split(",")]
    r_layers = [int(x) for x in os.environ.get("R_LAYERS", "0,6,9,12,18").split(",")]
    RECV = int(os.environ.get("RECV", 9))
    sels = tuple(os.environ.get("SELS", "obj_last,obj_all").split(","))
    modes = dict(cond=False, blind=True)
    tok = AutoTokenizer.from_pretrained(LARGE)
    exs, cal = dataset(3, N, tok), dataset(4, NCAL, tok)
    calb = [build(e, h, 0, tok, blind=bl) for e in cal for h in (1, 2) for bl in (False, True)]

    small = Model(SMALL)
    cs = small.run([full_seq(b) for b in calb], record=tuple(s_layers))
    Xs = {l: torch.cat([r["rec"][l][4:].float() for r in cs]) for l in s_layers}
    del cs
    B, S = {}, {}
    for mode, bl in modes.items():
        for hop in (1, 2):
            bs = [build(e, hop, 0, tok, blind=bl) for e in exs]
            rs = small.run([full_seq(b) for b in bs], record=tuple(s_layers))
            B[mode, hop] = bs
            S[mode, hop] = dict(rec=[{l: r["rec"][l] for l in s_layers} for r in rs],
                                acc=[correct(r, b) for r, b in zip(rs, bs)])
            print(f"small {mode} hop {hop}: {acc(S[mode, hop]['acc'])}", flush=True)
    del small
    torch.cuda.empty_cache()

    large = Model(LARGE)
    cl = large.run([full_seq(b) for b in calb], record=(RECV,))
    Y = torch.cat([r["rec"][RECV][4:].float() for r in cl])
    del cl
    maps = {}
    for l in s_layers:
        X = Xs[l]
        keep = (X.norm(dim=1) < 5 * X.norm(dim=1).median()) & (Y.norm(dim=1) < 5 * Y.norm(dim=1).median())
        n_tr = int(0.9 * int(keep.sum()))
        Xk, Yk = X[keep], Y[keep]
        maps[l] = fit_maps(Xk[:n_tr], Yk[:n_tr], lam=1e-2)
        print(f"map {l}:{RECV} r2 ridge {r2(maps[l], Xk[n_tr:], Yk[n_tr:], 'ridge'):.3f} "
              f"proc {r2(maps[l], Xk[n_tr:], Yk[n_tr:], 'proc'):.3f}", flush=True)
    del Xs, Y
    torch.cuda.empty_cache()

    res = dict(n=N, r_layers=r_layers, s_layers=s_layers, recv=RECV, per_example={})
    for mode in modes:
        for hop in (1, 2):
            bs = B[mode, hop]
            key = f"{mode}_hop{hop}"
            full = large.run([full_seq(b) for b in bs], record=tuple(r_layers))
            rows = dict(small=S[mode, hop]["acc"], large=[correct(r, b) for r, b in zip(full, bs)])
            rs = large.run([relay_seq(b, b[sels[0]], tok) for b in bs])
            rows["noinject"] = [correct(r, b) for r, b in zip(rs, bs)]
            k_avg = {x: round(sum(len(b[x]) for b in bs) / len(bs), 1) for x in sels}
            for L in r_layers:
                for sel in sels:
                    rs = large.run([relay_seq(b, b[sel], tok, vals=f["rec"][L][b[sel]]) for b, f in zip(bs, full)],
                                   inject_layer=L)
                    rows[f"self_{sel}@{L}"] = [correct(r, b) for r, b in zip(rs, bs)]
                    rows[f"self_{sel}_dis@{L}"] = [distracted(r, b) for r, b in zip(rs, bs)]
                seqs = []
                for i, b in enumerate(bs):
                    j = (i + 1) % N
                    o = bs[j][sels[0]]
                    shift = b["doc"][0] - bs[j]["doc"][0]
                    seqs.append(relay_seq(b, o, tok, vals=full[j]["rec"][L][o], sel_pos=[p + shift for p in o]))
                rs = large.run(seqs, inject_layer=L)
                rows[f"self_shuf@{L}"] = [correct(r, b) for r, b in zip(rs, bs)]
                print(f"{key} self layer {L}: " + "  ".join(f"{k.split('@')[0]} {acc(v)}" for k, v in rows.items()
                                                           if k.endswith(f"@{L}") and k.startswith("self")), flush=True)
            del full
            srec = S[mode, hop]["rec"]
            for l in s_layers:
                M = maps[l]
                for sel, kind in [(x, "ridge") for x in sels] + [(sels[0], "proc")]:
                    seqs = [relay_seq(b, b[sel], tok, vals=apply_map(M, srec[i][l][b[sel]], kind))
                            for i, b in enumerate(bs)]
                    rs = large.run(seqs, inject_layer=RECV)
                    rows[f"{kind}_{sel}@{l}"] = [correct(r, b) for r, b in zip(rs, bs)]
                    rows[f"{kind}_{sel}_dis@{l}"] = [distracted(r, b) for r, b in zip(rs, bs)]
                seqs = []
                for i, b in enumerate(bs):
                    j = (i + 1) % N
                    o = bs[j][sels[0]]
                    shift = b["doc"][0] - bs[j]["doc"][0]
                    seqs.append(relay_seq(b, o, tok, vals=apply_map(M, srec[j][l][o], "ridge"),
                                          sel_pos=[p + shift for p in o]))
                rs = large.run(seqs, inject_layer=RECV)
                rows[f"ridge_shuf@{l}"] = [correct(r, b) for r, b in zip(rs, bs)]
                print(f"{key} cross {l}:{RECV}: " + "  ".join(f"{k.split('@')[0]} {acc(v)}" for k, v in rows.items()
                                                            if k.endswith(f"@{l}") and not k.startswith("self")),
                      flush=True)
            res[key] = {k: acc(v) for k, v in rows.items()}
            res[key]["k"] = k_avg
            res["per_example"][key] = rows
            print(f"{key}: small {acc(rows['small'])} large {acc(rows['large'])} noinject {acc(rows['noinject'])} "
                  f"k {k_avg} doc {sum(len(b['doc']) for b in bs) / len(bs):.0f}", flush=True)
    save(os.environ.get("TAG", "facts") + ".json", res)


if __name__ == "__main__":
    dict(pilot=pilot, check=check, self=self_relay, cross=cross, lens=lens, facts=facts,
         backpatch=lambda: __import__("backpatch").main(),
         depth=lambda: __import__("depth").main(),
         dca=lambda: __import__("dca").main(), hopping=lambda: __import__("hopping").main())[sys.argv[1]]()
