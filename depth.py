"""Phase E: depth meter. 1-, 2- and 3-hop questions on the same documents (four relations, answers are
countries), and the injection-layer sweep of phase A (`all_doc` self-relay) for Qwen3-8B-Base and Qwen3-1.7B-Base.

    python depth.py            # -> res/depth.json

See NOTES.md, phase E, for the pre-registered readings.
"""
import os
import random
import time

import torch
from transformers import AutoTokenizer

from relay import LARGE, SMALL, Model, acc, correct, distracted, full_seq, relay_seq, save, unique, word, ONSETS

N = int(os.environ.get("N", 300))
LAYERS = {LARGE: [0, 6, 9, 12, 15, 18, 21, 24, 27], SMALL: [0, 5, 7, 9, 12, 14, 16, 19, 21],
          "Qwen/Qwen3-0.6B-Base": [0, 5, 7, 9, 12, 14, 16, 19, 21, 24],
          "Qwen/Qwen3-4B-Base": [0, 6, 9, 12, 15, 18, 21, 24, 27, 30],
          "Qwen/Qwen3-14B-Base": [0, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33]}
MODELS = os.environ.get("MODELS", f"{SMALL},{LARGE}").split(",")
SUFFIX = ["Holdings", "Systems", "Labs", "Group", "Works", "Partners", "Industries", "Logistics"]
COUNTRY_END = ["ia", "land", "stan", "ora", "eth", "mar"]
TEMPL = {
    "works": ["{p} works for {c}.", "{p} is employed by {c}.", "{p} has a job at {c}."],
    "hq": ["{c} is headquartered in {x}.", "{c} has its headquarters in {x}.", "The headquarters of {c} are in {x}."],
    "loc": ["{x} is located in {y}.", "{x} is a city in {y}.", "{x} lies in {y}."],
    "born": ["{p} was born in {x}.", "{p} grew up in {x}.", "{p} is a native of {x}."],
}
QUESTION = {1: "In which country is {x}?",
            2: "In which country is the headquarters of {c}?",
            3: "In which country is the headquarters of the company that {p} works for?"}
CUE = {1: "Answer: {x} is in",
       2: "Answer: The headquarters of {c} are in",
       3: "Answer: The headquarters of the company that {p} works for are in"}
HEAD = "Read the facts below, then answer the question.\nQuestion: {q}\n\nFacts:\n"
TAIL = "\n\nQuestion: {q}\n{cue}"


def make(rng, tok, n=6):
    used = set()
    people = unique(rng, lambda: word(rng, 2) + " " + word(rng, rng.choice([1, 2])), n, used)
    companies = unique(rng, lambda: word(rng, 2) + " " + rng.choice(SUFFIX), n, used)
    cities = unique(rng, lambda: word(rng, rng.choice([2, 3])), n, used)
    while True:  # countries: distinct first tokens, that is how answers are scored
        countries = unique(rng, lambda: word(rng, rng.choice([1, 2])) + rng.choice(COUNTRY_END), n, set(used))
        cand = [tok(" " + c, add_special_tokens=False)["input_ids"][0] for c in countries]
        if len(set(cand)) == n:
            break
    emp, hq, loc = rng.sample(range(n), n), rng.sample(range(n), n), rng.sample(range(n), n)
    t = rng.randrange(n)
    gold = loc[hq[emp[t]]]
    born = [rng.choice([x for x in range(n) if loc[x] != loc[hq[emp[i]]]]) for i in range(n)]
    facts = []
    for i in range(n):
        facts.append(dict(kind="works", key=i, text=rng.choice(TEMPL["works"]).format(p=people[i], c=companies[emp[i]])))
        facts.append(dict(kind="born", key=i, text=rng.choice(TEMPL["born"]).format(p=people[i], x=cities[born[i]])))
    for j in range(n):
        facts.append(dict(kind="hq", key=j, text=rng.choice(TEMPL["hq"]).format(c=companies[j], x=cities[hq[j]])))
    for x in range(n):
        facts.append(dict(kind="loc", key=x, text=rng.choice(TEMPL["loc"]).format(x=cities[x], y=countries[loc[x]])))
    order = rng.sample(range(len(facts)), len(facts))
    return dict(people=people, companies=companies, cities=cities, countries=countries, emp=emp, hq=hq, loc=loc,
                born=born, facts=facts, order=order, target=t, gold=gold, lure=loc[born[t]], cand=cand)


HEAD_BLIND = "Read the facts below, then answer the question.\n\nFacts:\n"


def build(ex, hop, tok, blind=False):
    t = ex["target"]
    c, x = ex["emp"][t], ex["hq"][ex["emp"][t]]
    q = QUESTION[hop].format(p=ex["people"][t], c=ex["companies"][c], x=ex["cities"][x])
    cue = CUE[hop].format(p=ex["people"][t], c=ex["companies"][c], x=ex["cities"][x])
    head = HEAD_BLIND if blind else HEAD.format(q=q)
    lines = [ex["facts"][i] for i in ex["order"]]
    text = head + "\n".join(f["text"] for f in lines) + TAIL.format(q=q, cue=cue)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    doc_end = len(head) + sum(len(f["text"]) + 1 for f in lines) - 1
    doc = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if len(head) <= s < doc_end]
    # where the chain's lines sit in the document (line index), in chain order: works, hq, loc
    where = {(f["kind"], f["key"]): k for k, f in enumerate(lines)}
    chain = [("works", t), ("hq", c), ("loc", x)][3 - hop:]
    rows = [where[k] for k in chain]
    forward = int(all(a < b for a, b in zip(rows, rows[1:]))) if hop > 1 else 1
    return dict(ids=enc["input_ids"], doc=doc, cand=ex["cand"], gold=ex["gold"], distractor=ex["lure"],
                forward=forward, chain_rows=rows)


def main():
    tok = AutoTokenizer.from_pretrained(LARGE)
    rng = random.Random(7)
    exs = [make(rng, tok) for _ in range(N)]
    print("example 3-hop prompt:\n" + tok.decode(build(exs[0], 3, tok)["ids"]), flush=True)
    out = dict(n=N, layers={k.split("/")[-1]: v for k, v in LAYERS.items() if k in MODELS},
               forward={h: [build(e, h, tok)["forward"] for e in exs] for h in (2, 3)})
    for name in MODELS:
        m = Model(name)
        short = name.split("/")[-1]
        out[short] = {}
        for hop in (1, 2, 3):
            t0 = time.time()
            bs = [build(e, hop, tok) for e in exs]
            layers = LAYERS[name]
            full = m.run([full_seq(b) for b in bs], record=tuple(layers))
            rows = dict(full=[correct(r, b) for r, b in zip(full, bs)],
                        full_lure=[distracted(r, b) for r, b in zip(full, bs)],
                        full_pred=[int(r["logits"].argmax()) for r in full])
            for L in layers:
                rs = m.run([relay_seq(b, b["doc"], tok, vals=f["rec"][L][b["doc"]]) for b, f in zip(bs, full)],
                           inject_layer=L)
                rows[f"all@{L}"] = [correct(r, b) for r, b in zip(rs, bs)]
                rows[f"lure@{L}"] = [distracted(r, b) for r, b in zip(rs, bs)]
                rows[f"pred@{L}"] = [int(r["logits"].argmax()) for r in rs]
            out[short][f"hop{hop}"] = rows
            print(f"{short} hop {hop}: full {acc(rows['full'])} (lure {acc(rows['full_lure'])})  " +
                  "  ".join(f"{L}:{acc(rows[f'all@{L}'])}" for L in layers) + f"  ({time.time() - t0:.0f} s)", flush=True)
            del full
            torch.cuda.empty_cache()
        del m
        torch.cuda.empty_cache()
    save(os.environ.get("TAG", "depth") + ".json", out)


if __name__ == "__main__":
    main()
