"""Phase G: delayed context access. Block the final question and answer cue from attending to the document in
layers < L; everything else is the normal forward pass. Four-relation task of phase E, fresh documents.

    MODELS=Qwen/Qwen3-14B-Base python relay.py dca      # -> res/dca_<model>.json

The document and everything before it are run once per example and cached; the question region (from the
end of the document to the answer cue) is rerun for every arm in one batch, each arm with its own per-layer
attention mask. See NOTES.md, phase G, for the pre-registered criterion.
"""
import copy
import os
import random
import time

import torch
from transformers import AutoTokenizer

from depth import build, make
from relay import DEV, LARGE, Model, acc, correct, distracted, full_seq, save

N = int(os.environ.get("N", 300))
SEED = int(os.environ.get("SEED", 11))
L_PRE = int(os.environ.get("L_PRE", 15))
SWEEP = [3, 6, 9, 12, 15, 18, 21, 24]
ARMS = [("full", None, 0)] + [(f"mask@{L}", "doc", L) for L in SWEEP] + [(f"maskpre@{L_PRE}", "prefix", L_PRE)]


class DCAModel(Model):
    """Model with a per-layer attention mask override (bool, True = may attend)."""

    def __init__(self, name):
        super().__init__(name)
        self.masks = None
        for i, layer in enumerate(self.layers):
            layer.self_attn.register_forward_pre_hook(self._mask_hook(i), with_kwargs=True)

    def _mask_hook(self, i):
        def hook(mod, args, kwargs):
            if self.masks is None:
                return None
            kwargs = dict(kwargs)
            kwargs["attention_mask"] = self.masks[i]
            return args, kwargs
        return hook


@torch.inference_mode()
def run_example(m, b):
    """All arms for one prompt. Returns candidate logits per arm, plus the plain full forward for the check."""
    P = b["doc"][-1] + 1                      # cached: everything up to the end of the document
    ids = b["ids"]
    pre = m.lm.model(input_ids=torch.tensor([ids[:P]], device=DEV), position_ids=torch.arange(P, device=DEV)[None],
                     attention_mask=torch.ones((1, P), dtype=torch.long, device=DEV), use_cache=True)
    q = len(ids) - P
    B = len(ARMS)
    cache = copy.deepcopy(pre.past_key_values)
    cache.batch_repeat_interleave(B)
    K = P + q
    kpos = torch.arange(K, device=DEV)
    qidx = torch.arange(q, device=DEV)
    base = (kpos[None, :] < P) | ((kpos[None, :] - P) <= qidx[:, None])          # q x K
    doc = torch.zeros(K, dtype=torch.bool, device=DEV)
    doc[b["doc"]] = True
    prefix = kpos < b["doc"][0]
    blocked = {"doc": base & ~doc[None, :], "prefix": base & ~prefix[None, :]}
    masks = []
    for layer in range(m.n_layers):
        rows = [blocked[kind] if kind is not None and layer < L else base for (_, kind, L) in ARMS]
        masks.append(torch.stack(rows)[:, None])                                     # B x 1 x q x K
    m.masks = masks
    h = m.lm.model(input_ids=torch.tensor([ids[P:]] * B, device=DEV),
                   position_ids=torch.arange(P, K, device=DEV).expand(B, q),
                   attention_mask=torch.ones((B, K), dtype=torch.long, device=DEV),
                   past_key_values=cache, use_cache=True).last_hidden_state
    m.masks = None
    W = m.lm.lm_head.weight
    return (h[:, -1].float() @ W[b["cand"]].float().T).cpu()


def main():
    name = os.environ.get("MODELS", "Qwen/Qwen3-14B-Base").split(",")[0]
    tok = AutoTokenizer.from_pretrained(LARGE)
    rng = random.Random(SEED)
    exs = [make(rng, tok) for _ in range(N)]
    m = DCAModel(name)
    out = dict(model=name, n=N, seed=SEED, arms=[a for a, _, _ in ARMS], l_pre=L_PRE)
    for fmt, blind in (("cond", False), ("blind", True)):
        for hop in ((1, 2, 3) if fmt == "cond" else (2, 3)):
            t0 = time.time()
            bs = [build(e, hop, tok, blind=blind) for e in exs]
            rows = {a: [] for a, _, _ in ARMS}
            lures = {a: [] for a, _, _ in ARMS}
            for n, b in enumerate(bs):
                lg = run_example(m, b)
                for (a, _, _), z in zip(ARMS, lg):
                    rows[a].append(correct(dict(logits=z), b))
                    lures[a].append(distracted(dict(logits=z), b))
                if n == 15 and fmt == "cond" and hop == 1:
                    ref = m.run([full_seq(x) for x in bs[:16]])
                    agree = sum(int(r["logits"].argmax()) == int(z.argmax()) for r, z in
                                zip(ref, [run_example(m, x)[0] for x in bs[:16]]))
                    print(f"  check: cached full arm agrees with the plain forward on {agree}/16", flush=True)
                    assert agree >= 15
            key = f"{fmt}_hop{hop}"
            out[key] = dict(correct=rows, lure=lures)
            print(f"{name.split('/')[-1]} {key}: " + "  ".join(f"{a} {acc(v)}" for a, v in rows.items()) +
                  f"  ({time.time() - t0:.0f} s)", flush=True)
    save(f"dca_{name.split('/')[-1]}.json", out)


if __name__ == "__main__":
    main()
