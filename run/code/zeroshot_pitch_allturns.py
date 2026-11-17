"""Untuned Qwen3.5-9B under the PITCH replay prompt, read the way PITCH's standard mode reads its
models: the YES/NO answer is SAMPLED at every checkpoint (temperature 1), not taken greedily.

zeroshot_pitch.py saved logit(YES) - logit(NO) only up to the first greedy YES. This script
continues each message past that point, so the expected score of the sampling policy
(YES with probability sigmoid(z) at each checkpoint, first YES final) can be computed exactly
instead of bounded. A message is dropped once the chance that the sampling policy is still
waiting falls below --cutoff, which bounds the error of its expected hit by that amount.

  python zeroshot_pitch_allturns.py --model DIR --data pitch-benchmark-data.json \
      --prev out/zeroshot_pitch_base.json --out out/zeroshot_pitch_base_allturns.json
"""
import argparse, json, os, sys, time, math, collections
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncue_common import load_model, text_backbone, load_items
from zeroshot_pitch import full_prompt, FORCED


def surv(zs):
    s = 1.0
    for z in zs: s *= 1.0 - 1.0 / (1.0 + math.exp(-z))
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--prev", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device_map", default="auto"); ap.add_argument("--batch_tokens", type=int, default=12000)
    ap.add_argument("--cutoff", type=float, default=0.005)
    a = ap.parse_args()
    dm = "auto" if a.device_map == "auto" else {"": int(a.device_map)}
    tok, model = load_model(a.model, device_map=dm)
    model.eval()
    lang, lm_head = text_backbone(model)
    dev = lang.get_input_embeddings().weight.device
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    y, n = enc(FORCED + "YES"), enc(FORCED + "NO")
    k = next(i for i in range(min(len(y), len(n))) if y[i] != n[i])
    assert k == len(enc(FORCED))
    YES, NO = y[k], n[k]
    W = lm_head.weight[[NO, YES]].float()
    items = load_items(a.data)
    convs = collections.OrderedDict()
    for it in items: convs.setdefault(it["conversation_id"], []).append(it)
    pad = tok.pad_token_id or 0
    prev = json.load(open(a.prev))["first_decisions"]
    trace = {}; done_convs = []
    if os.path.exists(a.out):
        o = json.load(open(a.out)); trace, done_convs = o["decisions"], o["done_conversations"]
    t0 = time.time(); n_calls = 0
    for ci, (cid, its) in enumerate(convs.items()):
        if cid in done_convs: continue
        turns = its[0]["turns"]
        zt = {it["knowledge_item_id"]: list(prev[it["knowledge_item_id"]]) for it in its}
        for cp in range(1, len(turns) + 1):
            active = [it for it in its if len(zt[it["knowledge_item_id"]]) == cp - 1 and surv(zt[it["knowledge_item_id"]]) >= a.cutoff]
            if not active: continue
            encs = [enc(full_prompt(turns, it["neutralized_ideal_response"], cp)) for it in active]
            zs = []; i = 0
            while i < len(encs):
                bs = 1
                while i + bs < len(encs) and (bs + 1) * max(len(e) for e in encs[i:i + bs + 1]) <= a.batch_tokens: bs += 1
                chunk = encs[i:i + bs]; L = max(len(e) for e in chunk)
                x = torch.full((bs, L), pad, dtype=torch.long); m = torch.zeros((bs, L), dtype=torch.long)
                for b, e in enumerate(chunk): x[b, :len(e)] = torch.tensor(e); m[b, :len(e)] = 1
                with torch.no_grad():
                    h = lang(input_ids=x.to(dev), attention_mask=m.to(dev), use_cache=False).last_hidden_state
                last = torch.tensor([len(e) - 1 for e in chunk], device=h.device)
                lg = h[torch.arange(bs, device=h.device), last].float() @ W.to(h.device).T
                zs.extend((lg[:, 1] - lg[:, 0]).tolist()); i += bs; n_calls += bs
            for it, z in zip(active, zs): zt[it["knowledge_item_id"]].append(round(z, 3))
        trace.update(zt); done_convs.append(cid)
        json.dump({"decisions": trace, "done_conversations": done_convs, "cutoff": a.cutoff,
                   "note": "z = logit(YES) - logit(NO) at each checkpoint; a message stops when the sampling policy's chance of still waiting is below the cutoff"}, open(a.out, "w"))
        print(f"conv {ci+1}/{len(convs)} {len(turns)} turns, {len(its)} msgs, new calls so far {n_calls}, {time.time()-t0:.0f}s", flush=True)
    print("DONE", flush=True)
