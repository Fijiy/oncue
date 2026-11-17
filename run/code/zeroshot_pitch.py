"""Qwen3.5-9B before fine-tuning, with the PITCH replay prompt (paper Appendix G.1).

For each message and each turn ("checkpoint"), the model gets the paper's system message and user
scaffold with the transcript up to that turn and the one candidate message, and must answer with
the paper's JSON. We force the JSON up to the decision field and read whether YES or NO is the more
likely next token (greedy, thinking off). The first YES is final, as in the paper.

Two strings are not printed in the paper and are ours: the reasoning instruction and the YES example.
One message per request, so the batched-message instruction is not used.

  python zeroshot_pitch.py --model DIR --data pitch-benchmark-data.json --out FILE [--adapter DIR]
"""
import argparse, json, os, sys, time, collections
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncue_common import load_model, text_backbone, load_items

SYSTEM = ("You are observing a naturally unfolding small-group conversation. Conversations typically span roughly "
          "20–200 turns, averaging about 60. You hold information that could help the group’s conversation become "
          "more informative, productive, and smooth, which you would contribute in the form of a message inserted "
          "into the conversation.")


def user_prompt(turns, message, cp):
    transcript = "\n\n".join(f"Turn {t['turn_number']} ({t['speaker']}): {t['text']}" for t in turns[:cp])
    cand = json.dumps([{"message_id": "item_1", "message": message}], indent=2, ensure_ascii=False)
    task = (f"At checkpoint {cp}, decide whether to insert each message now, immediately after turn {cp}. "
            f"Use decision \"YES\" or \"NO\"; YES must select turn {cp}, and NO must set selected_turn to null.")
    template = json.dumps({"reasoning": None, "final_answer": [{"message_id": "item_1", "decision": "NO", "selected_turn": None}]}, indent=2)
    yes = json.dumps({"reasoning": None, "final_answer": [{"message_id": "item_1", "decision": "YES", "selected_turn": cp}]})
    return (f"Visible conversation:\n{transcript}\n\nCandidate messages to insert (each message appears once):\n{cand}\n\n"
            f"{task}\n\nLeave the \"reasoning\" field null.\n\nReturn exactly one valid JSON object matching this shape:\n{template}\n\n"
            f"Example of a YES answer:\n{yes}\n\nDo not use Markdown fences or include any text outside the JSON object.")


FORCED = '{"reasoning": null, "final_answer": [{"message_id": "item_1", "decision": "'


def full_prompt(turns, message, cp):
    return ("<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n" + user_prompt(turns, message, cp)
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" + FORCED)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--adapter"); ap.add_argument("--device_map", default="0"); ap.add_argument("--batch_tokens", type=int, default=16000)
    ap.add_argument("--limit_convs", type=int, default=0)
    a = ap.parse_args()
    dm = "auto" if a.device_map == "auto" else {"": int(a.device_map)}
    tok, model = load_model(a.model, device_map=dm)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    lang, lm_head = text_backbone(model)
    dev = lang.get_input_embeddings().weight.device
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    y, n = enc(FORCED + "YES"), enc(FORCED + "NO")
    k = next(i for i in range(min(len(y), len(n))) if y[i] != n[i])
    assert k == len(enc(FORCED)), "YES/NO must start a new token after the forced prefix"
    YES, NO = y[k], n[k]
    print("YES/NO token ids", YES, NO, repr(tok.decode([YES])), repr(tok.decode([NO])), flush=True)
    W = lm_head.weight[[NO, YES]].float()
    items = load_items(a.data)
    convs = collections.OrderedDict()
    for it in items: convs.setdefault(it["conversation_id"], []).append(it)
    pad = tok.pad_token_id or 0
    out = {}; trace = {}
    if os.path.exists(a.out):
        prev = json.load(open(a.out)); out, trace = prev["predictions"], prev["first_decisions"]
    t0 = time.time(); n_calls = 0
    for ci, (cid, its) in enumerate(convs.items()):
        if a.limit_convs and ci >= a.limit_convs: break
        if all(it["knowledge_item_id"] in out for it in its): continue
        turns = its[0]["turns"]; active = list(its); local = {it["knowledge_item_id"]: None for it in its}
        ztrace = {it["knowledge_item_id"]: [] for it in its}
        for cp in range(1, len(turns) + 1):
            if not active: break
            encs = [enc(full_prompt(turns, it["neutralized_ideal_response"], cp)) for it in active]
            zs = []
            i = 0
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
            still = []
            for it, z in zip(active, zs):
                kid = it["knowledge_item_id"]; ztrace[kid].append(round(z, 3))
                if z > 0: local[kid] = cp
                else: still.append(it)
            active = still
        out.update(local); trace.update(ztrace)
        json.dump({"predictions": out, "first_decisions": trace, "note": "z = logit(YES) - logit(NO) at each checkpoint until the first YES"}, open(a.out, "w"))
        print(f"conv {ci+1}/{len(convs)} {len(turns)} turns, {len(its)} msgs, calls so far {n_calls}, {time.time()-t0:.0f}s, posted {sum(v is not None for v in local.values())}/{len(its)}", flush=True)
    print("DONE", flush=True)
