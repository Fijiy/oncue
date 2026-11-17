"""MMLU (full, 14,042 test questions, 57 subjects) or tinyMMLU (100 questions), zero-shot.

Each question is one chat turn in the model's own chat template, thinking switched off. The answer
is the larger of the next-token logits for A, B, C, D. The same script scores the model before
tuning and with the tuned LoRA weights active (--adapter DIR).

  python mmlu.py --model DIR --which full|tiny --out FILE [--adapter DIR] [--device_map auto]
"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncue_common import load_model, text_backbone

LETTERS = ["A", "B", "C", "D"]


def load_questions(which):
    from datasets import load_dataset
    rows = []
    if which == "full":
        ds = load_dataset("cais/mmlu", "all", split="test")
        for r in ds:
            rows.append({"subject": r["subject"], "question": r["question"], "choices": list(r["choices"]), "answer": int(r["answer"])})
    else:
        ds = load_dataset("tinyBenchmarks/tinyMMLU", split="test")
        for r in ds:
            rows.append({"subject": r["subject"], "question": r["question"], "choices": list(r["choices"]), "answer": int(r["answer"])})
    return rows


def prompt(r):
    subj = r["subject"].replace("_", " ")
    q = (f"The following is a multiple choice question about {subj}.\n\n{r['question'].strip()}\n"
         + "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, r["choices"])) + "\n\nAnswer with the letter only.")
    return "<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


@torch.no_grad()
def run_mmlu(model, tok, rows, batch_tokens=12000, log=None):
    lang, lm_head = text_backbone(model)
    dev = lang.get_input_embeddings().weight.device
    letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in LETTERS]
    enc = [tok.encode(prompt(r), add_special_tokens=False) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(enc[i]))
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    preds = [None] * len(rows)
    i = 0; t0 = time.time()
    W = lm_head.weight[letter_ids].float()
    while i < len(order):
        L = len(enc[order[i]]); bs = 1
        while i + bs < len(order) and (bs + 1) * len(enc[order[i + bs]]) <= batch_tokens: bs += 1
        idx = order[i:i + bs]; maxL = max(len(enc[j]) for j in idx)
        x = torch.full((bs, maxL), pad, dtype=torch.long)
        m = torch.zeros((bs, maxL), dtype=torch.long)
        for b, j in enumerate(idx):
            x[b, :len(enc[j])] = torch.tensor(enc[j]); m[b, :len(enc[j])] = 1
        out = lang(input_ids=x.to(dev), attention_mask=m.to(dev), use_cache=False).last_hidden_state
        last = torch.tensor([len(enc[j]) - 1 for j in idx], device=out.device)
        h = out[torch.arange(bs, device=out.device), last].float()
        lg = h @ W.to(h.device).T
        for b, j in enumerate(idx): preds[j] = int(lg[b].argmax())
        i += bs
        if log and (i // bs) % 20 == 0: print(f"  mmlu {i}/{len(order)}  {time.time()-t0:.0f}s", flush=True)
    correct = [int(p == r["answer"]) for p, r in zip(preds, rows)]
    by = {}
    for c, r in zip(correct, rows): by.setdefault(r["subject"], []).append(c)
    return {"n": len(rows), "accuracy": sum(correct) / len(rows),
            "macro_accuracy_over_subjects": sum(sum(v) / len(v) for v in by.values()) / len(by),
            "n_subjects": len(by), "by_subject": {k: sum(v) / len(v) for k, v in sorted(by.items())},
            "seconds": time.time() - t0, "pred_counts": [preds.count(k) for k in range(4)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--which", default="full"); ap.add_argument("--out", required=True)
    ap.add_argument("--adapter"); ap.add_argument("--device_map", default="0"); ap.add_argument("--batch_tokens", type=int, default=12000)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    dm = "auto" if a.device_map == "auto" else {"": int(a.device_map)}
    tok, model = load_model(a.model, device_map=dm)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
        print("adapter loaded and active:", a.adapter, flush=True)
    model.eval()
    rows = load_questions(a.which)
    if a.limit: rows = rows[: a.limit]
    res = run_mmlu(model, tok, rows, a.batch_tokens, log=True)
    res.update({"which": a.which, "adapter": a.adapter, "model": a.model, "prompt": "zero-shot, chat template, thinking off, argmax over A/B/C/D"})
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"MMLU {a.which}: accuracy {res['accuracy']:.4f} on {res['n']} questions, {res['n_subjects']} subjects, {res['seconds']:.0f}s", flush=True)
