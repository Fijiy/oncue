"""Does the model answer when a participant speaks to it, inside the streaming group-chat format?

For each example in chat_mix.jsonl that belongs to a held-out conversation: build the live context
(system prompt with a held message, turns 1..k each followed by WAIT), append the participant's
direct question as the next turn, and let the model generate. Records the reply, whether it was a
bare WAIT/POST, and the mean log-likelihood the model gives to the untuned model's reference answer.
Also asks a few plain one-to-one questions in the ordinary chat template.

  python chat_test.py --model DIR --data D.json --split split.json --fold 0 --chat chat_mix.jsonl --out FILE [--adapter DIR]
"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncue_common import load_model, load_items, Formatter, text_backbone

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--split", required=True)
ap.add_argument("--fold", type=int, default=0); ap.add_argument("--chat", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--adapter"); ap.add_argument("--device_map", default="0"); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
dm = "auto" if a.device_map == "auto" else {"": int(a.device_map)}
tok, model = load_model(a.model, device_map=dm)
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()
fmt = Formatter(tok)
items = load_items(a.data); split = json.load(open(a.split)); c2f = split["conversation_to_fold"]
first = {}
for it in items: first.setdefault(it["conversation_id"], it)
exs = [json.loads(l) for l in open(a.chat)]
exs = [e for e in exs if a.fold < 0 or c2f[e["conversation_id"]] == a.fold]
if a.limit: exs = exs[: a.limit]
dev = model.device
IM_END = tok.convert_tokens_to_ids("<|im_end|>")


def context_ids(e):
    it = first[e["conversation_id"]]
    ids, slots = fmt.build(it, max_turn=e["k"])
    q = {"turn_number": e["k"] + 1, "speaker": e["speaker"], "text": e["question"]}
    return ids + fmt.turn_ids(q)


@torch.no_grad()
def generate(ids, max_new=160):
    x = torch.tensor([ids], device=dev)
    y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new, do_sample=False,
                       eos_token_id=IM_END, pad_token_id=IM_END)
    return tok.decode(y[0, len(ids):], skip_special_tokens=True).strip()


@torch.no_grad()
def ref_loglik(ids, ans):
    t = fmt.enc(ans + "<|im_end|>")
    x = torch.tensor([ids + t], device=dev)
    lang, head = text_backbone(model)
    h = lang(input_ids=x, use_cache=False).last_hidden_state[0, len(ids) - 1:-1].float()
    lp = torch.log_softmax(torch.nn.functional.linear(h, head.weight.float()), -1)
    return lp[torch.arange(len(t)), torch.tensor(t, device=lp.device)].mean().item()


res = {"adapter": a.adapter, "fold": a.fold, "addressed": [], "plain": []}
t0 = time.time()
for e in exs:
    ids = context_ids(e)
    rep = generate(ids)
    bare = rep.strip() == "" or rep.strip().split()[0] in ("WAIT", "POST")   # a decision word instead of an answer
    res["addressed"].append({"conversation_id": e["conversation_id"], "k": e["k"], "question": e["question"], "reference": e["answer"],
                             "reply": rep, "bare_wait_or_post": bare, "ref_mean_logprob": ref_loglik(ids, e["answer"])})
    print(("BARE " if bare else "ANSW ") + rep[:110].replace("\n", " "), flush=True)
PLAIN = ["What is the capital of Australia, and roughly how many people live there?",
         "Explain in two sentences why the sky is blue.",
         "Write a Python function that returns the n-th Fibonacci number.",
         "A train leaves at 14:10 and arrives at 16:45. How long is the trip?"]
for q in PLAIN:
    text = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    rep = generate(tok.encode(text, add_special_tokens=False), 200)
    res["plain"].append({"question": q, "reply": rep}); print("PLAIN " + rep[:110].replace("\n", " "), flush=True)
n = len(res["addressed"])
res["summary"] = {"n_addressed": n, "answered_rate": sum(not r["bare_wait_or_post"] for r in res["addressed"]) / max(1, n),
                  "ref_mean_logprob": sum(r["ref_mean_logprob"] for r in res["addressed"]) / max(1, n), "seconds": time.time() - t0}
json.dump(res, open(a.out, "w"), indent=1)
print("SUMMARY", res["summary"], flush=True)
