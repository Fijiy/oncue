"""Build "a participant speaks to the assistant" examples from the PITCH chats, with the UNTUNED
Qwen3.5-9B writing both the question and the reference answer (self-distillation, no outside data,
no API). Used (a) mixed into training so the tuned model keeps answering when addressed, and
(b) on held-out conversations, to test that it does.

  python build_chat_mix.py --model DIR --data pitch-benchmark-data.json --out chat_mix.jsonl --per_conv 6
"""
import argparse, json, os, sys, random, time, collections
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncue_common import load_model, load_items

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--per_conv", type=int, default=6); ap.add_argument("--device_map", default="0"); ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
dm = "auto" if a.device_map == "auto" else {"": int(a.device_map)}
tok, model = load_model(a.model, device_map=dm); model.eval()
items = load_items(a.data)
convs = collections.OrderedDict()
for it in items: convs.setdefault(it["conversation_id"], it)
rng = random.Random(a.seed)


@torch.no_grad()
def gen(system, user, max_new):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    x = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    y = model.generate(**x, max_new_tokens=max_new, do_sample=False)
    return tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()


KINDS = ["a fact relevant to what the group is discussing", "the meaning of a term that came up", "a quick calculation or estimate",
         "a recommendation", "a general-knowledge question unrelated to the chat"]
done = set()
if os.path.exists(a.out):
    for l in open(a.out): done.add(json.loads(l)["conversation_id"])
f = open(a.out, "a"); t0 = time.time(); n = 0
for cid, it in convs.items():
    if cid in done: continue
    turns = it["turns"]; T = len(turns)
    ks = sorted(rng.sample(range(3, min(T, 90)), min(a.per_conv, min(T, 90) - 3)))
    speakers = sorted({t["speaker"] for t in turns})
    for k in ks:
        ctx = "\n".join(f"{t['speaker']}: {t['text']}" for t in turns[max(0, k - 12):k])
        sp = rng.choice(speakers); kind = rng.choice(KINDS)
        q = gen("You write realistic group-chat messages.",
                f"Here is part of a group chat:\n\n{ctx}\n\nWrite one short message in which {sp} asks the group's AI assistant a direct "
                f"question: {kind}. The message must start with \"@assistant\". Output only the message.", 60)
        q = q.split("\n")[0].strip().strip('"')
        if not q.lower().startswith("@assistant"): q = "@assistant " + q
        ans = gen("You are a helpful AI assistant taking part in a small-group chat. A participant has just asked you a question directly. "
                  "Answer it as a helpful assistant would, concisely (at most 80 words), in plain text.",
                  f"Recent chat:\n\n{ctx}\n\n{sp}: {q}", 150)
        f.write(json.dumps({"conversation_id": cid, "k": k, "speaker": sp, "question": q, "answer": ans, "kind": kind}) + "\n"); f.flush(); n += 1
    print(f"{cid[:8]} done, {n} examples, {time.time()-t0:.0f}s", flush=True)
print("DONE")
