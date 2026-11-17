"""Score a saved adapter on a held-out group, optionally as a control with the wrong message.

--shuffle: each held-out message keeps its conversation and its participants' labels, but the model
is shown a held message taken from a DIFFERENT conversation (seeded). If the model really uses the
message, its score must fall to about the level of a message-blind model.

  python eval_adapter.py --model DIR --data D.json --split split.json --fold K --adapter DIR --out FILE [--shuffle]
"""
import argparse, json, os, sys, random, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncue_common import *
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--split", required=True)
ap.add_argument("--fold", type=int, required=True); ap.add_argument("--adapter"); ap.add_argument("--out", required=True)
ap.add_argument("--shuffle", action="store_true"); ap.add_argument("--blind", action="store_true"); ap.add_argument("--device_map", default="0"); ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
dm = "auto" if a.device_map == "auto" else {"": int(a.device_map)}
tok, model = load_model(a.model, device_map=dm)
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()
fmt = Formatter(tok, blind=a.blind)
items = load_items(a.data); c2f = json.load(open(a.split))["conversation_to_fold"]
test = [it for it in items if c2f[it["conversation_id"]] == a.fold]
rng = random.Random(a.seed)
lang, lm_head = text_backbone(model); dev = lang.get_input_embeddings().weight.device
res = {}; t0 = time.time()
for it in test:
    msg = it["neutralized_ideal_response"]
    if a.shuffle:
        other = rng.choice([o for o in items if o["conversation_id"] != it["conversation_id"]])
        msg = other["neutralized_ideal_response"]
    view = dict(it); view["neutralized_ideal_response"] = msg
    ids, slots = fmt.build(view)
    with torch.no_grad():
        h = lang(input_ids=torch.tensor([ids], device=dev), use_cache=False).last_hidden_state[0, slots].float()
        lg = torch.nn.functional.linear(h, lm_head.weight[[fmt.WAIT, fmt.POST]].float())
    res[it["knowledge_item_id"]] = {"z": [round(v, 4) for v in (lg[:, 1] - lg[:, 0]).tolist()]}
json.dump(res, open(a.out, "w"))
print(f"scored {len(res)} messages in {time.time()-t0:.0f}s -> {a.out}", flush=True)
