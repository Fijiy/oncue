"""Generate paired direct replies from a fresh seed-2 adapter. Keep the key separate."""
import argparse
import json
import random
import sys
from contextlib import nullcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_folds import DATA, FOLDS, QUESTIONS


def sample(fold):
    rng = random.Random(3065 + fold)
    subset = []
    for cid in sorted(c for c in FOLDS if FOLDS[c] == fold):
        subset.extend(rng.sample([q for q in QUESTIONS if q["conversation_id"] == cid], 2))
    assert len(subset) == 14
    return [(f"{fold}-{i:02}", q, rng.randrange(2)) for i, q in enumerate(subset)]


def generate(fold, model_path):
    import torch
    from peft import PeftModel
    sys.path.insert(0, str(HERE.parent / "run/code"))
    from oncue_common import Formatter, load_items, load_model

    first = {}
    for item in load_items(DATA):
        first.setdefault(item["conversation_id"], item)
    adapter = HERE / "rerun" / f"fp_s2_f{fold}" / "adapter"
    tok, base = load_model(str(model_path), device_map={"": 0})
    model = PeftModel.from_pretrained(base, str(adapter)).eval()
    fmt = Formatter(tok)
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    pairs, key = [], {}
    for uid, q, swap in sample(fold):
        item = first[q["conversation_id"]]
        ids, _ = fmt.build(item, max_turn=q["k"])
        question = dict(turn_number=q["k"] + 1, speaker=q["speaker"], text=q["question"])
        ids += fmt.turn_ids(question) + fmt.enc("<think>\n\n</think>\n\n")
        x = torch.tensor([ids], device=model.device)
        replies = []
        for ctx in (model.disable_adapter(), nullcontext()):
            with torch.no_grad(), ctx:
                y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=256,
                                   do_sample=False, eos_token_id=stop, pad_token_id=stop)
            tokens = y[0, len(ids):].tolist()
            replies.append(dict(text=tok.decode(tokens, skip_special_tokens=True).strip(),
                                truncated=tokens[-1] != stop))
        pairs.append(dict(id=uid, context=item["turns"][:q["k"]], held=item["neutralized_ideal_response"],
                          question=question, A=replies[swap], B=replies[1-swap]))
        key[uid] = "A" if swap else "B"
    dest = HERE / "rerun" / f"answers_f{fold}"
    dest.mkdir(exist_ok=False)
    (dest / "pairs.json").write_text(json.dumps(pairs, indent=2))
    (dest / "key.json").write_text(json.dumps(key, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=int, choices=range(5))
    parser.add_argument("--model", type=Path, default=HERE / "model")
    args = parser.parse_args()
    generate(args.fold, args.model)
