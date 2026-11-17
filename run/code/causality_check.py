"""Exact check that a decision slot cannot see later turns: keep the sequence length fixed,
replace every token after turn K with random tokens, and compare the logits at slots 1..K."""
import torch, sys, random
sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0])
from oncue_common import *
tok, model = load_model(sys.argv[1], device_map={"": 0}); model.eval()
items = load_items(sys.argv[2]); fmt = Formatter(tok)
rng = random.Random(0)
worst = 0.0
for it in [items[5], items[100], items[300]]:
    ids, slots = fmt.build(it)
    K = len(slots) // 3
    cut = slots[K - 1] + 1
    ids2 = ids[:cut] + [rng.randrange(1000, 200000) for _ in ids[cut:]]
    with torch.no_grad():
        a, _ = slot_logits(model, torch.tensor([ids], device='cuda'), slots[:K], [fmt.WAIT, fmt.POST])
        b, _ = slot_logits(model, torch.tensor([ids2], device='cuda'), slots[:K], [fmt.WAIT, fmt.POST])
    d = (a - b).abs().max().item(); worst = max(worst, d)
    print(f"message {it['knowledge_item_id'][:8]}: {len(ids)} tokens, {len(slots)} turns, tokens after turn {K} randomised; max |logit change| at slots 1..{K} = {d}")
print("CAUSALITY", "EXACT" if worst == 0 else f"NOT EXACT ({worst})")
