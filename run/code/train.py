"""Fine-tune Qwen3.5-9B (LoRA) to time a held message, and score the held-out group.

Usage (on a GPU machine):
  python train.py --model DIR --data pitch-benchmark-data.json --split split.json \
      --fold 0 --loss fp --out out/NAME

Trains on every conversation NOT in group --fold, then writes for each held-out message the
per-turn decision logit z_t = logit(POST) - logit(WAIT) (out/NAME/scores_ep{E}.json).
Aggregating expected timing metrics across folds is done by assemble_results.py with tools/pitch_score.py.
"""
import argparse, json, os, sys, time, random, math
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oncue_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--split", required=True)
ap.add_argument("--fold", type=int, default=0, help="held-out group; -1 trains on everything")
ap.add_argument("--out", required=True)
ap.add_argument("--loss", default="fp", choices=["fp", "bce", "fp+bce"])
ap.add_argument("--omega", type=float, default=0.0, help="reward for a post inside a window but not on an ideal turn")
ap.add_argument("--r_never", type=float, default=0.0, help="reward for never posting = this times the share of participants who voted do-not-surface")
ap.add_argument("--pos_weight", type=float, default=1.0)
ap.add_argument("--bce_weight", type=float, default=1.0)
ap.add_argument("--mass_weight", type=float, default=0.2)
ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--epochs", type=float, default=3)
ap.add_argument("--accum", type=int, default=8); ap.add_argument("--warmup", type=float, default=0.1)
ap.add_argument("--r", type=int, default=16); ap.add_argument("--alpha", type=int, default=32); ap.add_argument("--dropout", type=float, default=0.05)
ap.add_argument("--targets", default="attn+mlp", choices=["attn", "attn+mlp"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--blind", action="store_true", help="hide the held message (message-hidden ablation)")
ap.add_argument("--max_len", type=int, default=7000, help="training sequences are cut to this many tokens")
ap.add_argument("--chat_mix", default=None, help="jsonl of {'ids': [...], 'labels': [...]} chat examples mixed into training")
ap.add_argument("--chat_weight", type=float, default=1.0)
ap.add_argument("--chat_n", type=int, default=0)
ap.add_argument("--eval_epochs", default="all")
ap.add_argument("--save_adapter", action="store_true")
ap.add_argument("--limit_train", type=int, default=0)
ap.add_argument("--four_bit", action="store_true")
ap.add_argument("--device_map", default="0")
ap.add_argument("--tiny_mmlu", action="store_true", help="score tinyMMLU with the tuned weights active, after training")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(args.seed); random.seed(args.seed)

items = load_items(args.data)
split = json.load(open(args.split))
c2f = split["conversation_to_fold"]
train_items = [it for it in items if c2f[it["conversation_id"]] != args.fold]
test_items = [it for it in items if c2f[it["conversation_id"]] == args.fold]
if args.limit_train: train_items = train_items[: args.limit_train]
print(f"train messages {len(train_items)}  held-out messages {len(test_items)}", flush=True)

dm = "auto" if args.device_map == "auto" else {"": int(args.device_map)}
tok, model = load_model(args.model, device_map=dm, four_bit=args.four_bit)
fmt = Formatter(tok, blind=args.blind)
from peft import LoraConfig, get_peft_model
names = "q_proj|k_proj|v_proj|o_proj|in_proj_qkv|out_proj"
if args.targets == "attn+mlp": names += "|gate_proj|up_proj|down_proj"
cfg = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none",
                 target_modules=rf".*language_model.*\.({names})")
model = get_peft_model(model, cfg)
model.print_trainable_parameters()
lang, lm_head = text_backbone(model)
lang.gradient_checkpointing_enable() if hasattr(lang, "gradient_checkpointing_enable") else None
dev = next(lang.parameters()).device
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))

chat = []
if args.chat_mix:
    # "a participant speaks to the assistant" examples, only from training conversations
    first_item = {}
    for it in train_items: first_item.setdefault(it["conversation_id"], []).append(it)
    rngc = random.Random(args.seed + 99)
    for l in open(args.chat_mix):
        e = json.loads(l)
        if e["conversation_id"] not in first_item: continue
        it = rngc.choice(first_item[e["conversation_id"]])
        ids, _ = fmt.build(it, max_turn=e["k"])
        ids = ids + fmt.turn_ids({"turn_number": e["k"] + 1, "speaker": e["speaker"], "text": e["question"]})
        ans = fmt.enc(e["answer"] + "<|im_end|>")
        chat.append({"ids": ids + ans, "labels": [-100] * len(ids) + ans})
    if args.chat_n: chat = chat[: args.chat_n]
    print("chat examples", len(chat), flush=True)

n_seq = len(train_items) + len(chat)
total_steps = math.ceil(n_seq * args.epochs / args.accum)
def lr_at(step):
    w = max(1, int(args.warmup * total_steps))
    if step < w: return args.lr * (step + 1) / w
    p = (step - w) / max(1, total_steps - w)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

sel_tokens = [fmt.WAIT, fmt.POST]


def forward_slots(ids, slots, grad):
    x = torch.tensor([ids], device=dev)
    emb = lang.get_input_embeddings()(x)
    if grad: emb.requires_grad_(True)
    out = lang(inputs_embeds=emb, use_cache=False)
    h = out.last_hidden_state[0, slots, :].float()
    logits = torch.nn.functional.linear(h, lm_head.weight.float())
    logp = torch.log_softmax(logits, -1)
    z = logits[:, fmt.POST] - logits[:, fmt.WAIT]
    mass = torch.logsumexp(logp[:, sel_tokens], -1)
    return z, mass


def timing_loss(it):
    ids, slots = fmt.build(it)
    if len(ids) > args.max_len:  # cut the tail of very long chats (training only)
        keep = sum(1 for s in slots if s < args.max_len - 4)
        ids, slots = fmt.build(it, max_turn=keep)
    T = len(slots)
    z, mass = forward_slots(ids, slots, True)
    r = torch.tensor(turn_targets(it, args.omega)[:T], device=z.device)
    loss = 0.0
    if "fp" in args.loss:
        rn = args.r_never * it["n_dns"] / it["n_ann"]  # share of participants who voted do-not-surface
        loss = loss - first_post_loglik(z, r, rn)
    if "bce" in args.loss:
        y = (r >= 1.0).float()
        w = torch.where(y > 0, torch.tensor(args.pos_weight, device=z.device), torch.tensor(1.0, device=z.device))
        b = torch.nn.functional.binary_cross_entropy_with_logits(z, y, weight=w, reduction="sum") / w.sum()
        loss = loss + args.bce_weight * b * (10.0 if args.loss == "bce" else 1.0)
    loss = loss - args.mass_weight * mass.mean()
    return loss


def chat_loss(ex):
    x = torch.tensor([ex["ids"]], device=dev)
    emb = lang.get_input_embeddings()(x); emb.requires_grad_(True)
    out = lang(inputs_embeds=emb, use_cache=False)
    lab = torch.tensor(ex["labels"], device=dev)
    pos = (lab[1:] >= 0).nonzero().squeeze(-1)  # predict token i+1 from position i
    h = out.last_hidden_state[0, pos, :].float()
    logits = torch.nn.functional.linear(h, lm_head.weight.float())
    return args.chat_weight * torch.nn.functional.cross_entropy(logits, lab[1:][pos])


@torch.no_grad()
def evaluate(tag):
    model.eval()
    res = {}
    t0 = time.time()
    for it in test_items:
        ids, slots = fmt.build(it)
        z, mass = forward_slots(ids, slots, False)
        res[it["knowledge_item_id"]] = {"z": [round(v, 4) for v in z.tolist()], "mass": round(mass.exp().mean().item(), 4)}
    json.dump(res, open(os.path.join(args.out, f"scores_{tag}.json"), "w"))
    # quick soft metric: expected hit of the sampling policy
    eh = []
    for it in test_items:
        z = torch.tensor(res[it["knowledge_item_id"]]["z"])
        r = torch.tensor(turn_targets(it, 0.0))
        eh.append(first_post_loglik(z, r, 0.0, eps=1e-12).exp().item())
    print(f"[eval {tag}] {len(test_items)} msgs in {time.time()-t0:.0f}s  soft expected ideal-turn hit {sum(eh)/max(1,len(eh)):.4f}", flush=True)
    model.train()


json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)
if test_items and args.eval_epochs in ("all", "first_last"):
    evaluate("ep0")
model.train()
step = 0; seen = 0; t0 = time.time(); run_loss = 0.0; n_loss = 0
n_ep = math.ceil(args.epochs)
for ep in range(n_ep):
    order = [("t", it) for it in train_items] + [("c", ex) for ex in chat]
    random.Random(args.seed * 1000 + ep).shuffle(order)
    if ep + 1 > args.epochs:  # fractional last epoch
        order = order[: int(len(order) * (args.epochs - ep))]
    for kind, obj in order:
        try:
            loss = timing_loss(obj) if kind == "t" else chat_loss(obj)
            (loss / args.accum).backward()
            run_loss += loss.item(); n_loss += 1
        except torch.cuda.OutOfMemoryError:
            print("OOM on one sequence, skipped", flush=True)
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); continue
        seen += 1
        if seen % args.accum == 0:
            for g in opt.param_groups: g["lr"] = lr_at(step)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 5 == 0:
                print(f"ep {ep+1} step {step}/{total_steps} loss {run_loss/max(1,n_loss):.4f} lr {lr_at(step):.2e} "
                      f"{(time.time()-t0)/seen:.2f}s/seq mem {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
                run_loss = 0.0; n_loss = 0
    if test_items and (args.eval_epochs == "all" or ep + 1 == n_ep):
        evaluate(f"ep{ep+1}")
if args.tiny_mmlu:
    import mmlu
    model.eval()
    r = mmlu.run_mmlu(model, tok, mmlu.load_questions("tiny"), batch_tokens=1)
    json.dump(r, open(os.path.join(args.out, "tiny_mmlu_tuned.json"), "w"), indent=1)
    print(f"[tinyMMLU tuned weights active] accuracy {r['accuracy']:.3f}", flush=True)
if args.save_adapter:
    model.save_pretrained(os.path.join(args.out, "adapter"))
json.dump({"train_seconds": time.time() - t0, "steps": step, "sequences": seen}, open(os.path.join(args.out, "done.json"), "w"))
print("DONE", time.time() - t0, flush=True)
