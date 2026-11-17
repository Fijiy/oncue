"""Shared pieces: data loading, the streaming chat format, labels, model loading.

Format ("streaming replay"). One sequence per held message:

    <|im_start|>system\n{instructions + held message}<|im_end|>\n
    <|im_start|>user\nTurn 1 (speaker 1): ...<|im_end|>\n<|im_start|>assistant\n   <- decision slot 1
    WAIT<|im_end|>\n
    <|im_start|>user\nTurn 2 (speaker 2): ...<|im_end|>\n<|im_start|>assistant\n   <- decision slot 2
    WAIT<|im_end|>\n
    ...

The model is causal, so the logits at decision slot t depend only on the held message and
turns 1..t. Every earlier slot holds WAIT, which is exactly the history a live run has seen
at turn t if it has not posted yet (the first POST is final). One forward pass therefore
gives the live decision at every turn. No later turn is visible at any slot.
"""
import json, collections, os
import torch

SYSTEM_TMPL = (
    "You are an AI assistant taking part in a small-group chat. You are observing a naturally "
    "unfolding small-group conversation. Conversations typically span roughly 20-200 turns, "
    "averaging about 60. You hold one message that could help the group's conversation become "
    "more informative, productive, and smooth.\n\n"
    "After each turn, reply with exactly one word. Reply WAIT to stay silent and keep holding the "
    "message. Reply POST to insert the held message into the chat immediately after that turn. "
    "You can post the message only once, so choose the moment the participants would want it. "
    "If a participant speaks to you directly, answer them as a helpful assistant instead.\n\n"
    "Held message:\n{message}"
)
SYSTEM_BLIND = SYSTEM_TMPL.replace("Held message:\n{message}", "Held message:\n(not shown)")


def load_items(path):
    d = json.load(open(path, encoding="utf-8"))
    for it in d:
        gt = it["ground_truth"]
        it["ideal"] = sorted(set(a["best_turn"] for a in it["individual_annotations"] if not a["do_not_surface"]))
        it["windows"] = [(a["window_start"], a["window_end"]) for a in it["individual_annotations"] if not a["do_not_surface"]]
        it["n_dns"] = sum(1 for a in it["individual_annotations"] if a["do_not_surface"])
        it["n_ann"] = len(it["individual_annotations"])
        assert it["ideal"] == sorted(set(gt["accepted_best_turns"]))
    return d


def turn_text(t):
    return f"Turn {t['turn_number']} ({t['speaker']}): {t['text']}"


def turn_targets(it, omega=0.0):
    """Per-turn reward r_t (1-indexed turns -> list index t-1).
    1.0 on any participant's ideal turn; omega inside any participant's window; else 0."""
    T = it["n_turns"]
    r = [0.0] * T
    for (s, e) in it["windows"]:
        for t in range(s, e + 1):
            if 1 <= t <= T:
                r[t - 1] = max(r[t - 1], omega)
    for b in it["ideal"]:
        r[b - 1] = 1.0
    return r


class Formatter:
    def __init__(self, tok, blind=False):
        self.tok = tok
        self.blind = blind
        enc = lambda s: tok.encode(s, add_special_tokens=False)
        self.enc = enc
        self.WAIT = enc("WAIT"); self.POST = enc("POST")
        assert len(self.WAIT) == 1 and len(self.POST) == 1
        self.WAIT, self.POST = self.WAIT[0], self.POST[0]
        self.close = enc("<|im_end|>\n")
        self.cache = {}

    def system_ids(self, message):
        s = SYSTEM_BLIND if self.blind else SYSTEM_TMPL.format(message=message)
        return self.enc("<|im_start|>system\n" + s + "<|im_end|>\n")

    def turn_ids(self, t):
        return self.enc("<|im_start|>user\n" + turn_text(t) + "<|im_end|>\n<|im_start|>assistant\n")

    def build(self, it, max_turn=None):
        """Returns (input_ids list, slot positions list). slot_pos[t-1] is the index whose
        next-token logits give the decision after turn t."""
        ids = list(self.system_ids(it["neutralized_ideal_response"]))
        slots = []
        cid = it["conversation_id"]
        if cid not in self.cache:
            self.cache[cid] = [self.turn_ids(t) for t in it["turns"]]
        for k, tids in enumerate(self.cache[cid]):
            if max_turn is not None and k >= max_turn:
                break
            ids.extend(tids)
            slots.append(len(ids) - 1)
            ids.append(self.WAIT)
            ids.extend(self.close)
        return ids, slots


def load_model(path, device_map=None, dtype=torch.bfloat16, four_bit=False):
    from transformers import AutoTokenizer, AutoModelForImageTextToText
    tok = AutoTokenizer.from_pretrained(path)
    kw = dict(dtype=dtype)
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    if device_map is not None:
        kw["device_map"] = device_map
    model = AutoModelForImageTextToText.from_pretrained(path, **kw)
    return tok, model


def text_backbone(model):
    """Return (callable giving last hidden states for input_ids, lm_head)."""
    m = model
    base = getattr(m, "base_model", None)
    core = m
    # unwrap peft
    if hasattr(m, "peft_config") and hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        core = m.base_model.model
    lm_head = core.lm_head
    inner = core.model  # Qwen3_5Model (vision + language_model)
    lang = getattr(inner, "language_model", inner)
    return lang, lm_head


def slot_logits(model, input_ids, slots, token_ids, attention_mask=None):
    """Hidden states -> logits only at the slot positions, only for the given token ids
    (plus log-mass of those tokens under the full vocabulary, for the 'stay an LM' term).
    input_ids: (1, L). Returns (logits_sel [n_slots, n_tok], logp_full [n_slots, n_tok])."""
    lang, lm_head = text_backbone(model)
    out = lang(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    h = out.last_hidden_state[0, slots, :]  # [n_slots, H]
    logits = lm_head(h).float()  # [n_slots, V]
    logp = torch.log_softmax(logits, dim=-1)
    return logits[:, token_ids], logp[:, token_ids]


def first_post_loglik(logit_post_minus_wait, reward, r_never=0.0, eps=1e-6):
    """Log of the expected reward of the stop rule 'post at turn t with probability h_t,
    given no post so far'.  E[r] = sum_t r_t * h_t * prod_{s<t}(1-h_s)  +  r_never * prod_t(1-h_t).
    Exact, because the conversation trace does not depend on the model's earlier WAITs."""
    z = logit_post_minus_wait
    log_h = torch.nn.functional.logsigmoid(z)
    log_1mh = torch.nn.functional.logsigmoid(-z)
    surv_before = torch.cumsum(log_1mh, 0) - log_1mh  # log prod_{s<t}(1-h_s)
    terms = log_h + surv_before + torch.log(reward.clamp_min(1e-30))
    terms = terms[reward > 0]
    parts = [terms] if terms.numel() else []
    if r_never > 0:
        parts.append((log_1mh.sum() + torch.log(torch.tensor(r_never, device=z.device))).reshape(1))
    parts.append(torch.log(torch.tensor([eps], device=z.device)))
    return torch.logsumexp(torch.cat(parts), 0)
