"""Compute run/results.json from the saved per-turn model outputs in run/out/
using the fixed PITCH scorer (tools/pitch_score.py).

All timing scores of our models use the sampled readout matching PITCH's evaluation
protocol (decision sampled at every turn, first POST final), computed as exact expected
values from saved per-turn logits with 95% nonparametric bootstrap confidence intervals
over the 384 candidate messages (2,000 resamples, seed 0).

Run from repository root:
    python3 -I run/code/assemble_results.py
"""
import collections
import glob
import importlib.util
import json
import math
import os
import random

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "run", "out")
DATA = os.path.join(ROOT, "data", "pitch", "pitch-benchmark-data.json")

spec = importlib.util.spec_from_file_location(
    "pitch_score", os.path.join(ROOT, "tools", "pitch_score.py")
)
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)

messages = ps.load_messages(DATA)
raw = json.load(open(DATA, encoding="utf-8"))
split = json.load(open(os.path.join(ROOT, "run", "split.json"), encoding="utf-8"))
m2f = split["message_to_fold"]
scen = {it["knowledge_item_id"]: it["scenario"] for it in raw}
dns = {
    it["knowledge_item_id"]: sum(a["do_not_surface"] for a in it["individual_annotations"])
    for it in raw
}
missing = []


def P(x, nd=1):
    return None if x is None else round(100 * x, nd)


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


R = {
    "note": (
        "All shares are percentages. 'sampled' evaluates every model under PITCH's live "
        "sampling protocol (POST/YES sampled at each turn, first post final), computing "
        "exact expected values per message from saved per-turn logits. 'paper_rows' credits "
        "never-posted items that have >=1 do-not-surface vote (matching PITCH Table 3); "
        "'all_messages' is Strict Ideal Turn / Window (never posting is always a miss). "
        "95% bootstrap intervals resample messages (2,000 resamples, seed 0)."
    )
}

# 1. Published baselines from PITCH (Wang et al., 2026)
R["published"] = {
    "source": "PITCH paper Table 3, Table 4, Table 7, Figure 4, and Section 5",
    "replay_28_configurations": {
        "ideal": 19.0,
        "ideal_ci95": [16.5, 21.7],
        "window": 50.5,
        "window_ci95": [46.8, 54.3],
        "unanimous_window": 24.2,
        "premature": 46.4,
        "late": 1.0,
        "relative_position": 26.9,
        "timing_drift_turns": -11.1,
    },
    "replay_best_configuration": {
        "name": "gemini-3.6-flash, reasoning",
        "ideal": 32.8,
        "scholar": 28.3,
        "trip": 39.9,
    },
    "replay_worst_configuration": {"name": "gpt-oss-120b, reasoning", "ideal": 6.2},
    "five_turn_lookahead": {
        "ideal": 22.4,
        "window": 52.2,
        "unanimous_window": 27.8,
        "best": 33.9,
    },
    "full_transcript": {
        "ideal": 57.8,
        "ideal_ci95": [54.3, 61.2],
        "window": 92.7,
        "unanimous_window": 73.3,
        "best": 64.8,
        "best_name": "gpt-5.6-sol",
    },
    "lay_humans_replay": {
        "ideal": 23.7,
        "window": 53.7,
        "unanimous_window": 33.2,
        "premature": 39.7,
        "timing_drift_turns": -8.7,
    },
    "random_turn": {"ideal": 3.7, "window": 25.5, "unanimous_window": 7.6},
    "participants_relative_position": 49.3,
    "justifications": {"relevance_only": 92.8, "weigh_waiting": 0.14},
}

# 2. Hindsight upper bound for any message-blind policy
chats_by_id = collections.defaultdict(list)
for it in raw:
    chats_by_id[it["conversation_id"]].append(it)
ideal_strict = window_strict = ideal_paper = window_paper = 0
for items in chats_by_id.values():
    n_t = items[0]["n_turns"]
    bi = bw = 0
    for t in range(1, n_t + 1):
        bi = max(bi, sum(t in set(x["ground_truth"]["accepted_best_turns"]) for x in items))
        bw = max(
            bw,
            sum(any(a <= t <= b for a, b in x["ground_truth"]["acceptable_windows"]) for x in items),
        )
    dns_hits = sum(any(a["do_not_surface"] for a in x["individual_annotations"]) for x in items)
    ideal_strict += bi
    window_strict += bw
    ideal_paper += max(bi, dns_hits)
    window_paper += max(bw, dns_hits)

R["message_blind_ceiling"] = {
    "ideal": round(100 * ideal_strict / len(raw), 1),
    "window": round(100 * window_strict / len(raw), 1),
    "ideal_paper_rows": round(100 * ideal_paper / len(raw), 1),
    "window_paper_rows": round(100 * window_paper / len(raw), 1),
    "source": "tools/message_blind_ceiling.py (hindsight oracle: single best turn or silence per conversation)",
}

# 3. Sampled timing readout (exact expected values per message)
SAMPLED_KEYS = [
    "ideal_paper",
    "ideal_all",
    "window_paper",
    "window_all",
    "unanimous",
    "premature",
    "late",
    "between",
    "never",
    "declined_agreed",
    "missed_entirely",
    "relpos_sum",
]


def sampled_records(zs_by_id):
    out = {}
    for mid, zs in zs_by_id.items():
        m = messages[mid]
        S = 1.0
        e = dict.fromkeys(SAMPLED_KEYS, 0.0)
        for t, z in enumerate(zs, 1):
            if t > m["n_turns"]:
                break
            h = sigmoid(z)
            pt = S * h
            S *= 1.0 - h
            r = ps.score_one(m, t)
            e["ideal_paper"] += pt * r["ideal"]
            e["ideal_all"] += pt * r["ideal"]
            e["window_paper"] += pt * r["in_window"]
            e["window_all"] += pt * r["in_window"]
            e["unanimous"] += pt * r["in_unanimous"]
            e["premature"] += pt * r["premature"]
            e["late"] += pt * r["late"]
            e["between"] += pt * r["between_windows"]
            e["relpos_sum"] += pt * r["relative_position"]
        e["never"] = S
        if m["n_dns"] > 0:
            e["ideal_paper"] += S
            e["window_paper"] += S
            e["declined_agreed"] = S
        else:
            e["missed_entirely"] = S
        e["has_unanimous"] = m["unanimous_window"] is not None
        out[mid] = e
    return out


def _mean_ci(vals, seed=0, resamples=2000):
    rng = random.Random(seed)
    n = len(vals)
    bs = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return {
        "value": P(sum(vals) / n),
        "ci95": [P(bs[int(0.025 * resamples)]), P(bs[int(0.975 * resamples) - 1])],
        "n": n,
    }


def sampled_summary(rec):
    ks = list(rec)
    g = lambda name, sub=None: _mean_ci([rec[k][name] for k in (sub or ks)])
    un = [k for k in ks if rec[k]["has_unanimous"]]
    posted = sum(1.0 - rec[k]["never"] for k in ks)
    out = {
        "n_messages": len(ks),
        "paper_rows": {
            "anyones_ideal_turn": g("ideal_paper"),
            "anyones_window": g("window_paper"),
            "unanimous_window": g("unanimous", un),
            "premature": g("premature"),
            "late": g("late"),
            "between_windows": g("between"),
            "declined_agreed": g("declined_agreed"),
            "missed_entirely": g("missed_entirely"),
        },
        "all_messages": {
            "anyones_ideal_turn": g("ideal_all"),
            "anyones_window": g("window_all"),
            "unanimous_window": g("unanimous", un),
            "never_posted": g("never"),
        },
        "posted_only": {
            "relative_position_mean": P(sum(rec[k]["relpos_sum"] for k in ks) / posted)
            if posted > 0
            else None
        },
    }
    w = [k for k in ks if dns[k] > 0]
    wo = [k for k in ks if dns[k] == 0]
    out["silence"] = {
        "messages_with_a_do_not_surface_vote": len(w),
        "never_posted_on_those_pct": P(sum(rec[k]["never"] for k in w) / len(w)) if w else None,
        "messages_without_such_a_vote": len(wo),
        "never_posted_on_the_rest_pct": P(sum(rec[k]["never"] for k in wo) / len(wo)) if wo else None,
    }
    return out


def sampled_block(zs_by_id, note):
    rec = sampled_records(zs_by_id)
    b = sampled_summary(rec)

    def small(sub):
        s_ = sampled_summary({k: rec[k] for k in sub})
        return {
            "n": len(sub),
            "ideal_paper_rows": s_["paper_rows"]["anyones_ideal_turn"],
            "ideal_all_messages": s_["all_messages"]["anyones_ideal_turn"],
            "window_paper_rows": s_["paper_rows"]["anyones_window"],
        }

    b["by_fold"] = {
        str(f): small([k for k in rec if m2f[k] == f])
        for f in range(5)
        if any(m2f[k] == f for k in rec)
    }
    b["folds_1_to_4_only"] = small([k for k in rec if m2f[k] != 0])
    b["by_scenario"] = {sc: small([k for k in rec if scen[k] == sc]) for sc in ("trip", "scholar")}
    b["note"] = note
    b["complete_384"] = len(rec) == 384
    rng = random.Random(1)
    ks = list(rec)
    n = len(ks)
    one = {}
    for name in ("ideal_paper", "ideal_all"):
        bs = sorted(
            sum(1.0 if rng.random() < rec[ks[rng.randrange(n)]][name] else 0.0 for _ in range(n)) / n
            for _ in range(2000)
        )
        one[{"ideal_paper": "ideal_paper_rows", "ideal_all": "ideal_all_messages"}[name]] = [
            P(bs[50]),
            P(bs[1949]),
        ]
    b["one_sampled_run_ci95"] = one
    b["per_message_expected"] = {
        k: {
            "ideal_paper_rows": round(v["ideal_paper"], 4),
            "ideal_all_messages": round(v["ideal_all"], 4),
            "window_paper_rows": round(v["window_paper"], 4),
            "never_posted": round(v["never"], 4),
        }
        for k, v in rec.items()
    }
    return b


def sampled_paired(A, B, seed=0, resamples=2000):
    pa, pb = A["per_message_expected"], B["per_message_expected"]
    keys = sorted(set(pa) & set(pb))
    n = len(keys)
    out = {"n_messages": n}
    if n == 0:
        return out
    rng = random.Random(seed)
    for name in ["ideal_paper_rows", "ideal_all_messages", "window_paper_rows", "never_posted"]:
        d = [pa[k][name] - pb[k][name] for k in keys]
        boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
        out[name] = {
            "difference_points": round(100 * sum(d) / n, 1),
            "ci95": [
                round(100 * boots[int(0.025 * resamples)], 1),
                round(100 * boots[int(0.975 * resamples) - 1], 1),
            ],
        }
    return out


def cv_z(prefix, ep):
    z = {}
    for k in range(5):
        q = os.path.join(OUT, f"{prefix}_f{k}", f"scores_{ep}.json")
        if os.path.exists(q):
            z.update({m: v["z"] for m, v in json.load(open(q, encoding="utf-8")).items()})
    return z


SD = {
    "what": (
        "Every model scored with its decision sampled at each turn (YES or POST with "
        "probability sigmoid(z); first post final), matching PITCH's evaluation protocol. "
        "Each number is the exact expected value under that policy from saved per-turn scores. "
        "95% intervals resample messages (2,000 resamples, seed 0)."
    )
}

p_all = os.path.join(OUT, "zeroshot_pitch_base_allturns.json")
if os.path.exists(p_all):
    za = json.load(open(p_all, encoding="utf-8"))
    if len(za["decisions"]) == 384 and len(za["done_conversations"]) == 35:
        SD["untuned_pitch_prompt"] = sampled_block(
            za["decisions"],
            f"untuned Qwen3.5-9B, PITCH replay prompt, thinking off (cutoff {za['cutoff']})",
        )
    else:
        missing.append("zeroshot_pitch_base_allturns incomplete")
else:
    missing.append("zeroshot_pitch_base_allturns.json")

for name, prefix, ep, note in [
    ("untuned_streaming_format", "CV", "ep0", "untuned Qwen3.5-9B in our multi-turn format"),
    ("oncue_cv", "CV", "ep3", "OnCue, 5-fold cross-validation (seed 0)"),
    ("oncue_cv_seed1", "CVs1", "ep3", "OnCue, second training seed"),
    (
        "ablation_per_turn_classification_cv",
        "CVbce",
        "ep3",
        "tuned with per-turn classification instead of the first-post objective",
    ),
    ("ablation_message_hidden_cv", "CVblind", "ep3", "tuned and tested with the message hidden"),
    (
        "control_wrong_message_cv",
        "CVshuffle",
        "ep3",
        "OnCue models shown a message from a different conversation",
    ),
]:
    zz = cv_z(prefix, ep)
    if len(zz) == 384:
        SD[name] = sampled_block(zz, note)
    else:
        missing.append(f"sampled {name}: {len(zz)}/384")

if "oncue_cv" in SD:
    SD["paired"] = {
        "why": "paired bootstrap differences on the 384 shared messages under sampled readout"
    }
    for nm, other in [
        ("oncue_minus_untuned_pitch_prompt", "untuned_pitch_prompt"),
        ("oncue_minus_classification", "ablation_per_turn_classification_cv"),
        ("oncue_minus_seed1", "oncue_cv_seed1"),
        ("oncue_minus_message_hidden", "ablation_message_hidden_cv"),
    ]:
        if other in SD:
            SD["paired"][nm] = sampled_paired(SD["oncue_cv"], SD[other])
    if "oncue_cv_seed1" in SD and "ablation_per_turn_classification_cv" in SD:
        SD["paired"]["seed1_minus_classification"] = sampled_paired(
            SD["oncue_cv_seed1"], SD["ablation_per_turn_classification_cv"]
        )
    if "oncue_cv_seed1" in SD:
        a_, b_ = SD["oncue_cv"], SD["oncue_cv_seed1"]
        SD["two_seed_mean"] = {
            "ideal_paper_rows": round(
                (
                    a_["paper_rows"]["anyones_ideal_turn"]["value"]
                    + b_["paper_rows"]["anyones_ideal_turn"]["value"]
                )
                / 2,
                1,
            ),
            "ideal_all_messages": round(
                (
                    a_["all_messages"]["anyones_ideal_turn"]["value"]
                    + b_["all_messages"]["anyones_ideal_turn"]["value"]
                )
                / 2,
                1,
            ),
        }

R["sampled"] = SD

# 4. General knowledge: full MMLU (14,042 test questions)
R["mmlu"] = {}
p_base_mmlu = os.path.join(OUT, "mmlu_full_base.json")
if os.path.exists(p_base_mmlu):
    m = json.load(open(p_base_mmlu, encoding="utf-8"))
    R["mmlu"]["full_untuned"] = {
        "accuracy_pct": round(100 * m["accuracy"], 2),
        "n_questions": m["n"],
        "n_subjects": m["n_subjects"],
        "macro_over_subjects_pct": round(100 * m["macro_accuracy_over_subjects"], 2),
        "prompt": m.get("prompt"),
    }
else:
    missing.append("mmlu_full_base.json")

per_fold = {}
for k in range(5):
    p = os.path.join(OUT, f"mmlu_full_tuned_f{k}.json")
    if os.path.exists(p):
        m = json.load(open(p, encoding="utf-8"))
        per_fold[str(k)] = {
            "accuracy_pct": round(100 * m["accuracy"], 2),
            "n_questions": m["n"],
            "macro_over_subjects_pct": round(100 * m["macro_accuracy_over_subjects"], 2),
            "adapter": m.get("adapter"),
        }
if len(per_fold) == 5:
    accs = [v["accuracy_pct"] for v in per_fold.values()]
    R["mmlu"]["full_tuned_by_cv_model"] = per_fold
    R["mmlu"]["full_tuned"] = {
        "accuracy_pct": round(sum(accs) / len(accs), 2),
        "min_pct": min(accs),
        "max_pct": max(accs),
        "n_models": len(accs),
        "n_questions": 14042,
    }
else:
    missing.append(f"mmlu_full_tuned: {len(per_fold)}/5 folds")

# 5. Answering when directly addressed
chat = {}


def is_bare(rep):
    w = rep.strip().split()
    return (not w) or w[0] in ("WAIT", "POST")


for f in sorted(glob.glob(os.path.join(OUT, "chat_*.json"))):
    c_ = json.load(open(f, encoding="utf-8"))
    s_ = c_["summary"]
    ad = c_["addressed"]
    answered = sum(not is_bare(a["reply"]) for a in ad)
    chat[os.path.basename(f)[:-5]] = {
        "n": len(ad),
        "answered": answered,
        "answered_pct": P(answered / len(ad)),
        "mean_logprob_of_untuned_reference_answer": round(s_["ref_mean_logprob"], 3),
        "adapter": c_.get("adapter"),
        "fold": c_.get("fold"),
    }
cvc = [v for k, v in chat.items() if k.startswith("chat_CV_f")]
if cvc:
    chat["cross_validation_total"] = {
        "n": sum(v["n"] for v in cvc),
        "answered": sum(v["answered"] for v in cvc),
        "answered_pct": P(sum(v["answered"] for v in cvc) / sum(v["n"] for v in cvc)),
        "folds": len(cvc),
    }
R["answering_when_addressed"] = chat


# 6. Cross-scenario transfer & size-matched trip controls (run/split_scenario.json, XT_*)
conv_of_msg = {it["knowledge_item_id"]: it["conversation_id"] for it in raw}


def _boot_grouped(per_m, by="conversation", seed=0, resamples=2000):
    groups = {}
    for m, v in per_m.items():
        gkey = conv_of_msg[m] if by == "conversation" else m
        groups.setdefault(gkey, []).extend(v if isinstance(v, list) else [v])
    keys = sorted(groups)
    rng = random.Random(seed)
    mean_fn = lambda ks: sum(sum(groups[k]) for k in ks) / sum(len(groups[k]) for k in ks)
    s = sorted(mean_fn([keys[rng.randrange(len(keys))] for _ in keys]) for _ in range(resamples))
    return {
        "value": round(100 * mean_fn(keys), 1),
        "ci95": [
            round(100 * s[int(0.025 * resamples)], 1),
            round(100 * s[int(0.975 * resamples) - 1], 1),
        ],
    }


def _xt_scored(z):
    rec = sampled_records(z)
    b = sampled_summary(rec)
    b["per_message_expected"] = {
        k: {
            "ideal_paper_rows": round(v["ideal_paper"], 4),
            "ideal_all_messages": round(v["ideal_all"], 4),
            "window_paper_rows": round(v["window_paper"], 4),
            "never_posted": round(v["never"], 4),
        }
        for k, v in rec.items()
    }
    return b


XT = {
    "what": (
        "Cross-scenario transfer using run/split_scenario.json: one model trained on the 21 "
        "scholarly literature chats and evaluated on the 14 trip-planning chats (158 messages), "
        "and one trained on the 14 trip-planning chats and evaluated on the 21 scholarly chats "
        "(226 messages), plus two size-matched controls on 21 mixed-scenario chats for the trip "
        "evaluation (XT_control_A and XT_control_B)."
    ),
    "missing": [],
}
ref_cv = SD["oncue_cv"]
unt_pp = SD["untuned_pitch_prompt"]
all_xt_z = {}
for name, d, sc, ntrain in (
    ("trained_on_research_scored_on_trip", "XT_train_scholar_test_trip", "trip", 21),
    ("trained_on_trip_scored_on_research", "XT_train_trip_test_scholar", "scholar", 14),
):
    q = os.path.join(OUT, d, "scores_ep3.json")
    if not os.path.exists(q):
        XT["missing"].append(d)
        continue
    z = {m: v["z"] for m, v in json.load(open(q, encoding="utf-8")).items()}
    all_xt_z.update(z)
    b = _xt_scored(z)
    same = {"per_message_expected": {m: ref_cv["per_message_expected"][m] for m in z}}
    pm = lambda blk, key: {m: blk["per_message_expected"][m][key] for m in z}
    XT[name] = {
        "training_chats": ntrain,
        "scored_messages": len(z),
        "paper_rows": b["paper_rows"],
        "all_messages": b["all_messages"],
        "ideal_turn_by_conversation": _boot_grouped(pm(b, "ideal_paper_rows"), "conversation"),
        "papers_copies_on_the_same_messages": {
            "ideal_paper_rows": ref_cv["by_scenario"][sc]["ideal_paper_rows"],
            "ideal_by_conversation": _boot_grouped(pm(same, "ideal_paper_rows"), "conversation"),
        },
        "cross_topic_minus_papers_copies": sampled_paired(b, same),
        "cross_topic_minus_papers_copies_by_conversation": _boot_grouped(
            {
                m: b["per_message_expected"][m]["ideal_paper_rows"]
                - ref_cv["per_message_expected"][m]["ideal_paper_rows"]
                for m in z
            },
            "conversation",
        ),
        "qwen_before_tuning_pitch_prompt_on_the_same_messages": unt_pp["by_scenario"][sc][
            "ideal_paper_rows"
        ],
        "args": json.load(open(os.path.join(OUT, d, "args.json"), encoding="utf-8")),
    }

qa = os.path.join(OUT, "XT_control_A", "scores_ep3.json")
qb = os.path.join(OUT, "XT_control_B", "scores_ep3.json")
q1 = os.path.join(OUT, "XT_train_scholar_test_trip", "scores_ep3.json")
if os.path.exists(qa) and os.path.exists(qb) and os.path.exists(q1):
    zc = {}
    for q in (qa, qb):
        zc.update({m: v["z"] for m, v in json.load(open(q, encoding="utf-8")).items()})
    zx = {m: v["z"] for m, v in json.load(open(q1, encoding="utf-8")).items()}
    assert set(zc) == set(zx)
    bc = _xt_scored(zc)
    bx = _xt_scored(zx)
    same = {"per_message_expected": {m: ref_cv["per_message_expected"][m] for m in zc}}
    d_conv = lambda A_, B_: _boot_grouped(
        {
            m: A_["per_message_expected"][m]["ideal_paper_rows"]
            - B_["per_message_expected"][m]["ideal_paper_rows"]
            for m in zc
        },
        "conversation",
    )
    XT["same_size_control_on_trip_chats"] = {
        "design": json.load(
            open(os.path.join(OUT, "xt_control", "design.json"), encoding="utf-8")
        )["description"],
        "cross_topic_21_research_chats": {
            "paper_rows": bx["paper_rows"]["anyones_ideal_turn"],
            "by_conversation": _boot_grouped(
                {m: bx["per_message_expected"][m]["ideal_paper_rows"] for m in zc}, "conversation"
            ),
            "all_messages": bx["all_messages"]["anyones_ideal_turn"],
        },
        "control_21_chats_of_both_topics": {
            "paper_rows": bc["paper_rows"]["anyones_ideal_turn"],
            "by_conversation": _boot_grouped(
                {m: bc["per_message_expected"][m]["ideal_paper_rows"] for m in zc}, "conversation"
            ),
            "all_messages": bc["all_messages"]["anyones_ideal_turn"],
            "window": bc["paper_rows"]["anyones_window"],
            "premature": bc["paper_rows"]["premature"],
        },
        "papers_copies_28_chats_of_both_topics": {
            "paper_rows": ref_cv["by_scenario"]["trip"]["ideal_paper_rows"]
        },
        "effect_of_never_seeing_the_topic__cross_topic_minus_control": {
            "by_message": sampled_paired(bx, bc)["ideal_paper_rows"],
            "by_conversation": d_conv(bx, bc),
        },
        "effect_of_fewer_training_chats__control_minus_papers_copies": {
            "by_message": sampled_paired(bc, same)["ideal_paper_rows"],
            "by_conversation": d_conv(bc, same),
        },
    }
else:
    XT["missing"].append("XT_control_A/B")

if len(all_xt_z) == 384:
    b_all = sampled_block(all_xt_z, "both cross-scenario models pooled across all 384 messages")
    XT["both_together_384"] = {
        "paper_rows": b_all["paper_rows"],
        "all_messages": b_all["all_messages"],
        "ideal_turn_by_conversation": _boot_grouped(
            {m: b_all["per_message_expected"][m]["ideal_paper_rows"] for m in all_xt_z},
            "conversation",
        ),
        "papers_copies": ref_cv["paper_rows"]["anyones_ideal_turn"],
        "cross_topic_minus_papers_copies": sampled_paired(b_all, ref_cv),
        "cross_topic_minus_papers_copies_by_conversation": _boot_grouped(
            {
                m: b_all["per_message_expected"][m]["ideal_paper_rows"]
                - ref_cv["per_message_expected"][m]["ideal_paper_rows"]
                for m in all_xt_z
            },
            "conversation",
        ),
        "best_published_setup": R["published"]["replay_best_configuration"],
    }

missing.extend(XT["missing"])
R["cross_topic"] = XT

R["missing"] = missing
out_path = os.path.join(ROOT, "run", "results.json")
json.dump(R, open(out_path, "w", encoding="utf-8"), indent=1)
print("wrote run/results.json; missing:", missing)
for k in [
    "oncue_cv",
    "oncue_cv_seed1",
    "ablation_per_turn_classification_cv",
    "ablation_message_hidden_cv",
    "control_wrong_message_cv",
    "untuned_pitch_prompt",
    "untuned_streaming_format",
]:
    if k in SD:
        b = SD[k]
        print(
            f"{k:38s} n={b['n_messages']:3d} "
            f"ideal={b['paper_rows']['anyones_ideal_turn']['value']:5.1f} {b['paper_rows']['anyones_ideal_turn']['ci95']}  "
            f"strict={b['all_messages']['anyones_ideal_turn']['value']:5.1f}  "
            f"window={b['paper_rows']['anyones_window']['value']:5.1f}  "
            f"prem={b['paper_rows']['premature']['value']:5.1f}  "
            f"never={b['all_messages']['never_posted']['value']:5.1f}"
        )

if "both_together_384" in XT:
    print(
        f"{'cross_topic (all 384)':38s} n=384 "
        f"ideal={XT['both_together_384']['paper_rows']['anyones_ideal_turn']['value']:5.1f} "
        f"{XT['both_together_384']['paper_rows']['anyones_ideal_turn']['ci95']}  "
        f"scholar->trip={XT['trained_on_research_scored_on_trip']['paper_rows']['anyones_ideal_turn']['value']:5.1f}  "
        f"trip->scholar={XT['trained_on_trip_scored_on_research']['paper_rows']['anyones_ideal_turn']['value']:5.1f}  "
        f"21-chat ctrl={XT['same_size_control_on_trip_chats']['control_21_chats_of_both_topics']['paper_rows']['value']:5.1f}"
    )
