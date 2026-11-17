"""Independent re-implementation of the PITCH measures (arXiv 2610.25896).

Written from the paper text alone, before reading run/pitch_score.py, so that the two
can be compared. It reads individual_annotations only and never the ground_truth block,
so a fault in the aggregated ground_truth fields cannot hide here.

Run: python3 -I independent_score.py <pitch-benchmark-data.json> <human-baseline-data.csv>
Standard library only.

Definitions and the paper sentence each one rests on
----------------------------------------------------
turn number      "an ideal turn t_i, the best turn after which to insert the message"
                 (Section 2.2); "insert each message now, immediately after turn
                 {checkpoint}" (Appendix G.1). Labels and predictions share one numbering,
                 1..n_turns. No shift is applied anywhere.
placers P        "Let P be the participants who place the message." (Section 3)
B                "B = { t_i : i in P }", "the set of ideal turns they named" (Section 3)
W                "W = union over i in P of [s_i, e_i]", "the set of turns inside any of
                 their acceptable windows" (Section 3). Closed intervals.
ideal            "The predicted turn is some annotator's ideal turn."  -> turn in B
window           "The predicted turn falls inside some annotator's window." -> turn in W
unanimous        "The predicted turn falls inside every annotator's window. Defined on 296
                 of 384 messages; NA elsewhere." and "the 296 of 384 messages with a
                 non-empty intersection across participants" (Table 3 note).
                 Two readings of "every annotator" are computed, see unanimous_sets().
premature        "issued before any annotator's window has opened" (Section 5)
                 -> turn < min_i s_i
late             "issued after every window has closed" (Section 5) -> turn > max_i e_i
drift            "Signed turns from the nearest ideal turn (+ late, - early)." (Section 3)
                 -> turn - b, b the member of B closest to the turn. The paper gives no rule
                 for a turn exactly halfway between two ideal turns; both rules are computed.
never posting    "The model chooses when, if ever, to insert m" (Section 2.2). A prediction
                 of None is in no set: not ideal, not in a window, not premature, not late,
                 no drift. It is never counted as correct. Shares are given over all
                 predictions and over posted predictions; neither is dropped silently.
do-not-surface   "each annotator either names a placement or marks do-not-surface (DNS)"
                 (Section 3). A DNS annotator is outside P and adds nothing to B or W.

Added after reading Figure 4 of the paper (see figure4_geometry.py):
paper model rows Figure 4 splits never-posted predictions into "Declined (participant
                 agreed)" and "Missed Entirely", and the Table 3 model numbers equal
                 (hits + agreed declines) / all predictions. So paper_ideal and paper_window
                 below count a never-posted prediction as a hit when at least one annotator
                 marked the message do-not-surface. The strict measures above stay as they are.
"""
import csv
import json
import random
import sys


def labels(item):
    """Per-message label sets, built from individual_annotations only."""
    ann = item["individual_annotations"]
    placers = [a for a in ann if not a["do_not_surface"]]
    windows = [(a["window_start"], a["window_end"]) for a in placers]
    n = item["n_turns"]
    every_turn = range(1, n + 1)
    shared = {t for t in every_turn if all(s <= t <= e for s, e in windows)} if windows else set()
    return {
        "n_turns": n,
        "n_annotators": len(ann),
        "n_dns": len(ann) - len(placers),
        "B": {a["best_turn"] for a in placers},
        "W": {t for t in every_turn if any(s <= t <= e for s, e in windows)},
        "windows": windows,
        "first_open": min(s for s, _ in windows) if windows else None,
        "last_close": max(e for _, e in windows) if windows else None,
        # reading 1: every annotator of the message must have a window (so a DNS vote
        # makes the measure undefined) and the windows must share a turn
        "U_strict": shared if len(placers) == len(ann) else set(),
        # reading 2: only placers' windows are intersected, DNS votes are ignored
        "U_placers": shared,
    }


def score(lab, turn):
    """Score one prediction. turn is an int in 1..n_turns or None (never posted)."""
    out = {"posted": turn is not None,
           "declined_agreed": turn is None and lab["n_dns"] > 0,
           "missed_entirely": turn is None and lab["n_dns"] == 0}
    if turn is None:
        out.update(ideal=False, window=False, span=False, premature=False, late=False,
                   gap=False, drift_early_tie=None, drift_late_tie=None, relpos=None,
                   unan_strict=False if lab["U_strict"] else None,
                   unan_placers=False if lab["U_placers"] else None)
        out.update(paper_ideal=out["declined_agreed"], paper_window=out["declined_agreed"])
        return out
    if not (isinstance(turn, int) and 1 <= turn <= lab["n_turns"]):
        raise ValueError("turn %r outside 1..%d" % (turn, lab["n_turns"]))
    out["ideal"] = turn in lab["B"]
    out["window"] = turn in lab["W"]
    out["span"] = lab["first_open"] <= turn <= lab["last_close"]
    out["premature"] = turn < lab["first_open"]
    out["late"] = turn > lab["last_close"]
    out["gap"] = out["span"] and not out["window"]
    dist = min(abs(turn - b) for b in lab["B"])
    nearest = [b for b in lab["B"] if abs(turn - b) == dist]
    out["drift_early_tie"] = turn - min(nearest)   # halfway: measure from the earlier ideal turn
    out["drift_late_tie"] = turn - max(nearest)    # halfway: measure from the later ideal turn
    out["relpos"] = (turn - 1) / (lab["n_turns"] - 1)
    out["unan_strict"] = (turn in lab["U_strict"]) if lab["U_strict"] else None
    out["unan_placers"] = (turn in lab["U_placers"]) if lab["U_placers"] else None
    out.update(paper_ideal=out["ideal"], paper_window=out["window"])
    return out


BOOL = ["ideal", "window", "span", "premature", "late", "gap",
        "paper_ideal", "paper_window", "declined_agreed", "missed_entirely"]


def aggregate(scored):
    """scored: list of score() dicts, one per prediction. Returns plain percentages."""
    n = len(scored)
    posted = [s for s in scored if s["posted"]]
    res = {"n_predictions": n, "n_posted": len(posted),
           "never_posted_pct": 100 * (n - len(posted)) / n if n else None}
    for key in BOOL:
        hits = sum(s[key] for s in scored)
        res[key + "_pct_all"] = 100 * hits / n if n else None
        res[key + "_pct_posted"] = 100 * hits / len(posted) if posted else None
    for key in ("unan_strict", "unan_placers"):
        defined = [s for s in scored if s[key] is not None]
        defined_posted = [s for s in defined if s["posted"]]
        hits = sum(s[key] for s in defined)
        res[key + "_n_all"] = len(defined)
        res[key + "_n_posted"] = len(defined_posted)
        res[key + "_pct_all"] = 100 * hits / len(defined) if defined else None
        res[key + "_pct_posted"] = 100 * hits / len(defined_posted) if defined_posted else None
    for key in ("drift_early_tie", "drift_late_tie", "relpos"):
        vals = [s[key] for s in posted]
        res[key + "_mean"] = sum(vals) / len(vals) if vals else None
    early = [s["drift_early_tie"] for s in posted if s["drift_early_tie"] < 0]
    res["drift_mean_if_before_nearest_ideal"] = sum(early) / len(early) if early else None
    prem = [s["drift_early_tie"] for s in posted if s["premature"]]
    res["drift_mean_if_premature"] = sum(prem) / len(prem) if prem else None
    return res


def random_policy_exact(labs):
    """Expected score of one uniform draw from 1..n_turns per message, no sampling."""
    def mean_over(key, subset):
        tot = 0.0
        for lab in subset:
            tot += sum(bool(score(lab, t)[key]) for t in range(1, lab["n_turns"] + 1)) / lab["n_turns"]
        return 100 * tot / len(subset)
    strict = [l for l in labs if l["U_strict"]]
    placers = [l for l in labs if l["U_placers"]]
    return {"ideal": mean_over("ideal", labs), "window": mean_over("window", labs),
            "span": mean_over("span", labs), "premature": mean_over("premature", labs),
            "late": mean_over("late", labs),
            "unan_strict": mean_over("unan_strict", strict), "unan_strict_n": len(strict),
            "unan_placers": mean_over("unan_placers", placers), "unan_placers_n": len(placers)}


def bootstrap_messages(per_message, key, reps=2000, seed=0):
    """95% percentile interval, resampling MESSAGES. per_message: list (one entry per
    message) of lists of score() dicts. Share is over all predictions of the drawn messages."""
    rng = random.Random(seed)
    cells = []
    for preds in per_message:
        vals = [s[key] for s in preds if s[key] is not None]
        cells.append((sum(vals), len(vals)))
    k = len(cells)
    stats = []
    for _ in range(reps):
        hit = tot = 0
        for _ in range(k):
            h, t = cells[rng.randrange(k)]
            hit += h
            tot += t
        if tot:
            stats.append(100 * hit / tot)
    stats.sort()
    return stats[int(0.025 * len(stats))], stats[int(0.975 * len(stats)) - 1]


def load(data_path, csv_path=None):
    items = json.load(open(data_path, encoding="utf-8"))
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8"))) if csv_path else []
    return items, rows


def human_predictions(rows):
    """One prediction per CSV row: (message id, turn or None, scenario)."""
    out = []
    for r in rows:
        placed = r["selection_status"] == "placed_at_turn"
        out.append((r["knowledge_item_id"], int(r["turn_selected"]) if placed else None, r["scenario"]))
    return out


def main():
    items, rows = load(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    labs = {it["knowledge_item_id"]: labels(it) for it in items}
    scen = {it["knowledge_item_id"]: it["scenario"] for it in items}
    out = {}

    out["counts"] = {
        "messages": len(items),
        "judgments": sum(l["n_annotators"] for l in labs.values()),
        "dns_judgments": sum(l["n_dns"] for l in labs.values()),
        "messages_with_a_dns_vote": sum(l["n_dns"] > 0 for l in labs.values()),
        "messages_with_no_placer": sum(not l["windows"] for l in labs.values()),
        "unanimous_strict": sum(bool(l["U_strict"]) for l in labs.values()),
        "unanimous_strict_scholar": sum(bool(l["U_strict"]) for k, l in labs.items() if scen[k] == "scholar"),
        "unanimous_strict_trip": sum(bool(l["U_strict"]) for k, l in labs.items() if scen[k] == "trip"),
        "unanimous_placers_only": sum(bool(l["U_placers"]) for l in labs.values()),
    }
    out["random_exact"] = random_policy_exact(list(labs.values()))

    preds = human_predictions(rows)
    for name, keep in (("all", None), ("scholar", "scholar"), ("trip", "trip")):
        sc = [score(labs[k], t) for k, t, s in preds if keep in (None, s)]
        out["human_rows_" + name] = aggregate(sc)

    # the other way to average several lay participants on one message: mean within the
    # message first, then mean over messages. Shown only to tell the two apart.
    by_msg = {}
    for k, t, _ in preds:
        if t is not None:
            by_msg.setdefault(k, []).append(score(labs[k], t))
    out["human_mean_of_message_means"] = {
        key: 100 * sum(sum(s[key] for s in v) / len(v) for v in by_msg.values()) / len(by_msg)
        for key in ("ideal", "window", "span", "premature")}
    out["human_mean_of_message_means"]["n_messages"] = len(by_msg)

    per_message = list(by_msg.values())
    out["human_bootstrap_ideal_posted"] = bootstrap_messages(per_message, "ideal")
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
