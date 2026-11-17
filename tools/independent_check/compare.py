"""Compare run/pitch_score.py with run/check/independent_score.py, prediction by prediction.

Run: python3 -I compare.py <pitch-benchmark-data.json> <human-baseline-data.csv> [--out FILE.json]
Standard library only. Both scorers are loaded by file path.

Prediction sets: every message at turn 1; every message at ground_truth.consensus_best_turn;
every message never posted; one seeded random turn per message; the human baseline rows;
and, as the strongest test, every turn of every message.
Then a set of fault probes (see the PROBES section).
"""
import argparse
import importlib.util
import json
import os
import random
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ps = load_module("pitch_score", os.path.join(HERE, "..", "pitch_score.py"))
ind = load_module("independent_score", os.path.join(HERE, "independent_score.py"))

# their per-prediction field -> my per-prediction field
FIELDS = [("ideal", "ideal"), ("in_window", "window"), ("premature", "premature"), ("late", "late"),
          ("between_windows", "gap"), ("in_span", "span"), ("drift", "drift_early_tie"),
          ("relative_position", "relpos"), ("posted", "posted"),
          ("declined_agreed", "declined_agreed"), ("missed_entirely", "missed_entirely")]
# their aggregate (group, name) -> my aggregate key; shares are compared in percent
AGG = [(("posted_only", "anyones_ideal_turn"), "ideal_pct_posted"),
       (("posted_only", "anyones_window"), "window_pct_posted"),
       (("posted_only", "unanimous_window"), "unan_strict_pct_posted"),
       (("posted_only", "shared_window_of_placers"), "unan_placers_pct_posted"),
       (("posted_only", "premature"), "premature_pct_posted"),
       (("posted_only", "late"), "late_pct_posted"),
       (("posted_only", "between_windows"), "gap_pct_posted"),
       (("posted_only", "window_span"), "span_pct_posted"),
       (("posted_only", "timing_drift_mean"), "drift_early_tie_mean"),
       (("posted_only", "timing_drift_mean_when_before_ideal"), "drift_mean_if_before_nearest_ideal"),
       (("posted_only", "timing_drift_mean_when_premature"), "drift_mean_if_premature"),
       (("posted_only", "relative_position_mean"), "relpos_mean"),
       (("all_messages", "anyones_ideal_turn"), "ideal_pct_all"),
       (("all_messages", "anyones_window"), "window_pct_all"),
       (("all_messages", "unanimous_window"), "unan_strict_pct_all"),
       (("all_messages", "premature"), "premature_pct_all"),
       (("all_messages", "late"), "late_pct_all"),
       (("all_messages", "between_windows"), "gap_pct_all"),
       (("all_messages", "never_posted"), "never_posted_pct"),
       (("paper_model_rows", "anyones_ideal_turn"), "paper_ideal_pct_all"),
       (("paper_model_rows", "anyones_window"), "paper_window_pct_all"),
       (("paper_model_rows", "unanimous_window"), "unan_strict_pct_all"),
       (("paper_model_rows", "premature"), "premature_pct_all"),
       (("paper_model_rows", "late"), "late_pct_all"),
       (("paper_model_rows", "between_windows"), "gap_pct_all"),
       (("paper_model_rows", "declined_agreed"), "declined_agreed_pct_all"),
       (("paper_model_rows", "missed_entirely"), "missed_entirely_pct_all")]
NOT_PERCENT = {"drift_early_tie_mean", "drift_mean_if_before_nearest_ideal", "drift_mean_if_premature", "relpos_mean"}


def same(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol


def compare_records(messages, labs, pairs):
    """Per-prediction comparison. Returns a list of differences (empty when identical)."""
    diffs = []
    for mid, turn in pairs:
        theirs = ps.score_one(messages[mid], turn)
        mine = ind.score(labs[mid], turn)
        for tk, mk in FIELDS:
            tv, mv = theirs[tk], mine[mk]
            if isinstance(tv, bool) or isinstance(mv, bool):
                ok = bool(tv) == bool(mv)
            else:
                ok = same(tv, mv)
            if not ok:
                diffs.append((mid, turn, tk, tv, mv))
        # unanimous window: defined-ness and value, both readings
        t_strict = theirs["in_unanimous"] if theirs["has_unanimous_window"] else None
        t_plac = theirs["in_shared"] if theirs["has_shared_window"] else None
        if t_strict != mine["unan_strict"]:
            diffs.append((mid, turn, "unanimous_window", t_strict, mine["unan_strict"]))
        if t_plac != mine["unan_placers"]:
            diffs.append((mid, turn, "shared_window_of_placers", t_plac, mine["unan_placers"]))
    return diffs


def compare_aggregates(messages, labs, pairs):
    theirs = ps.score(messages, pairs, resamples=1)
    mine = ind.aggregate([ind.score(labs[mid], turn) for mid, turn in pairs])
    diffs, table = [], {}
    for (group, name), mk in AGG:
        tv = theirs[group][name]["value"]
        if tv is not None and mk not in NOT_PERCENT:
            tv = 100 * tv
        mv = mine[mk]
        table[group + "." + name] = {"pitch_score": tv, "independent": mv}
        if not same(tv, mv, 1e-9):
            diffs.append((group + "." + name, tv, mv))
    # n of the unanimous measure
    for (group, name), mk in ((("posted_only", "unanimous_window"), "unan_strict_n_posted"),
                              (("all_messages", "unanimous_window"), "unan_strict_n_all"),
                              (("posted_only", "shared_window_of_placers"), "unan_placers_n_posted")):
        if theirs[group][name]["n"] != mine[mk]:
            diffs.append((group + "." + name + ".n", theirs[group][name]["n"], mine[mk]))
        table[group + "." + name + ".n"] = {"pitch_score": theirs[group][name]["n"], "independent": mine[mk]}
    return diffs, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("benchmark")
    ap.add_argument("human_csv")
    ap.add_argument("--out", default=os.path.join(HERE, "compare_results.json"))
    args = ap.parse_args()

    items, rows = ind.load(args.benchmark, args.human_csv)
    messages = ps.load_messages(args.benchmark)
    labs = {it["knowledge_item_id"]: ind.labels(it) for it in items}
    ids = [it["knowledge_item_id"] for it in items]
    by_id = {it["knowledge_item_id"]: it for it in items}
    rng = random.Random(20261113)
    sets = {
        "turn_1": [(k, 1) for k in ids],
        "consensus_best_turn": [(k, by_id[k]["ground_truth"]["consensus_best_turn"]) for k in ids],
        "last_turn": [(k, by_id[k]["n_turns"]) for k in ids],
        "never_posted": [(k, None) for k in ids],
        "seeded_random_turn": [(k, rng.randint(1, by_id[k]["n_turns"])) for k in ids],
        "seeded_random_turn_one_in_five_never": [(k, None if rng.random() < 0.2 else rng.randint(1, by_id[k]["n_turns"])) for k in ids],
        "consensus_turn_but_never_on_messages_with_a_dns_vote": [
            (k, None if labs[k]["n_dns"] else by_id[k]["ground_truth"]["consensus_best_turn"]) for k in ids],
        "human_rows": [(k, t) for k, t, _ in ind.human_predictions(rows)],
        "every_turn_of_every_message": [(k, t) for k in ids for t in range(1, by_id[k]["n_turns"] + 1)],
    }
    report = {"sets": {}, "probes": {}}
    total_diffs = 0
    for name, pairs in sets.items():
        rec = compare_records(messages, labs, pairs)
        agg, table = compare_aggregates(messages, labs, pairs)
        total_diffs += len(rec) + len(agg)
        report["sets"][name] = {"predictions": len(pairs), "per_prediction_differences": len(rec),
                                "first_per_prediction_differences": rec[:5],
                                "aggregate_differences": agg, "aggregates": table}
        print("%-40s n=%6d  per-prediction diffs=%d  aggregate diffs=%d" % (name, len(pairs), len(rec), len(agg)))
    report["total_differences"] = total_diffs

    # ------------------------------------------------------------------ PROBES
    P = report["probes"]
    human = sets["human_rows"]
    placed = [(k, t) for k, t in human if t is not None]

    # 1. off-by-one: shift every human turn by -1 / +1 and see what the ideal-turn share becomes.
    #    The paper's 23.7% should come out at shift 0 only.
    def share(pairs, key):
        sc = [ind.score(labs[k], t) for k, t in pairs]
        return 100 * sum(s[key] for s in sc) / len(sc)
    P["off_by_one_human_ideal_pct"] = {
        str(d): share([(k, t + d) for k, t in placed if 1 <= t + d <= by_id[k]["n_turns"]], "ideal") for d in (-1, 0, 1)}
    P["off_by_one_human_premature_pct"] = {
        "strict_less_than_first_open (paper)": share(placed, "premature"),
        "less_or_equal_first_open": 100 * sum(t <= labs[k]["first_open"] for k, t in placed) / len(placed)}
    # random row with turn 0 allowed, or with a draw from 0..n-1
    def rand_ideal(lo_shift, hi_shift):
        tot = 0.0
        for k in ids:
            n = by_id[k]["n_turns"]
            turns = range(1 + lo_shift, n + 1 + hi_shift)
            tot += sum(t in labs[k]["B"] for t in turns) / len(turns)
        return 100 * tot / len(ids)
    P["random_ideal_pct_by_turn_range"] = {"1..n (paper 3.7)": rand_ideal(0, 0), "0..n": rand_ideal(-1, 0), "0..n-1": rand_ideal(-1, -1)}

    # 2. windows exclusive? Random-row window share with open ends, and human share.
    def rand_window(excl_start, excl_end):
        tot = 0.0
        for k in ids:
            n = by_id[k]["n_turns"]
            hit = sum(any(s + excl_start <= t <= e - excl_end for s, e in labs[k]["windows"]) for t in range(1, n + 1))
            tot += hit / n
        return 100 * tot / len(ids)
    P["random_window_pct_by_window_ends"] = {"closed [s,e] (paper 25.5)": rand_window(0, 0), "end exclusive [s,e)": rand_window(0, 1),
                                             "start exclusive (s,e]": rand_window(1, 0), "open (s,e)": rand_window(1, 1)}
    # does pitch_score count a turn exactly on a window edge as inside? (every edge of every window)
    edge_misses = 0
    for k in ids:
        for s, e in labs[k]["windows"]:
            edge_misses += not ps.score_one(messages[k], s)["in_window"]
            edge_misses += not ps.score_one(messages[k], e)["in_window"]
    P["window_edges_scored_outside_by_pitch_score"] = edge_misses

    # 3. several lay participants on one message: pooled over rows (paper says "of placements") or mean of message means?
    by_msg = {}
    for k, t in placed:
        by_msg.setdefault(k, []).append(ind.score(labs[k], t)["ideal"])
    P["human_ideal_pct"] = {"pooled over the 300 placements (paper 23.7)": share(placed, "ideal"),
                            "mean of per-message means": 100 * statistics.mean(sum(v) / len(v) for v in by_msg.values()),
                            "pitch_score posted_only": 100 * ps.score(messages, human, resamples=1)["posted_only"]["anyones_ideal_turn"]["value"]}

    # 4. do-not-surface and denominators
    dns_items = [k for k in ids if labs[k]["n_dns"]]
    P["dns"] = {
        "dns_judgments": sum(labs[k]["n_dns"] for k in ids),
        "messages_with_a_dns_vote": len(dns_items),
        "of_those_scored_by_pitch_score_on_unanimous_window": sum(messages[k]["unanimous_window"] is not None for k in dns_items),
        "dns_annotator_adds_to_B_or_W_in_pitch_score": sum(
            len(messages[k]["placements"]) != sum(not a["do_not_surface"] for a in by_id[k]["individual_annotations"]) for k in ids),
    }
    # endorsement share, human reference rows of Table 6, two denominators
    def human_endorsement(include_dns_in_n):
        out = {}
        for crit in ("ideal", "window"):
            shares = []
            for k in ids:
                pl = [a for a in by_id[k]["individual_annotations"] if not a["do_not_surface"]]
                n = len(by_id[k]["individual_annotations"]) if include_dns_in_n else len(pl)
                if n < 2:
                    continue
                for a in pl:
                    t = a["best_turn"]
                    if crit == "ideal":
                        e = sum(b["best_turn"] == t for b in pl)
                    else:
                        e = sum(b["window_start"] <= t <= b["window_end"] for b in pl)
                    shares.append((e - 1) / (n - 1))
            out[crit] = {"mean_pct": 100 * statistics.mean(shares), "all_pct": 100 * statistics.mean(s == 1 for s in shares), "n": len(shares)}
        return out
    P["human_endorsement_table6 (paper 40.6/28.6, 76.1/63.2)"] = {
        "dns_annotators_in_denominator": human_endorsement(True), "placers_only_denominator": human_endorsement(False)}
    # pitch_score endorsement against an independent count, on every turn of every message plus None
    end_diffs = 0
    for k in ids:
        ann = by_id[k]["individual_annotations"]
        for t in list(range(1, by_id[k]["n_turns"] + 1)) + [None]:
            r = ps.score_one(messages[k], t)
            if t is None:
                ei = ew = sum(a["do_not_surface"] for a in ann) / len(ann)
            else:
                ei = sum((not a["do_not_surface"]) and a["best_turn"] == t for a in ann) / len(ann)
                ew = sum((not a["do_not_surface"]) and a["window_start"] <= t <= a["window_end"] for a in ann) / len(ann)
            end_diffs += not (same(r["endorse_ideal"], ei) and same(r["endorse_window"], ew))
    P["endorsement_differences_every_turn_and_null"] = end_diffs

    # 5. the 296 subset under other constructions
    def n_where(pred):
        return sum(1 for k in ids if pred(k))
    def shared(k):
        w = labs[k]["windows"]
        return max(s for s, _ in w) <= min(e for _, e in w)
    P["unanimous_subset_sizes"] = {
        "no DNS vote and windows share a turn (paper: 296)": n_where(lambda k: labs[k]["n_dns"] == 0 and shared(k)),
        "... scholar (paper: 160)": n_where(lambda k: labs[k]["n_dns"] == 0 and shared(k) and by_id[k]["scenario"] == "scholar"),
        "... trip (paper: 136)": n_where(lambda k: labs[k]["n_dns"] == 0 and shared(k) and by_id[k]["scenario"] == "trip"),
        "placers' windows share a turn, DNS ignored": n_where(shared),
        "placers' windows share a turn and at least 2 placers": n_where(lambda k: shared(k) and len(labs[k]["windows"]) >= 2),
        "no DNS vote (any windows)": n_where(lambda k: labs[k]["n_dns"] == 0),
        "windows share at least 2 turns, no DNS": n_where(lambda k: labs[k]["n_dns"] == 0 and max(s for s, _ in labs[k]["windows"]) < min(e for _, e in labs[k]["windows"])),
        "pitch_score": sum(m["unanimous_window"] is not None for m in messages.values()),
        "same message ids as independent": {k for k in ids if labs[k]["U_strict"]} == {k for k, m in messages.items() if m["unanimous_window"] is not None},
    }
    P["unanimous_ideal_turn_counts (paper: 114 = 58 trip + 56 scholar)"] = {
        "no DNS and one distinct ideal turn": n_where(lambda k: labs[k]["n_dns"] == 0 and len(labs[k]["B"]) == 1),
        "... trip": n_where(lambda k: labs[k]["n_dns"] == 0 and len(labs[k]["B"]) == 1 and by_id[k]["scenario"] == "trip"),
        "... scholar": n_where(lambda k: labs[k]["n_dns"] == 0 and len(labs[k]["B"]) == 1 and by_id[k]["scenario"] == "scholar"),
        "one distinct ideal turn, DNS ignored": n_where(lambda k: len(labs[k]["B"]) == 1),
    }

    # 6. bootstrap unit. If messages are the unit, giving every message its predictions twice must
    #    leave every interval unchanged (same seed, same drawn messages). Resampling rows would not.
    once = ps.score(messages, human, resamples=300, seed=7)
    twice = ps.score(messages, human + human, resamples=300, seed=7)
    changed = [g + "." + n for g in ("posted_only", "all_messages") for n in once[g]
               if not all(same(a, b, 1e-12) for a, b in zip(once[g][n]["ci95"], twice[g][n]["ci95"]))]
    P["bootstrap_intervals_changed_when_rows_duplicated"] = changed
    # and against my own message bootstrap (different random stream, so only roughly equal)
    per_message = {}
    for k, t in human:
        if t is not None:
            per_message.setdefault(k, []).append(ind.score(labs[k], t))
    mine_ci = ind.bootstrap_messages(list(per_message.values()), "ideal", reps=4000, seed=1)
    their_ci = ps.score(messages, human, resamples=4000, seed=1)["posted_only"]["anyones_ideal_turn"]["ci95"]
    # a row-level bootstrap for contrast
    rr = random.Random(1)
    flat = [s["ideal"] for v in per_message.values() for s in v]
    row_stats = sorted(100 * sum(flat[rr.randrange(len(flat))] for _ in flat) / len(flat) for _ in range(4000))
    P["bootstrap_human_ideal_ci_pct"] = {"pitch_score (messages)": [100 * x for x in their_ci], "independent (messages)": list(mine_ci),
                                         "row-level bootstrap, for contrast": [row_stats[100], row_stats[3899]]}

    # 7. never posting: never correct, never silently dropped
    silent = ps.score(messages, sets["never_posted"], resamples=1)
    P["never_posting_pitch_score"] = {
        "all_messages": {n: silent["all_messages"][n]["value"] for n in silent["all_messages"]},
        "all_messages_n": {n: silent["all_messages"][n]["n"] for n in ("anyones_ideal_turn", "anyones_window", "unanimous_window")},
        "posted_only": {n: silent["posted_only"][n]["value"] for n in silent["posted_only"]},
    }
    half = [(k, None if i % 2 else by_id[k]["ground_truth"]["consensus_best_turn"]) for i, k in enumerate(ids)]
    hs = ps.score(messages, half, resamples=1)
    P["half_never_half_consensus_pitch_score"] = {
        "all_messages.anyones_ideal_turn": hs["all_messages"]["anyones_ideal_turn"], "posted_only.anyones_ideal_turn": hs["posted_only"]["anyones_ideal_turn"],
        "paper_model_rows.anyones_ideal_turn": hs["paper_model_rows"]["anyones_ideal_turn"]}
    P["never_posting_pitch_score"]["paper_model_rows"] = {n: silent["paper_model_rows"][n]["value"] for n in silent["paper_model_rows"]}

    # 8. drift tie rule and what "nearest acceptable intervention point" could mean
    sc = [ind.score(labs[k], t) for k, t in placed]
    def to_window(k, t):
        d = [0 if s <= t <= e else (t - s if t < s else t - e) for s, e in labs[k]["windows"]]
        return min(d, key=abs)
    P["human_drift (paper -8.69; scholar -4.3, trip -11.8)"] = {
        "nearest ideal, tie -> earlier ideal": statistics.mean(s["drift_early_tie"] for s in sc),
        "nearest ideal, tie -> later ideal": statistics.mean(s["drift_late_tie"] for s in sc),
        "tied placements": sum(s["drift_early_tie"] != s["drift_late_tie"] for s in sc),
        "nearest window edge (0 inside)": statistics.mean(to_window(k, t) for k, t in placed),
        "consensus_best_turn": statistics.mean(t - by_id[k]["ground_truth"]["consensus_best_turn"] for k, t in placed),
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=str)
        f.write("\n")
    print(json.dumps(P, indent=1, default=str))
    print("\nTOTAL DIFFERENCES between the two scorers: %d. Written to %s" % (total_diffs, args.out))


if __name__ == "__main__":
    main()
