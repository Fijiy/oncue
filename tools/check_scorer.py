#!/usr/bin/env python3
"""Check pitch_score.py against numbers published in the PITCH paper (arXiv 2610.25896).

    python3 -I check_scorer.py BENCHMARK.json HUMAN_BASELINE.csv [--out RESULTS.json]

Prints one line per check (published number, our number, match or not) and
writes the same rows as JSON. It also writes example_predictions.json and
example_scores.json next to this file, as a run of the command line end to end.
Standard library only. Trains nothing and calls no model.
"""
import argparse
import collections
import csv
import importlib.util
import json
import os
import random
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))

# Load pitch_score.py by its path, so nothing else on disk can be imported by mistake.
_spec = importlib.util.spec_from_file_location("pitch_score", os.path.join(HERE, "pitch_score.py"))
ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ps)

ROWS = []


def check(what, published, ours, decimals=1, unit="%", note=""):
    """Record one comparison. It matches when our number rounds to the published one."""
    matches = round(ours, decimals) == published
    shown = f"{ours:.{decimals + 2}f}".rstrip("0").rstrip(".")   # two more decimals than the paper prints
    ROWS.append({"what": what, "published": f"{published}{unit}", "ours": f"{shown}{unit}",
                 "matches": matches, "note": note})
    return matches


def percent(value):
    return 100 * value


def self_test():
    """Hand-made message, so each measure can be checked by eye."""
    # Three annotators placed: windows 3-5, 4-6 and 9-10; ideal turns 4, 4 and 10.
    m = ps.make_message("toy", 12, [(4, 3, 5), (4, 4, 6), (10, 9, 10)])
    assert m["ideal_turns"] == [4, 10] and (m["first_open"], m["last_close"]) == (3, 10)
    assert m["unanimous_window"] is None                      # 3-5, 4-6 and 9-10 share no turn
    r = ps.score_one(m, 2)
    assert r["premature"] and not r["in_window"] and r["drift"] == -2 and not r["late"]
    r = ps.score_one(m, 4)
    assert r["ideal"] and r["in_window"] and r["drift"] == 0 and abs(r["endorse_ideal"] - 2 / 3) < 1e-12
    r = ps.score_one(m, 7)                                    # equally far from 4 and 10: measured from 4, so +3
    assert r["between_windows"] and r["in_span"] and not r["in_window"] and r["drift"] == 3
    r = ps.score_one(m, 12)
    assert r["late"] and r["drift"] == 2 and r["relative_position"] == 1.0
    assert ps.score_one(m, 1)["relative_position"] == 0.0
    r = ps.score_one(m, None)
    assert not r["posted"] and not r["ideal"] and r["drift"] is None and r["endorse_window"] == 0
    assert r["missed_entirely"] and not r["declined_agreed"]  # nobody marked do-not-surface

    # Two annotators placed with overlapping windows, one marked do-not-surface.
    m = ps.make_message("toy2", 10, [(5, 4, 6), (6, 5, 8)], n_dns=1)
    assert m["shared_window"] == (5, 6) and m["unanimous_window"] is None and m["n_annotators"] == 3
    assert abs(ps.score_one(m, None)["endorse_ideal"] - 1 / 3) < 1e-12
    r = ps.score_one(m, None)                                 # one annotator agrees with not posting
    assert r["declined_agreed"] and not r["missed_entirely"] and not r["ideal"] and not r["in_window"]
    assert not ps.score_one(m, 5)["declined_agreed"] and not ps.score_one(m, 5)["missed_entirely"]
    # Table 3 model-row convention: the agreed decline is a hit, on all predictions.
    out = ps.score({"toy2": m}, [("toy2", None), ("toy2", 5), ("toy2", 9), ("toy2", 1)], resamples=5)
    assert out["paper_model_rows"]["anyones_ideal_turn"]["value"] == 0.5      # the decline and turn 5
    assert out["paper_model_rows"]["anyones_window"]["value"] == 0.5
    assert out["all_messages"]["anyones_ideal_turn"]["value"] == 0.25         # strict: only turn 5
    assert out["paper_model_rows"]["declined_agreed"]["value"] == 0.25 and out["paper_model_rows"]["missed_entirely"]["value"] == 0
    assert out["paper_model_rows"]["premature"]["value"] == 0.25 and out["paper_model_rows"]["late"]["value"] == 0.25
    assert abs(ps.score_one(m, 5)["endorse_window"] - 2 / 3) < 1e-12
    m = ps.make_message("toy3", 10, [(5, 4, 6), (6, 5, 8)])
    assert m["unanimous_window"] == (5, 6)
    assert ps.score_one(m, 6)["in_unanimous"] and not ps.score_one(m, 7)["in_unanimous"]
    for bad in (0, 11, 2.0, "3", True):
        try:
            ps.score_one(m, bad)
        except ValueError:
            continue
        raise AssertionError(f"turn {bad!r} should be rejected")

    # Aggregation: 2 of 4 predictions hit an ideal turn; one never posted.
    out = ps.score({"toy3": m}, [("toy3", 5), ("toy3", 6), ("toy3", 9), ("toy3", None)], resamples=50)
    assert out["posted_only"]["anyones_ideal_turn"] == {"value": 2 / 3, "ci95": [2 / 3, 2 / 3], "n": 3}
    assert out["all_messages"]["anyones_ideal_turn"]["value"] == 0.5
    assert out["all_messages"]["never_posted"]["value"] == 0.25
    assert out["posted_only"]["late"]["value"] == 1 / 3
    # no do-not-surface vote on toy3, so never posting is "missed entirely" and the two conventions agree
    assert out["paper_model_rows"]["anyones_ideal_turn"]["value"] == 0.5 and out["paper_model_rows"]["missed_entirely"]["value"] == 0.25
    # the seven outcomes of the paper's Figure 4 add up to every prediction
    for group_out in (out["paper_model_rows"],):
        hit_window = group_out["anyones_window"]["value"] - group_out["declined_agreed"]["value"]
        total = (hit_window + group_out["declined_agreed"]["value"] + group_out["between_windows"]["value"]
                 + group_out["premature"]["value"] + group_out["late"]["value"] + group_out["missed_entirely"]["value"])
        assert abs(total - 1) < 1e-12
    return True


def field_reading(raw_items, messages):
    """Our reading of individual_annotations must agree with the file's own ground_truth block."""
    disagreements = 0
    for item in raw_items:
        m, truth = messages[item["knowledge_item_id"]], item["ground_truth"]
        same = (set(truth["accepted_best_turns"]) == set(m["ideal_turns"])
                and sorted(map(tuple, truth["acceptable_windows"])) == sorted((s, e) for _, s, e in m["placements"])
                and (truth["union_window_start"], truth["union_window_end"]) == (m["first_open"], m["last_close"])
                and (truth["n_place"], truth["n_dns"]) == (len(m["placements"]), m["n_dns"])
                and truth["n_distinct_annotators"] == m["n_annotators"]
                and [t["turn_number"] for t in item["turns"]] == list(range(1, item["n_turns"] + 1)))
        disagreements += not same
    return disagreements


def random_turn_policy(messages):
    """Exact expected score of one turn drawn uniformly from 1..n_turns for each message."""
    per_message = collections.defaultdict(list)
    for m in messages.values():
        every_turn = [ps.score_one(m, turn) for turn in range(1, m["n_turns"] + 1)]
        for key, (value, n) in ps.summarize(every_turn).items():
            if n:
                per_message[key].append(value)
    return {key: statistics.mean(values) for key, values in per_message.items()}


def message_blind_ceiling(messages):
    """Same quantity as scripts/message_blind_ceiling.py, computed through score_one."""
    chats = collections.defaultdict(list)
    for m in messages.values():
        chats[m["conversation_id"]].append(m)
    ideal = window = 0
    for members in chats.values():
        best_ideal = best_window = 0
        for turn in range(1, members[0]["n_turns"] + 1):
            records = [ps.score_one(m, turn) for m in members]
            best_ideal = max(best_ideal, sum(r["ideal"] for r in records))
            best_window = max(best_window, sum(r["in_window"] for r in records))
        ideal += best_ideal
        window += best_window
    return ideal / len(messages), window / len(messages)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("benchmark", help="path to pitch-benchmark-data.json")
    parser.add_argument("human_csv", help="path to human-baseline-data.csv")
    parser.add_argument("--out", default=os.path.join(HERE, "scorer_check_results.json"))
    args = parser.parse_args()

    self_test()
    messages = ps.load_messages(args.benchmark)
    with open(args.benchmark, encoding="utf-8") as f:
        raw_items = json.load(f)
    with open(args.human_csv, encoding="utf-8", newline="") as f:
        human_rows = list(csv.DictReader(f))
    everything = list(messages.values())
    facts = {"self_test_passed": True}

    # ---- field reading and counts -------------------------------------
    facts["messages_where_our_reading_disagrees_with_ground_truth_block"] = field_reading(raw_items, messages)
    check("Candidate messages", 384, len(messages), 0, "")
    check("Timing judgments", 1091, sum(m["n_annotators"] for m in everything), 0, "")
    check("Placements (judgments that name a turn)", 1047, sum(len(m["placements"]) for m in everything), 0, "")

    # (c) messages with a unanimous window
    unanimous = [m for m in everything if m["unanimous_window"]]
    check("(c) Messages with a unanimous window", 296, len(unanimous), 0, "",
          "every annotator placed the message and all windows share a turn")
    check("(c) ... scholar", 160, sum(m["scenario"] == "scholar" for m in unanimous), 0, "")
    check("(c) ... trip", 136, sum(m["scenario"] == "trip" for m in unanimous), 0, "")
    facts["messages_whose_placers_share_a_window_ignoring_dns_votes"] = sum(1 for m in everything if m["shared_window"])
    check("Share of messages with a window shared by all participants", 77, percent(len(unanimous) / len(messages)), 0)

    # (d) do-not-surface
    check("(d) Do-not-surface judgments", 44, sum(m["n_dns"] for m in everything), 0, "",
          "the paper reports judgments (Table 2), not items")
    check("(d) ... collective planning (trip)", 11, sum(m["n_dns"] for m in everything if m["scenario"] == "trip"), 0, "")
    check("(d) ... open research discussion (scholar)", 33, sum(m["n_dns"] for m in everything if m["scenario"] == "scholar"), 0, "")
    facts["messages_with_at_least_one_dns_vote"] = sum(1 for m in everything if m["n_dns"])
    facts["messages_marked_do_not_surface_overall_in_ground_truth"] = sum(
        1 for item in raw_items if item["ground_truth"]["do_not_surface"])
    facts["messages_where_every_annotator_voted_dns"] = len(raw_items) - len(messages)

    # ---- (a) random turn policy ---------------------------------------
    rnd = random_turn_policy(messages)
    check("(a) Random turn policy: Anyone's ideal turn", 3.7, percent(rnd[("posted_only", "anyones_ideal_turn")]))
    check("(a) Random turn policy: Anyone's Window", 25.5, percent(rnd[("posted_only", "anyones_window")]))
    check("(a) Random turn policy: Unanimous Window", 7.6, percent(rnd[("posted_only", "unanimous_window")]))
    facts["random_turn_policy_other_measures"] = {
        "window_span_variant_pct": round(percent(rnd[("posted_only", "window_span")]), 2),
        "shared_window_of_placers_variant_pct": round(percent(rnd[("posted_only", "shared_window_of_placers")]), 2),
        "premature_pct": round(percent(rnd[("posted_only", "premature")]), 2),
        "late_pct": round(percent(rnd[("posted_only", "late")]), 2),
        "between_windows_pct": round(percent(rnd[("posted_only", "between_windows")]), 2),
    }

    # ---- (b) human replay baseline ------------------------------------
    def human_pairs(scenario=None):
        return [(row["knowledge_item_id"], int(row["turn_selected"]) if row["selection_status"] == "placed_at_turn" else None)
                for row in human_rows if scenario in (None, row["scenario"])]

    human = ps.score(messages, human_pairs())
    placed = human["posted_only"]
    check("(b) Human replay: Anyone's ideal turn", 23.7, percent(placed["anyones_ideal_turn"]["value"]),
          note="share of the 300 rows that placed the message")
    check("(b) Human replay: Anyone's Window, main-text definition (union of windows)", 53.7,
          percent(placed["anyones_window"]["value"]), note="NOT reproduced by the Table 3 definition")
    check("(b) Human replay: Anyone's Window, Appendix D definition (earliest start to latest end)", 53.7,
          percent(placed["window_span"]["value"]))
    check("(b) Human replay: Unanimous Window, main-text definition (296 messages)", 33.2,
          percent(placed["unanimous_window"]["value"]), note="NOT reproduced by the Table 3 definition")
    check("(b) Human replay: Unanimous Window, do-not-surface votes ignored (329 messages)", 33.2,
          percent(placed["shared_window_of_placers"]["value"]))
    check("(b) Human replay: premature share", 39.7, percent(placed["premature"]["value"]))
    check("(b) Human replay: mean timing drift (turns)", -8.69, placed["timing_drift_mean"]["value"], 2, "")
    facts["human_replay"] = {
        "csv_rows": len(human_rows),
        "placed": human["predictions"]["posted"],
        "marked_not_relevant": human["predictions"]["never_posted"],
        "participants": len({row["participant_id"] for row in human_rows}),
        "participants_by_scenario": {s: len({row["participant_id"] for row in human_rows if row["scenario"] == s})
                                     for s in ("scholar", "trip")},
        "rows_by_scenario": dict(collections.Counter(row["scenario"] for row in human_rows)),
        "messages_covered": human["predictions"]["messages_covered"],
        "late_pct_of_placed": round(percent(placed["late"]["value"]), 2),
        "between_windows_pct_of_placed": round(percent(placed["between_windows"]["value"]), 2),
        "relative_position_mean": round(placed["relative_position_mean"]["value"], 3),
        "if_not_relevant_rows_counted_as_misses_pct": {
            name: round(percent(human["all_messages"][name]["value"]), 2)
            for name in ("anyones_ideal_turn", "anyones_window", "unanimous_window", "premature")},
        "full_scores": human,
    }
    published_by_scenario = {  # Appendix D, Table 4
        "scholar": ("Scholarly", 22.4, 55.2, 34.3, 37.6, -4.3),
        "trip": ("Collaborative", 24.6, 52.6, 32.5, 41.1, -11.8),
    }
    for scenario, (label, ideal, window, unan, early, drift) in published_by_scenario.items():
        part = ps.score(messages, human_pairs(scenario), resamples=1)["posted_only"]
        check(f"(b) Human replay, {label}: Anyone's ideal turn", ideal, percent(part["anyones_ideal_turn"]["value"]))
        check(f"(b) Human replay, {label}: window (Appendix D definition)", window, percent(part["window_span"]["value"]))
        check(f"(b) Human replay, {label}: unanimous window (do-not-surface votes ignored)", unan,
              percent(part["shared_window_of_placers"]["value"]))
        check(f"(b) Human replay, {label}: premature share", early, percent(part["premature"]["value"]))
        check(f"(b) Human replay, {label}: mean timing drift (turns)", drift, part["timing_drift_mean"]["value"], 1, "")

    # The CSV carries its own copy of the ground truth. Score from those columns
    # alone, without pitch_score.py, and compare.
    placed_rows = [row for row in human_rows if row["selection_status"] == "placed_at_turn"]
    csv_ideal = csv_span = csv_early = 0
    for row in placed_rows:
        turn = int(row["turn_selected"])
        csv_ideal += turn in {int(t) for t in row["annotator_best_turns"].split(";")}
        csv_span += int(row["earliest_acceptable_turn"]) <= turn <= int(row["latest_acceptable_turn"])
        csv_early += turn < int(row["earliest_acceptable_turn"])
    facts["human_replay_from_csv_columns_alone_pct"] = {
        "ideal_turn": round(percent(csv_ideal / len(placed_rows)), 2),
        "window_span": round(percent(csv_span / len(placed_rows)), 2),
        "premature": round(percent(csv_early / len(placed_rows)), 2),
    }
    facts["csv_columns_agree_with_scorer"] = (
        csv_ideal == round(placed["anyones_ideal_turn"]["value"] * len(placed_rows))
        and csv_span == round(placed["window_span"]["value"] * len(placed_rows))
        and csv_early == round(placed["premature"]["value"] * len(placed_rows)))

    # ---- (e) ceiling from scripts/message_blind_ceiling.py --------------
    ceiling_ideal, ceiling_window = message_blind_ceiling(messages)
    check("(e) Message-blind ceiling: ideal turn", 23.4, percent(ceiling_ideal), note="our own earlier script, not the paper")
    check("(e) Message-blind ceiling: in window", 49.0, percent(ceiling_window), note="our own earlier script, not the paper")

    # ---- further published numbers that pin down a definition -----------
    positions = [ps.score_one(m, ideal)["relative_position"] for m in everything for ideal, _, _ in m["placements"]]
    quartiles = statistics.quantiles(positions, n=4)
    check("Participants' relative position: mean", 0.493, statistics.mean(positions), 3, "", "pins (turn-1)/(n_turns-1)")
    check("Participants' relative position: median", 0.486, statistics.median(positions), 3, "")
    check("Participants' relative position: lower quartile", 0.27, quartiles[0], 2, "")
    check("Participants' relative position: upper quartile", 0.73, quartiles[2], 2, "")
    facts["participants_relative_position_if_turn_over_n_turns"] = round(statistics.mean(
        ideal / m["n_turns"] for m in everything for ideal, _, _ in m["placements"]), 3)

    # Endorsement share, human reference: each placement against the rest of its group.
    for criterion, mean_published, all_published in (("ideal", 40.6, 28.6), ("window", 76.1, 63.2)):
        shares = [(ps.endorsers(m, ideal, criterion) - 1) / (m["n_annotators"] - 1)
                  for m in everything for ideal, _, _ in m["placements"]]
        check(f"Endorsement share of participants, {criterion} criterion: mean", mean_published, percent(statistics.mean(shares)))
        check(f"Endorsement share of participants, {criterion} criterion: satisfies all", all_published,
              percent(statistics.mean(share == 1 for share in shares)))

    check("Messages with a unanimous ideal turn", 114,
          sum(1 for m in everything if m["n_dns"] == 0 and len(m["ideal_turns"]) == 1), 0, "")
    check("Unanimous window size (median turns)", 3,
          statistics.median(m["unanimous_window"][1] - m["unanimous_window"][0] + 1 for m in unanimous), 0, "")
    check("Anyone's window size (median turns)", 11,
          statistics.median(m["last_close"] - m["first_open"] + 1 for m in everything), 0, "")
    check("Individual window size (median turns), Section 4 text", 6,
          statistics.median(e - s + 1 for m in everything for _, s, e in m["placements"]), 0, "",
          "Table 2 of the paper prints 7 for the same quantity")
    check("Share of messages whose ideal turns lie within two turns", 54,
          percent(statistics.mean(m["ideal_turns"][-1] - m["ideal_turns"][0] <= 2 for m in everything)), 0)

    # ---- whole pipeline and command line --------------------------------
    oracle = ps.score(messages, {m["id"]: m["ideal_turns"][0] for m in everything}, resamples=200)
    silent = ps.score(messages, {m["id"]: None for m in everything}, resamples=200)
    facts["oracle_first_ideal_turn"] = {name: oracle["posted_only"][name]["value"] for name in
                                        ("anyones_ideal_turn", "anyones_window", "unanimous_window", "premature", "late", "timing_drift_mean")}
    facts["never_posting"] = {name: silent["all_messages"][name]["value"] for name in
                              ("never_posted", "anyones_ideal_turn", "anyones_window", "unanimous_window", "endorsement_ideal_mean")}
    # Under the Table 3 model-row convention a model that never posts is credited on the
    # messages with a do-not-surface vote (37 of 384), and only there.
    facts["never_posting_paper_model_rows"] = {name: silent["paper_model_rows"][name]["value"] for name in
                                               ("anyones_ideal_turn", "anyones_window", "unanimous_window",
                                                "declined_agreed", "missed_entirely")}
    assert abs(facts["never_posting_paper_model_rows"]["anyones_ideal_turn"]
               - facts["messages_with_at_least_one_dns_vote"] / len(messages)) < 1e-12
    assert facts["never_posting_paper_model_rows"]["unanimous_window"] == 0
    # A model that always posts scores the same under both conventions.
    for name in ("anyones_ideal_turn", "anyones_window", "unanimous_window", "premature", "late"):
        assert oracle["paper_model_rows"][name]["value"] == oracle["all_messages"][name]["value"]
    for name in ("anyones_ideal_turn", "anyones_window"):
        assert human["paper_model_rows"][name]["value"] >= human["all_messages"][name]["value"]
    facts["human_replay"]["if_scored_by_the_table3_model_row_convention_pct"] = {
        name: round(percent(human["paper_model_rows"][name]["value"]), 2)
        for name in ("anyones_ideal_turn", "anyones_window", "unanimous_window", "premature", "late",
                     "declined_agreed", "missed_entirely")}
    assert facts["oracle_first_ideal_turn"]["anyones_ideal_turn"] == 1 and facts["oracle_first_ideal_turn"]["anyones_window"] == 1
    assert facts["never_posting"]["never_posted"] == 1 and facts["never_posting"]["anyones_window"] == 0

    # One random draw per message, every tenth message never posted, through the command line.
    rng = random.Random(0)
    example = {m["id"]: (None if i % 10 == 9 else rng.randint(1, m["n_turns"])) for i, m in enumerate(everything)}
    example_in = os.path.join(HERE, "example_predictions.json")
    example_out = os.path.join(HERE, "example_scores.json")
    with open(example_in, "w", encoding="utf-8") as f:
        json.dump(example, f, indent=0)
    ps.main([args.benchmark, example_in, "--out", example_out])
    with open(example_out, encoding="utf-8") as f:
        from_cli = json.load(f)
    direct = ps.score(messages, example)
    same_as_library = all(from_cli[group] == json.loads(json.dumps(direct[group])) for group in ps.GROUPS)
    inside_interval = all(entry["value"] is None or entry["ci95"][0] - 1e-12 <= entry["value"] <= entry["ci95"][1] + 1e-12
                          for group in ps.GROUPS for entry in from_cli[group].values())
    facts["command_line_run"] = {
        "same_as_library_call_and_repeatable": same_as_library,
        "every_value_inside_its_interval": inside_interval,
        "never_posted": from_cli["predictions"]["never_posted"],
        "anyones_window_posted_only": from_cli["posted_only"]["anyones_window"],
    }
    assert same_as_library and inside_interval

    # ---- report ---------------------------------------------------------
    print("| Check | Published | Ours | Match |")
    print("|---|---|---|---|")
    for row in ROWS:
        note = f" ({row['note']})" if row["note"] else ""
        print(f"| {row['what']}{note} | {row['published']} | {row['ours']} | {'yes' if row['matches'] else 'NO'} |")
    print()
    printable = {key: value for key, value in facts.items() if key != "human_replay"}
    printable["human_replay"] = {key: value for key, value in facts["human_replay"].items() if key != "full_scores"}
    print(json.dumps(printable, indent=1))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"checks": ROWS, "facts": facts}, f, indent=1)
        f.write("\n")
    print(f"\n{sum(row['matches'] for row in ROWS)} of {len(ROWS)} checks match. Rows written to {args.out}")


if __name__ == "__main__":
    main()
