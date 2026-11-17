#!/usr/bin/env python3
"""Scorer for the PITCH benchmark (arXiv 2610.25896, "When Should AI Chime In?").

PITCH asks WHEN to post a fixed candidate message in a real group chat. A
prediction is one turn number per message (the message goes in right after that
turn) or null (the model never posted). The benchmark download ships no scoring
code; this file follows the paper's definitions. SCORER_CHECK.md, next to this
file, quotes the paper sentence behind each measure and lists the published
numbers this scorer reproduces.

Command line (standard library only; -I keeps Python from loading stray code):

    python3 -I pitch_score.py BENCHMARK.json PREDICTIONS.json [--out SCORES.json]

PREDICTIONS.json is one JSON object: {knowledge_item_id: turn number or null}.
Turn numbers are the benchmark's own, 1 to n_turns. In live replay, the turn is
the first one at which the model said "post"; null means it never did.

Output: every measure with its value, a 95% bootstrap interval that resamples
messages, and n, the number of predictions the measure was computed on. Shares
are fractions between 0 and 1. Drift is in turns.

Three groups of measures:
  posted_only       computed on the predictions that posted. The paper scores its
                    human replay baseline this way (rows marked "not relevant" are
                    left out), and drift and position only exist for a posted turn.
  all_messages      computed on every prediction; never posting counts as a miss.
                    No message in the benchmark is do-not-surface overall, so
                    never posting is never the right answer for a whole group.
  paper_model_rows  the convention behind the MODEL rows of the paper's Table 3
                    (19.0%, 50.5%, 46.4% premature, ...). Computed on every
                    prediction. Never posting counts as a hit on Anyone's ideal
                    turn and Anyone's Window when at least one annotator marked
                    the message do-not-surface (Figure 4 of the paper calls this
                    "Declined (participant agreed)"), and as a miss otherwise
                    ("Missed Entirely"). Use this group to compare a model with
                    the published model rows. The evidence is in SCORER_CHECK.md,
                    section "Independent check".
"""
import argparse
import json
import random
import sys

RESAMPLES = 2000
SEED = 0


# ---------------------------------------------------------------- benchmark

def make_message(message_id, n_turns, placements, n_dns=0, scenario=None, conversation_id=None):
    """Build the ground truth of one candidate message.

    placements: one (ideal_turn, window_start, window_end) per annotator who
    placed the message. n_dns: how many annotators marked it do-not-surface.
    """
    if not placements:
        raise ValueError(f"{message_id}: no annotator placed this message; the paper's measures need at least one")
    opens = [start for _, start, _ in placements]
    closes = [end for _, _, end in placements]
    # Turns that every placing annotator accepts, if there are any.
    shared = (max(opens), min(closes)) if max(opens) <= min(closes) else None
    return {
        "id": message_id,
        "conversation_id": conversation_id,
        "scenario": scenario,
        "n_turns": n_turns,
        "placements": list(placements),
        "n_dns": n_dns,
        "n_annotators": len(placements) + n_dns,
        "ideal_turns": sorted({ideal for ideal, _, _ in placements}),
        "first_open": min(opens),    # the earliest any window opens
        "last_close": max(closes),   # the latest any window closes
        "shared_window": shared,
        # The paper's Unanimous Window needs EVERY annotator to have a window,
        # so one do-not-surface vote leaves it undefined (296 of 384 have one).
        "unanimous_window": shared if n_dns == 0 else None,
    }


def load_messages(path):
    """Read pitch-benchmark-data.json. Returns {knowledge_item_id: message}."""
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    messages = {}
    for item in items:
        votes = item["individual_annotations"]
        placements = [(v["best_turn"], v["window_start"], v["window_end"])
                      for v in votes if not v["do_not_surface"]]
        n_dns = sum(1 for v in votes if v["do_not_surface"])
        message_id = item["knowledge_item_id"]
        if message_id in messages:
            raise ValueError(f"{message_id}: appears twice in the benchmark file")
        messages[message_id] = make_message(message_id, item["n_turns"], placements, n_dns,
                                            item["scenario"], item["conversation_id"])
    return messages


# ------------------------------------------------------- one prediction

def endorsers(message, turn, criterion):
    """How many annotators endorse this output. criterion: "ideal" or "window".

    A do-not-surface annotator endorses only never posting (turn is None).
    """
    if turn is None:
        return message["n_dns"]
    if criterion == "ideal":
        return sum(1 for ideal, _, _ in message["placements"] if ideal == turn)
    return sum(1 for _, start, end in message["placements"] if start <= turn <= end)


def score_one(message, turn):
    """Score one prediction for one message. turn is an int, or None for never posted."""
    if turn is not None and (isinstance(turn, bool) or not isinstance(turn, int)
                             or not 1 <= turn <= message["n_turns"]):
        raise ValueError(f"{message['id']}: turn must be a whole number from 1 to {message['n_turns']} or null, got {turn!r}")
    n_annotators = message["n_annotators"]
    record = {
        "message_id": message["id"],
        "turn": turn,
        "posted": turn is not None,
        "has_unanimous_window": message["unanimous_window"] is not None,
        "has_shared_window": message["shared_window"] is not None,
        "endorse_ideal": endorsers(message, turn, "ideal") / n_annotators,
        "endorse_window": endorsers(message, turn, "window") / n_annotators,
        # Never posted, split the way Figure 4 of the paper splits it: an annotator
        # who marked do-not-surface agrees with the decline, or nobody does.
        "declined_agreed": turn is None and message["n_dns"] > 0,
        "missed_entirely": turn is None and message["n_dns"] == 0,
    }
    if turn is None:
        record.update(ideal=False, in_window=False, in_unanimous=False, premature=False, late=False,
                      between_windows=False, in_span=False, in_shared=False,
                      drift=None, relative_position=None)
        return record

    def inside(window):
        return window is not None and window[0] <= turn <= window[1]

    in_window = any(start <= turn <= end for _, start, end in message["placements"])
    premature = turn < message["first_open"]   # before any annotator's window opened
    late = turn > message["last_close"]        # after every annotator's window closed
    # ideal_turns is sorted, so on a tie min() keeps the earlier ideal turn and
    # the drift comes out positive. This tie rule reproduces the paper's -8.69.
    nearest_ideal = min(message["ideal_turns"], key=lambda ideal: abs(turn - ideal))
    n_turns = message["n_turns"]
    record.update(
        ideal=turn in message["ideal_turns"],
        in_window=in_window,
        in_unanimous=inside(message["unanimous_window"]),
        premature=premature,
        late=late,
        between_windows=not (in_window or premature or late),
        # Two looser variants that the paper's human-baseline appendix uses.
        in_span=message["first_open"] <= turn <= message["last_close"],
        in_shared=inside(message["shared_window"]),
        drift=turn - nearest_ideal,   # + late, - early
        relative_position=(turn - 1) / (n_turns - 1) if n_turns > 1 else 0.0,   # 0 = first turn, 1 = last
    )
    return record


# ------------------------------------------------------------- measures

def _posted(r):
    return r["posted"]


def _everything(r):
    return True


# (group, name, value of one prediction, which predictions count, meaning).
# Every measure is the mean of the value over the predictions that count.
MEASURES = [
    ("posted_only", "anyones_ideal_turn", lambda r: r["ideal"], _posted,
     "The turn is some annotator's ideal turn."),
    ("posted_only", "anyones_window", lambda r: r["in_window"], _posted,
     "The turn is inside some annotator's acceptable window."),
    ("posted_only", "unanimous_window", lambda r: r["in_unanimous"],
     lambda r: r["posted"] and r["has_unanimous_window"],
     "The turn is inside every annotator's window. Only on messages that have such a window (296 of 384)."),
    ("posted_only", "premature", lambda r: r["premature"], _posted,
     "The turn is before any annotator's window opened."),
    ("posted_only", "late", lambda r: r["late"], _posted,
     "The turn is after every annotator's window closed."),
    ("posted_only", "between_windows", lambda r: r["between_windows"], _posted,
     "The turn is in a gap: after the first window opened, before the last closed, inside none."),
    ("posted_only", "timing_drift_mean", lambda r: r["drift"], _posted,
     "Mean signed turns from the nearest ideal turn (+ late, - early)."),
    ("posted_only", "timing_drift_mean_when_before_ideal", lambda r: r["drift"],
     lambda r: r["posted"] and r["drift"] < 0,
     "Mean drift over predictions that came before their nearest ideal turn."),
    ("posted_only", "timing_drift_mean_when_premature", lambda r: r["drift"],
     lambda r: r["posted"] and r["premature"],
     "Mean drift over premature predictions."),
    ("posted_only", "relative_position_mean", lambda r: r["relative_position"], _posted,
     "Mean of (turn - 1) / (n_turns - 1): 0 is the first turn of the chat, 1 the last."),
    ("posted_only", "window_span", lambda r: r["in_span"], _posted,
     "Human-baseline variant of anyones_window: from the earliest window start to the latest window end, gaps included."),
    ("posted_only", "shared_window_of_placers", lambda r: r["in_shared"],
     lambda r: r["posted"] and r["has_shared_window"],
     "Human-baseline variant of unanimous_window: do-not-surface votes are ignored (329 of 384 messages)."),

    ("all_messages", "posted", lambda r: r["posted"], _everything,
     "The model posted at some turn."),
    ("all_messages", "never_posted", lambda r: not r["posted"], _everything,
     "The model never posted."),
    ("all_messages", "anyones_ideal_turn", lambda r: r["ideal"], _everything,
     "As in posted_only, with never posting counted as a miss."),
    ("all_messages", "anyones_window", lambda r: r["in_window"], _everything,
     "As in posted_only, with never posting counted as a miss."),
    ("all_messages", "unanimous_window", lambda r: r["in_unanimous"],
     lambda r: r["has_unanimous_window"],
     "As in posted_only, with never posting counted as a miss."),
    ("all_messages", "premature", lambda r: r["premature"], _everything,
     "Share of all predictions that posted before any window opened."),
    ("all_messages", "late", lambda r: r["late"], _everything,
     "Share of all predictions that posted after every window closed."),
    ("all_messages", "between_windows", lambda r: r["between_windows"], _everything,
     "Share of all predictions that posted in a gap between windows."),
    ("all_messages", "endorsement_ideal_mean", lambda r: r["endorse_ideal"], _everything,
     "Mean share of annotators whose ideal turn is the predicted turn; a do-not-surface annotator endorses only never posting."),
    ("all_messages", "endorsement_window_mean", lambda r: r["endorse_window"], _everything,
     "Mean share of annotators whose window holds the predicted turn; a do-not-surface annotator endorses only never posting."),
    ("all_messages", "endorsement_ideal_all", lambda r: r["endorse_ideal"] == 1, _everything,
     "Every annotator endorses the output on the ideal-turn criterion."),
    ("all_messages", "endorsement_window_all", lambda r: r["endorse_window"] == 1, _everything,
     "Every annotator endorses the output on the window criterion."),

    ("paper_model_rows", "anyones_ideal_turn", lambda r: r["ideal"] or r["declined_agreed"], _everything,
     "Table 3 model-row convention: the turn is some annotator's ideal turn, or the model never posted and some annotator marked do-not-surface."),
    ("paper_model_rows", "anyones_window", lambda r: r["in_window"] or r["declined_agreed"], _everything,
     "Table 3 model-row convention: the turn is inside some annotator's window, or the model never posted and some annotator marked do-not-surface."),
    ("paper_model_rows", "unanimous_window", lambda r: r["in_unanimous"],
     lambda r: r["has_unanimous_window"],
     "Same as all_messages.unanimous_window: these messages have no do-not-surface vote, so never posting is a miss."),
    ("paper_model_rows", "premature", lambda r: r["premature"], _everything,
     "Same as all_messages.premature: share of all predictions posted before any window opened (the paper's 46.4%)."),
    ("paper_model_rows", "late", lambda r: r["late"], _everything,
     "Same as all_messages.late: share of all predictions posted after every window closed (the paper's 1.0%)."),
    ("paper_model_rows", "between_windows", lambda r: r["between_windows"], _everything,
     "Share of all predictions posted in a gap between windows."),
    ("paper_model_rows", "declined_agreed", lambda r: r["declined_agreed"], _everything,
     "Never posted, and at least one annotator marked the message do-not-surface."),
    ("paper_model_rows", "missed_entirely", lambda r: r["missed_entirely"], _everything,
     "Never posted, and no annotator marked the message do-not-surface."),
]

GROUPS = ("posted_only", "all_messages", "paper_model_rows")


def _mean(total, count):
    return total / count if count else None


def summarize(records):
    """Point value and n for every measure: {(group, name): (value, n)}."""
    summary = {}
    for group, name, value, counts, _ in MEASURES:
        values = [value(r) for r in records if counts(r)]
        summary[(group, name)] = (_mean(sum(values), len(values)), len(values))
    return summary


def _percentile(sorted_values, fraction):
    position = fraction * (len(sorted_values) - 1)
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def bootstrap_intervals(records, resamples=RESAMPLES, seed=SEED):
    """95% percentile intervals, resampling messages with replacement.

    All predictions for one message are drawn together, so several predictions
    per message (as in the human baseline) stay one unit. Returns
    {(group, name): (low, high)}, or (None, None) where a measure has no data.
    """
    message_ids = sorted({r["message_id"] for r in records})
    index = {message_id: i for i, message_id in enumerate(message_ids)}
    n = len(message_ids)
    # Per measure and message: the sum of the values and how many predictions count.
    totals = {}
    for group, name, value, counts, _ in MEASURES:
        sums, numbers = [0.0] * n, [0] * n
        for r in records:
            if counts(r):
                sums[index[r["message_id"]]] += value(r)
                numbers[index[r["message_id"]]] += 1
        totals[(group, name)] = (sums, numbers)

    rng = random.Random(seed)
    draws = {key: [] for key in totals}
    for _ in range(resamples):
        sample = rng.choices(range(n), k=n)
        for key, (sums, numbers) in totals.items():
            count = sum(map(numbers.__getitem__, sample))
            if count:
                draws[key].append(sum(map(sums.__getitem__, sample)) / count)

    intervals = {}
    for key, values in draws.items():
        values.sort()
        intervals[key] = (_percentile(values, 0.025), _percentile(values, 0.975)) if values else (None, None)
    return intervals


def score(messages, predictions, resamples=RESAMPLES, seed=SEED):
    """Score predictions and return the full result as a plain dict.

    predictions: {message_id: turn or None}, or a list of (message_id, turn or
    None) pairs when one message has several predictions.
    """
    pairs = list(predictions.items()) if isinstance(predictions, dict) else list(predictions)
    pairs.sort(key=lambda pair: pair[0])   # so the order of the input never changes the result
    unknown = sorted({message_id for message_id, _ in pairs if message_id not in messages})
    if unknown:
        raise ValueError(f"{len(unknown)} prediction ids are not in the benchmark, e.g. {unknown[0]}")
    if not pairs:
        raise ValueError("no predictions to score")
    records = [score_one(messages[message_id], turn) for message_id, turn in pairs]
    summary = summarize(records)
    intervals = bootstrap_intervals(records, resamples, seed)

    result = {
        "benchmark": {
            "messages": len(messages),
            "messages_with_unanimous_window": sum(1 for m in messages.values() if m["unanimous_window"]),
        },
        "predictions": {
            "scored": len(records),
            "messages_covered": len({r["message_id"] for r in records}),
            "posted": sum(1 for r in records if r["posted"]),
            "never_posted": sum(1 for r in records if not r["posted"]),
        },
        "bootstrap": {"resamples": resamples, "seed": seed, "unit": "message", "interval": "95% percentile"},
        "posted_only": {},
        "all_messages": {},
        "paper_model_rows": {},
        "meaning": {},
    }
    for group, name, _, _, meaning in MEASURES:
        value, n = summary[(group, name)]
        low, high = intervals[(group, name)]
        result[group][name] = {"value": value, "ci95": [low, high], "n": n}
        result["meaning"][f"{group}.{name}"] = meaning
    return result


# ---------------------------------------------------------- command line

def load_predictions(path):
    """Read {knowledge_item_id: turn or null}. A repeated id is an error."""
    def no_repeats(pairs):
        as_dict = dict(pairs)
        if len(as_dict) != len(pairs):
            raise ValueError("a prediction id appears more than once in the predictions file")
        return as_dict

    with open(path, encoding="utf-8") as f:
        predictions = json.load(f, object_pairs_hook=no_repeats)
    if not isinstance(predictions, dict):
        raise ValueError("the predictions file must be one JSON object: {knowledge_item_id: turn or null}")
    return predictions


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score PITCH timing predictions.")
    parser.add_argument("benchmark", help="path to pitch-benchmark-data.json")
    parser.add_argument("predictions", help="JSON object: knowledge_item_id -> turn number or null")
    parser.add_argument("--out", help="write the scores here instead of printing them")
    parser.add_argument("--missing", choices=["error", "never", "skip"], default="error",
                        help="a benchmark message with no prediction: stop (default), count it as never posted, or leave it out")
    parser.add_argument("--resamples", type=int, default=RESAMPLES, help="bootstrap resamples (default 2000)")
    parser.add_argument("--seed", type=int, default=SEED, help="bootstrap seed (default 0)")
    args = parser.parse_args(argv)

    messages = load_messages(args.benchmark)
    try:
        predictions = load_predictions(args.predictions)
        missing = [message_id for message_id in messages if message_id not in predictions]
        if missing and args.missing == "error":
            raise ValueError(f"{len(missing)} of {len(messages)} messages have no prediction (first: {missing[0]}). "
                             "Use --missing never or --missing skip to score anyway.")
        if args.missing == "never":
            predictions.update({message_id: None for message_id in missing})
        result = score(messages, predictions, args.resamples, args.seed)
    except ValueError as problem:
        sys.exit(f"pitch_score: {problem}")
    result["predictions"]["missing_from_file"] = len(missing)
    result["predictions"]["missing_handled_as"] = args.missing
    text = json.dumps(result, indent=1)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
