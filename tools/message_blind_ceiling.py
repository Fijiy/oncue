"""Upper bound on PITCH for any timing policy that never sees the candidate message.

A message-blind policy observes only the conversation transcript, so it must assign the same
posting turn (or silence) to every candidate message of a conversation. Even with hindsight of
the full conversation and participant annotations, its per-conversation best action is bounded.

Run:
    python3 -I tools/message_blind_ceiling.py data/pitch/pitch-benchmark-data.json
"""
import collections
import json
import statistics
import sys

data = json.load(open(sys.argv[1], encoding="utf-8"))
chats = collections.defaultdict(list)
for item in data:
    chats[item["conversation_id"]].append(item)

ideal_strict = window_strict = 0
ideal_paper = window_paper = 0
spans = []
for items in chats.values():
    n = items[0]["n_turns"]
    best_i = best_w = 0
    for t in range(1, n + 1):
        i = sum(t in set(it["ground_truth"]["accepted_best_turns"]) for it in items)
        w = sum(any(a <= t <= b for a, b in it["ground_truth"]["acceptable_windows"]) for it in items)
        best_i, best_w = max(best_i, i), max(best_w, w)
    ideal_strict += best_i
    window_strict += best_w
    # Under PITCH's paper-rows convention, staying silent on a conversation credits items with >=1 do-not-surface vote
    dns_hits = sum(
        any(a["do_not_surface"] for a in it["individual_annotations"]) for it in items
    )
    ideal_paper += max(best_i, dns_hits)
    window_paper += max(best_w, dns_hits)
    cons = [
        it["ground_truth"]["consensus_best_turn"]
        for it in items
        if it["ground_truth"].get("consensus_best_turn")
    ]
    if len(cons) > 1:
        spans.append((max(cons) - min(cons)) / n)

out = {
    "chats": len(chats),
    "messages": len(data),
    "messages_per_chat_median": statistics.median(len(v) for v in chats.values()),
    "ceiling_ideal_turn_pct": round(100 * ideal_strict / len(data), 1),
    "ceiling_in_window_pct": round(100 * window_strict / len(data), 1),
    "ceiling_ideal_turn_paper_rows_pct": round(100 * ideal_paper / len(data), 1),
    "ceiling_in_window_paper_rows_pct": round(100 * window_paper / len(data), 1),
    "median_spread_of_ideal_turns_within_chat_as_share_of_length": round(statistics.median(spans), 2),
}
print(json.dumps(out, indent=1))
