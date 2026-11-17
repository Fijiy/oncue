"""Prepare data subsets for the size-matched cross-scenario control runs (XT_control_A/B)
from data/pitch/pitch-benchmark-data.json and the frozen splits in run/out/xt_control/.

Run from repository root before training XT_control_A and XT_control_B:
    python3 -I run/code/make_cross_topic_splits.py
"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA_PATH = os.path.join(ROOT, "data", "pitch", "pitch-benchmark-data.json")
XT_DIR = os.path.join(ROOT, "run", "out", "xt_control")

data = json.load(open(DATA_PATH, encoding="utf-8"))
scen_split = json.load(open(os.path.join(ROOT, "run", "split_scenario.json"), encoding="utf-8"))
assert len(scen_split["conversation_to_fold"]) == 35 and len(scen_split["message_to_fold"]) == 384

for tag in ("A", "B"):
    sp = json.load(open(os.path.join(XT_DIR, f"split_ctrl{tag}.json"), encoding="utf-8"))
    keep = set(sp["conversation_to_fold"])
    sub = [it for it in data if it["conversation_id"] in keep]
    out_p = os.path.join(XT_DIR, f"data_ctrl{tag}.json")
    json.dump(sub, open(out_p, "w", encoding="utf-8"))
    n_test = sum(1 for c, f in sp["conversation_to_fold"].items() if f == 0)
    n_train = sum(1 for c, f in sp["conversation_to_fold"].items() if f == 1)
    print(f"wrote {out_p}: {len(sub)} messages across {len(keep)} chats ({n_train} train, {n_test} test)")
