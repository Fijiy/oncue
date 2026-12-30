"""Replay the 35 follow-up fits using the original trainer, or check their splits on CPU."""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SPLIT = ROOT / "run/split.json"
DATA = ROOT / "data/pitch/pitch-benchmark-data.json"
MIX = ROOT / "run/out/chat_mix.jsonl"
FOLDS = json.loads(SPLIT.read_text())["conversation_to_fold"]
ITEMS = json.loads(DATA.read_text())
QUESTIONS = [json.loads(line) for line in MIX.read_text().splitlines()]
GROUPS = ("bce_s1", "fp_s2", "bce_s2", "inner_bce_s0", "inner_fp_s0", "blind_s0", "no_mass_s0")
JOBS = {f"{group}_f{i}": (group, i) for group in GROUPS for i in range(5)}


def prepare(name):
    group, outer = JOBS[name]
    inner = group.startswith("inner_")
    held = (outer + 1) % 5 if inner else outer
    data = [x for x in ITEMS if not inner or FOLDS[x["conversation_id"]] != outer]
    training = {x["conversation_id"] for x in data if FOLDS[x["conversation_id"]] != held}
    qa = [q for q in QUESTIONS if q["conversation_id"] in training]
    test = {x["knowledge_item_id"]: x["n_turns"] for x in data if FOLDS[x["conversation_id"]] == held}
    assert len(training) == (21 if inner else 28)
    assert all(FOLDS[c] not in (outer, held) for c in training)
    assert all(sum(q["conversation_id"] == c for q in qa) == 6 for c in training)
    flags = ["--fold", str(held), "--seed", group[-1], "--loss", "bce" if "bce" in group else "fp",
             "--eval_epochs", "last", "--save_adapter"]
    if group == "blind_s0":
        flags.append("--blind")
    if group == "no_mass_s0":
        flags.extend(["--mass_weight", "0"])
    return data, qa, test, flags


def validate(path, test):
    scores = json.loads(path.read_text())
    assert set(scores) == set(test), path
    for k, n in test.items():
        row = scores[k]
        assert len(row["z"]) == n and all(map(math.isfinite, row["z"])), (path, k)
        assert 0 <= row["mass"] <= 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["check", "all", *JOBS])
    parser.add_argument("--model", type=Path, default=HERE / "model")
    args = parser.parse_args()
    if args.job == "check":
        for name in JOBS:
            _, _, test, _ = prepare(name)
            validate(HERE / "saved" / (name + ".json"), test)
        print("Verified 35 saved folds against training, QA and evaluation splits.")
        return
    for name in JOBS if args.job == "all" else [args.job]:
        data, qa, test, flags = prepare(name)
        dest = HERE / "rerun" / name
        dest.mkdir(parents=True, exist_ok=False)
        payload, mix = dest / "items.json", dest / "qa.jsonl"
        payload.write_text(json.dumps(data))
        mix.write_text("".join(json.dumps(x) + "\n" for x in qa))
        subprocess.run([sys.executable, "-IBu", ROOT / "run/code/train.py", "--data", payload,
                        "--split", SPLIT, "--model", args.model.resolve(), "--out", dest,
                        "--chat_mix", mix, *flags], check=True)
        done = json.loads((dest / "done.json").read_text())
        count = 3 * (len(data) - len(test) + len(qa))
        if done["sequences"] != count or done["steps"] != count // 8:
            raise RuntimeError(f"Partial training in {dest}")
        validate(dest / "scores_ep3.json", test)


if __name__ == "__main__":
    main()
