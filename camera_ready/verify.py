"""Recompute the paper results offline and fail if the archived scores drift."""
import csv
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from answers import sample


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so the split and score checks are active.")
    for script, *args in [("train_folds.py", "check"), ("evidence.py",), ("decisions.py",)]:
        subprocess.run([sys.executable, "-IB", HERE / script, *args], check=True)

    results = HERE / "results"
    ev = json.loads((results / "evidence.json").read_text())
    dec = json.loads((results / "decisions.json").read_text())
    for group, expected in [("all", [47.8, 40.4, 7.4, 5.6, 9.3]),
                            ("folds_1_4", [47.0, 39.9, 7.2, 5.2, 9.2])]:
        m = ev["matched_seeds"][group]
        gap = m["fp_minus_bce_ideal"]
        values = [m["fp"]["ideal_mean"], m["bce"]["ideal_mean"], gap["mean"], *gap["ci95"]]
        assert [round(v, 1) for v in values] == expected, values
    for name, ideal in {"base": 6.4, "json": 11.6, "blind_s0": 5.2, "no_mass_s0": 49.6,
                        "cross": 42.2, "local": 10.6}.items():
        assert round(ev[name]["all"]["ideal"], 1) == ideal, name
    for name, ideal in {"fp_avg": 52.5, "bce_avg": 48.2, "base_greedy": 6.5,
                        "fp_cal": 52.1, "bce_cal": 41.4, "base_calibrated": 8.3,
                        "tfidf": 19.8, "embedding": 21.9, "logistic": 20.8}.items():
        assert round(dec[name]["all"][0], 1) == ideal, name
    print("Matched the paired intervals, ablations, transfer and all nine Table 1 rows.")

    questions = {uid: q for f in range(5) for uid, q, _ in sample(f)}
    with (HERE / "saved/qa_format.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 70 and {r["pair"] for r in rows} == set(questions)
    for r in rows:
        assert int(r["capital_question"]) == ("capital city" in questions[r["pair"]]["question"])
    shared = [r for r in rows if r["oncue_text"] == r["base_text"] == "1"]
    assert len(shared) == 18 and sum(int(r["capital_question"]) for r in shared) == 14
    assert [sum(int(r[k]) for r in rows) for k in
            ("oncue_text", "base_text", "oncue_truncated", "base_truncated")] == [69, 18, 1, 0]
    print("QA format flags: 69/70 OnCue, 18/70 base, 18 shared. Correctness is not scored here.")


if __name__ == "__main__":
    main()
