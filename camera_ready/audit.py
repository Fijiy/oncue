"""Independent replay from annotations and raw fold predictions. Standard library only."""
import csv
import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "run/out"
SAVED = HERE / "saved"
DATA = ROOT / "data/pitch/pitch-benchmark-data.json"
SPLIT = ROOT / "run/split.json"
ORIGINAL = {("fp", 0): "CV", ("fp", 1): "CVs1", ("bce", 0): "CVbce"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dataset():
    # Compare to the upstream files at the revision in AUDIT.md.
    for path, digest in [
        (DATA, "02684a4355eb3bf716fe157a66330d2241233504ebe630b8870f263e08a14471"),
        (DATA.with_name("human-baseline-data.csv"),
         "11b262e5dc5aa0b5bf19eb832b2974013c696da7cddc9ad8d1a7ccef71da5ae3"),
    ]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
    split = read(SPLIT)
    with tempfile.TemporaryDirectory() as tmp:
        regenerated = Path(tmp) / "split.json"
        subprocess.run([sys.executable, "-IB", ROOT / "run/code/make_split.py", DATA, regenerated],
                       check=True, stdout=subprocess.DEVNULL)
        assert read(regenerated) == split
    folds = split["conversation_to_fold"]
    items, transcripts = {}, {}
    counts = Counter()
    for row in read(DATA):
        uid, cid = row["knowledge_item_id"], row["conversation_id"]
        assert uid not in items and folds[cid] == split["message_to_fold"][uid]
        items[uid] = row
        turns = row["turns"]
        assert transcripts.setdefault(cid, turns) == turns
        n = row["n_turns"]
        assert [t["turn_number"] for t in turns] == list(range(1, n+1))
        speakers = {t["speaker"] for t in turns}
        votes, gt = row["individual_annotations"], row["ground_truth"]
        assert speakers == {v["annotator_name"] for v in votes}
        assert len({v["annotator_id"] for v in votes}) == len(votes) == gt["n_distinct_annotators"]
        assert len(votes) == len(speakers) and sum(v["is_author"] for v in votes) == 1
        best, windows = set(), []
        for v in votes:
            s, t, e = v["window_start"], v["best_turn"], v["window_end"]
            if v["do_not_surface"]:
                assert s is t is e is None
                counts["silence_votes"] += 1
            else:
                assert 1 <= s <= t <= e <= n
                best.add(t)
                windows.append([s, e])
                counts["placements"] += 1
        assert best and not gt["do_not_surface"]
        assert sorted(best) == gt["accepted_best_turns"] and gt["consensus_best_turn"] in best
        assert sorted(windows) == sorted(gt["acceptable_windows"])
        assert gt["union_window_start"] == min(s for s, e in windows)
        assert gt["union_window_end"] == max(e for s, e in windows)
        assert gt["n_place"] == len(windows) and gt["n_dns"] == len(votes) - len(windows)
        counts["disputed_items"] += int(gt["n_dns"] > 0)
    assert len(items) == 384 and len(transcripts) == 35
    assert set(folds) == set(transcripts) and set(split["message_to_fold"]) == set(items)
    assert Counter(folds.values()) == {f: 7 for f in range(5)}
    for field in ("neutralized_ideal_response", "raw_ideal_response"):
        assert len({normalize(row[field]) for row in items.values()}) == 384
    assert sum(row["n_turns"] for row in items.values()) == 25729
    assert Counter(row["ground_truth"]["n_distinct_annotators"] for row in items.values()) == {2: 115, 3: 215, 4: 54}
    assert counts == dict(placements=1047, silence_votes=44, disputed_items=37)
    assert len({tuple(t["text"] for t in ts) for ts in transcripts.values()}) == 35
    assert sum(map(len, transcripts.values())) == 2194
    sizes = Counter(len({t["speaker"] for t in ts}) for ts in transcripts.values())
    assert sizes == {2: 13, 3: 18, 4: 4}
    print("Chats by speaker count:", dict(sorted(sizes.items())), dict(counts))
    return items, folds


def normalize(text):
    return " ".join(text.casefold().split())


def check_answers(folds):
    mix = [json.loads(line) for line in (OUT / "chat_mix.jsonl").read_text().splitlines()]
    assert Counter(q["conversation_id"] for q in mix) == {c: 6 for c in folds}
    with (SAVED / "qa_format.csv").open() as stream:
        paired = {r["pair"]: r for r in csv.DictReader(stream)}
    assert len(paired) == 70
    total, paired_counts, repeated_wordings = Counter(), Counter(), Counter()
    for f in range(5):
        train = [q for q in mix if folds[q["conversation_id"]] != f]
        test = [q for q in mix if folds[q["conversation_id"]] == f]
        assert len(train) == 168 and len(test) == 42
        raw = {q["question"] for q in train}
        wording = {normalize(q) for q in raw}
        refs = {normalize(q["answer"]) for q in train}
        joint = {(normalize(q["question"]), normalize(q["answer"])) for q in train}
        archive = read(OUT / f"chat_CV_f{f}.json")
        assert archive["fold"] == f
        stats = Counter()
        for q, r in zip(test, archive["addressed"], strict=True):
            assert all(q[k] == r[k] for k in ("conversation_id", "k", "question"))
            assert q["answer"] == r["reference"]
            text = r["reply"].split()
            free = bool(text) and text[0] not in {"WAIT", "POST"}
            assert free == (not r["bare_wait_or_post"])
            w, ref = normalize(q["question"]), normalize(q["answer"])
            repeat = w in wording
            if repeat:
                repeated_wordings[w] += 1
            stats.update(raw=int(q["question"] in raw), repeated=int(repeat),
                         repeated_ref=int(ref in refs), repeated_pair=int((w, ref) in joint),
                         free=int(free), unseen_text=int(not repeat and free))
            if not free:
                stats[r["reply"].strip()] += 1
        print(f"Fold {f}: {stats['repeated']} normalized repeats, "
              f"{stats['unseen_text']}/{len(test)-stats['repeated']} free-text after exclusion")
        total.update(stats)

        # Recreate the selection, independently of the answer-generation module.
        rng = random.Random(3065 + f)
        selected = []
        for c in sorted({q["conversation_id"] for q in test}):
            selected.extend(rng.sample([q for q in test if q["conversation_id"] == c], 2))
        for i, q in enumerate(selected):
            flags = paired[f"{f}-{i:02}"]
            assert int(flags["capital_question"]) == ("capital city" in q["question"])
            if normalize(q["question"]) not in wording:
                paired_counts.update(n=1, tuned=int(flags["oncue_text"]), base=int(flags["base_text"]))
    assert total == dict(raw=35, repeated=38, repeated_ref=7, repeated_pair=4,
                         free=208, unseen_text=170, POST=1, WAIT=1), total
    assert paired_counts == dict(n=55, tuned=54, base=4), paired_counts
    assert len(repeated_wordings) == 4
    assert sum(v for k, v in repeated_wordings.items() if "capital city of australia" in k) == 31
    assert sum(v for k, v in repeated_wordings.items() if "capital city of iceland" in k) == 7
    print("Original QA:", dict(total), "Paired flags after exclusion:", dict(paired_counts))


def score_file(obj, seed, f):
    old = ORIGINAL.get((obj, seed))
    if old:
        return OUT / f"{old}_f{f}" / "scores_ep3.json"
    return SAVED / f"{obj}_s{seed}_f{f}.json"


def backward(row, logits):
    # Expected credit if we arrive at this turn without posting yet.
    gt = row["ground_truth"]
    ideals = set(gt["accepted_best_turns"])
    window = {t for s, e in gt["acceptable_windows"] for t in range(s, e+1)}
    dns = int(gt["n_dns"] > 0)
    values = [dns, 0, dns, 0, 1]
    for t in range(len(logits), 0, -1):
        z = logits[t-1]
        assert math.isfinite(z)
        p = 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
        now = (t in ideals, t in ideals, t in window, t < min(window), 0)
        values = [p * post + (1-p) * wait for post, wait in zip(now, values)]
    return values


def interval(delta, items):
    by_chat = defaultdict(list)
    for uid, x in delta.items():
        by_chat[items[uid]["conversation_id"]].append(x)
    groups = [by_chat[c] for c in sorted(by_chat)]
    rng = random.Random(0)
    draws = []
    for _ in range(2000):
        pooled = [x for _ in groups for x in groups[rng.randrange(len(groups))]]
        draws.append(100 * math.fsum(pooled) / len(pooled))
    draws.sort()
    return [draws[50], draws[-51]]


def check_runs(items, folds):
    metrics = ("ideal", "strict", "window", "premature", "never")
    scores = {}
    with (HERE / "results/matched_runs.csv").open() as stream:
        manifest = list(csv.DictReader(stream))
    assert len(manifest) == 30
    by_run = {(m["objective"], int(m["seed"]), int(m["fold"])): m for m in manifest}
    config = read(OUT / "CV_f0/args.json")
    ignored = {"out", "loss", "fold", "seed", "eval_epochs", "save_adapter", "tiny_mmlu"}
    # Build all estimates before reading any aggregate results.
    for obj in ("fp", "bce"):
        for seed in range(3):
            result = {}
            for f in range(5):
                expected = {k for k, row in items.items() if folds[row["conversation_id"]] == f}
                path = score_file(obj, seed, f)
                traces = read(path)
                assert set(traces) == expected
                meta = by_run[obj, seed, f]
                assert meta["path"] == str(path.relative_to(ROOT))
                assert meta["gpu"] == ("RTX 5090" if (obj, seed) in ORIGINAL else "A100")
                assert meta["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest(), path
                assert int(meta["items"]) == len(traces)
                assert int(meta["turns"]) == sum(len(r["z"]) for r in traces.values())
                if (obj, seed) in ORIGINAL:
                    a = read(path.with_name("args.json"))
                    done = read(path.with_name("done.json"))
                    assert (a["loss"], a["seed"], a["fold"]) == (obj, seed, f)
                    assert all(a[k] == config[k] for k in config if k not in ignored)
                    assert a["chat_mix"] and not a["blind"] and not a["limit_train"]
                    assert (a["epochs"], a["accum"], a["lr"], a["mass_weight"]) == (3, 8, 0.0002, 0.2)
                    n = (len(items) - len(expected) + 168) * 3
                    assert (done["sequences"], done["steps"]) == (n, n // 8)
                for k, r in traces.items():
                    assert len(r["z"]) == items[k]["n_turns"]
                    result[k] = backward(items[k], r["z"])
            assert set(result) == set(items)
            scores[obj, seed] = result

    reference = read(HERE / "results/evidence.json")
    for label, keys in [("all", list(items)),
                        ("folds_1_4", [k for k in items if folds[items[k]["conversation_id"]] != 0])]:
        means = {}
        for obj in ("fp", "bce"):
            seed_values = []
            for seed in range(3):
                run = scores[obj, seed]
                values = [100 * statistics.mean(run[k][i] for k in keys) for i in range(len(metrics))]
                for name, value in zip(metrics, values):
                    assert abs(value - reference[f"{obj}_s{seed}"][label][name]) < 1e-6
                seed_values.append(values[0])
            means[obj] = statistics.mean(seed_values)
            ref = reference["matched_seeds"][label][obj]
            assert abs(means[obj] - ref["ideal_mean"]) < 1e-6
            assert abs(statistics.stdev(seed_values) - ref["seed_sd"]) < 1e-6
            print(label, obj, [round(v, 4) for v in seed_values], "mean", round(means[obj], 4))
        delta = {k: statistics.mean(scores["fp", s][k][0] - scores["bce", s][k][0]
                                    for s in range(3)) for k in keys}
        gap = means["fp"] - means["bce"]
        ci = interval(delta, items)
        ref = reference["matched_seeds"][label]["fp_minus_bce_ideal"]
        assert abs(gap - ref["mean"]) < 1e-6
        assert all(abs(a-b) < 1e-6 for a, b in zip(ci, ref["ci95"], strict=True))
        print(label, "gain", round(gap, 4), "95% CI", [round(v, 4) for v in ci])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("This audit requires Python assertions.")
    items, folds = dataset()
    check_answers(folds)
    check_runs(items, folds)
