"""Reproduce the secondary results from archived logits and per-candidate local decisions."""
import csv, json, math, statistics
import argparse
from pathlib import Path

d = Path(__file__).resolve().parent
root = d.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--rerun', action='store_true', help='Read new GPU fits in rerun/ and write rerun/results/')
args = parser.parse_args()
results = (d / 'rerun' if args.rerun else d) / 'results'
results.mkdir(exist_ok=True)

def fit_path(name):
    if args.rerun:
        return d / 'rerun' / name / 'scores_ep3.json'
    return d / 'saved' / (name + '.json')

cache = d / 'saved'
load = lambda f: json.loads(f.read_text())
thresholds = {'fp': [], 'bce': []}
cpu = load(cache / 'baseline_decisions.json')
fold = load(root / 'run/split.json')['message_to_fold']
items = {r['knowledge_item_id']: r for r in load(root / 'data/pitch/pitch-benchmark-data.json')}
assert len(fold) == 384 and set(fold) == set(items)
ann = {k: [t for t in r['individual_annotations'] if not t['do_not_surface']] for k, r in items.items()}

def cast(k, p):
    assert p is None or 1 <= p <= items[k]['n_turns']
    a = ann[k]
    decline = p is None and len(a) < len(items[k]['individual_annotations'])
    strict = any(t['best_turn'] == p for t in a)
    inside = p is not None and any(t['window_start'] <= p <= t['window_end'] for t in a)
    return (int(strict or decline), int(inside or decline), int(strict))

def score(rows):
    assert set(rows) == set(items)
    return {
        g: [100 * statistics.mean(t) for t in zip(*(cast(k, rows[k]) for k in fold if fold[k] in fs))]
        for g, fs in [('all', range(5)), ('folds_1_4', range(1, 5))]
    }

def trace(path, f):
    raw = load(path)
    assert set(raw) == {k for k in fold if fold[k] == f}
    assert all(len(r['z']) == items[k]['n_turns'] for k, r in raw.items())
    return {k: [1 / (1 + math.exp(-z)) for z in r['z']] for k, r in raw.items()}

def picks(h, t):
    return {k: next((i for i, v in enumerate(vals, 1) if v >= t), None) for k, vals in h.items()}

def tune(h):
    grid = [i / 1000 for i in range(1, 10)] + [i / 100 for i in range(1, 100)]
    return max(grid, key=lambda t: sum(cast(k, p)[2] for k, p in picks(h, t).items()))

out = {}
for obj in ('fp', 'bce'):
    for seed in range(3):
        key = f'{obj}_s{seed}'
        greedy = {}
        cal = {}
        for f in range(5):
            old = {'fp_s0': 'CV', 'fp_s1': 'CVs1', 'bce_s0': 'CVbce'}.get(key)
            path = root / 'run/out' / f'{old}_f{f}' / 'scores_ep3.json' if old else fit_path(f'{key}_f{f}')
            h = trace(path, f)
            greedy.update(picks(h, 0.5))
            if seed == 0:
                inner = trace(fit_path(f'inner_{obj}_s0_f{f}'), (f + 1) % 5)
                assert set(inner).isdisjoint(h)
                t = tune(inner)
                thresholds[obj].append(t)
                cal.update(picks(h, t))
        out[key] = score(greedy)
        if seed == 0:
            out[obj + '_cal'] = score(cal)
    out[obj + '_avg'] = {g: [statistics.mean(seq) for seq in zip(*(out[f'{obj}_s{s}'][g] for s in range(3)))] for g in out[key]}

for k in ('tfidf', 'embedding', 'logistic', 'base_calibrated', 'base_greedy'):
    out[k] = score(cpu[k])

with (results / 'decision_scores.csv').open('w') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(['system', 'ideal', 'window', 'strict', 'ideal_folds1to4', 'window_folds1to4', 'strict_folds1to4'])
    for k, r in out.items():
        row = [round(n, 5) for n in r['all'] + r['folds_1_4']]
        w.writerow([k] + row)
for name, data in [('decisions', out), ('thresholds', thresholds)]:
    (results / (name + '.json')).write_text(json.dumps(data, indent=2) + '\n')
