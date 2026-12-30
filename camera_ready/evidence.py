"""Score all archived turn sequences: 6-category decomposition, conversation-bootstrap CIs, and endorsements."""
import argparse
from pathlib import Path
from statistics import mean, stdev
import json, math, csv, random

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

read = lambda p: json.loads(p.read_text())
out = root / 'run/out'
saved = d / 'saved'
data = {v['knowledge_item_id']: v for v in read(root / 'data/pitch/pitch-benchmark-data.json')}
fold = read(root / 'run/split.json')['message_to_fold']
old_res = read(root / 'run/results.json')
chat_folds = read(root / 'run/split.json')['conversation_to_fold']
assert len(data) == 384 and set(data) == set(fold)
assert len(chat_folds) == 35 and all(list(chat_folds.values()).count(i) == 7 for i in range(5))
assert all(chat_folds[x['conversation_id']] == fold[k] for k,x in data.items())

def probs(rows):
    return {k: [1 / (1 + math.exp(-v)) if v > -50 else 0.0 for v in row['z']] for k, row in rows.items()}

def collect_out(pattern):
    h = {}
    for f in sorted(out.glob(pattern)):
        r = probs(read(f))
        if f.parent.name.startswith('CV'):
            held = int(f.parent.name[-1])
            assert set(r) == {k for k, v in fold.items() if v == held}
        assert not set(h) & set(r)
        h.update(r)
    return h

def collect_colab(prefix):
    h = {}
    for f in range(5):
        r = probs(read(fit_path(f'{prefix}_f{f}')))
        assert set(r) == {k for k, v in fold.items() if v == f}
        h.update(r)
    return h

def score_message(k, p):
    x = data[k]
    n_turns = x['n_turns']
    assert len(p) == n_turns and all(0 <= v <= 1 for v in p), (k, len(p), n_turns)
    a = x['individual_annotations']
    votes = [t for t in a if not t['do_not_surface']]
    first_open = min(z['window_start'] for z in votes)
    last_close = max(z['window_end'] for z in votes)
    s = 1.0
    hit = win = early = late = between = idealshare = winshare = relpos_num = 0.0
    for t, v in enumerate(p, 1):
        b = sum(z['best_turn'] == t for z in votes)
        w = sum(z['window_start'] <= t <= z['window_end'] for z in votes)
        m = s * v
        is_hit = bool(b)
        is_win = bool(w)
        is_early = t < first_open
        is_late = t > last_close
        is_between = not (is_win or is_early or is_late)
        hit += m * is_hit
        win += m * is_win
        early += m * is_early
        late += m * is_late
        between += m * is_between
        idealshare += m * b / len(a)
        winshare += m * w / len(a)
        relpos = (t - 1) / (n_turns - 1) if n_turns > 1 else 0.0
        relpos_num += m * relpos
        s *= 1 - v
    credit = s * (len(votes) < len(a))
    win_nonideal = win - hit
    # Verify exact 6-category partition sums to 1.0 per message
    total6 = hit + win_nonideal + between + early + late + s
    assert abs(total6 - 1.0) < 1e-11, (k, total6)
    return {
        'ideal': hit + credit,
        'strict': hit,
        'window': win + credit,
        'win_nonideal': win_nonideal,
        'between': between,
        'premature': early,
        'late': late,
        'never': s,
        'endorse': idealshare,
        'endorse_window': winshare,
        'relpos_num': relpos_num,
        'posted_prob': 1.0 - s,
    }

def chat_boot(per_msg_val, keys=None, seed=0, R=2000):
    ks = list(per_msg_val) if keys is None else [k for k in per_msg_val if k in keys]
    chats = {}
    for k in ks:
        chats.setdefault(data[k]['conversation_id'], []).append(per_msg_val[k])
    groups_list = [(sum(chats[c]), len(chats[c])) for c in sorted(chats)]
    rng = random.Random(seed)
    samples = []
    for _ in range(R):
        draws = [rng.choice(groups_list) for _ in groups_list]
        samples.append(100.0 * sum(a for a, _ in draws) / sum(b for _, b in draws))
    samples.sort()
    return [samples[50], samples[1949]]

groups = {'all': range(5), 'folds_1_4': range(1, 5), **{f'fold_{i}': [i] for i in range(5)}}
METRIC_NAMES = ('ideal', 'strict', 'window', 'win_nonideal', 'between', 'premature', 'late', 'never', 'endorse', 'endorse_window')

def agg_records(recs, with_ci=False):
    res = {}
    for g, grp in groups.items():
        ks = [k for k in recs if fold[k] in grp]
        if not ks:
            continue
        d_g = {name: 100.0 * mean(recs[k][name] for k in ks) for name in METRIC_NAMES}
        # Verify 6 categories sum to 100.0
        s6 = d_g['strict'] + d_g['win_nonideal'] + d_g['between'] + d_g['premature'] + d_g['late'] + d_g['never']
        assert abs(s6 - 100.0) < 1e-8, (g, s6)
        tot_posted = sum(recs[k]['posted_prob'] for k in ks)
        if tot_posted > 0:
            d_g['relpos_posted'] = 100.0 * sum(recs[k]['relpos_num'] for k in ks) / tot_posted
        if with_ci and g in ('all', 'folds_1_4'):
            d_g['ideal_chat_ci95'] = chat_boot({k: recs[k]['ideal'] for k in ks})
            d_g['window_chat_ci95'] = chat_boot({k: recs[k]['window'] for k in ks})
            d_g['strict_chat_ci95'] = chat_boot({k: recs[k]['strict'] for k in ks})
        res[g] = d_g
    return res

# Load raw per-turn probability traces for EVERY local system
json_probs = probs({k: {'z': v} for k, v in read(out / 'zeroshot_pitch_base_allturns.json')['decisions'].items()})
cut = read(out / 'zeroshot_pitch_base_allturns.json')['cutoff']
for k, p in json_probs.items():
    if len(p) < data[k]['n_turns']:
        assert math.prod(1 - v for v in p) < cut
        p.extend([0.0] * (data[k]['n_turns'] - len(p)))

# Wrong-message control: CVshuffle_f* stores z longer or shorter if shuffled prompt had message from another chat, slice to n_turns
wrong_raw = {}
for f in sorted(out.glob('CVshuffle_f?/scores_ep3.json')):
    for k, row in read(f).items():
        wrong_raw[k] = [1 / (1 + math.exp(-v)) if v > -50 else 0.0 for v in row['z'][:data[k]['n_turns']]]

traces = {
    'fp_s0': collect_out('CV_f?/scores_ep3.json'),
    'fp_s1': collect_out('CVs1_f?/scores_ep3.json'),
    'fp_s2': collect_colab('fp_s2'),
    'bce_s0': collect_out('CVbce_f?/scores_ep3.json'),
    'bce_s1': collect_colab('bce_s1'),
    'bce_s2': collect_colab('bce_s2'),
    'blind_s0': collect_colab('blind_s0'),
    'no_mass_s0': collect_colab('no_mass_s0'),
    'wrong_s0': wrong_raw,
    'local': read(saved / 'local.json'),
    'base': collect_out('CV_f?/scores_ep0.json'),
    'json': json_probs,
    'cross': collect_out('XT_train_*/scores_ep3.json'),
}
assert all(set(x) == set(data) for x in traces.values())

per_msg = {name: {k: score_message(k, p) for k, p in tr.items()} for name, tr in traces.items()}

# 3-seed averaged per-message expected records for fp and bce
for obj in ('fp', 'bce'):
    per_msg[obj] = {}
    for k in data:
        per_msg[obj][k] = {
            m: mean(per_msg[f'{obj}_s{i}'][k][m] for i in range(3))
            for m in (*METRIC_NAMES, 'relpos_num', 'posted_prob')
        }

mix_traces = collect_out('XT_control_?/scores_ep3.json')
assert set(mix_traces) == set(collect_out('XT_train_scholar_test_trip/scores_ep3.json'))
per_msg['mix'] = {k: score_message(k, p) for k, p in mix_traces.items()}
per_msg['trip'] = {k: per_msg['fp_s0'][k] for k in mix_traces}
per_msg['trip_xt'] = {k: per_msg['cross'][k] for k in mix_traces}

dns = {k for k, x in data.items() if any(t['do_not_surface'] for t in x['individual_annotations'])}
per_msg['dns'] = {k: per_msg['fp_s0'][k] for k in data if k in dns}
per_msg['other'] = {k: per_msg['fp_s0'][k] for k in data if k not in dns}

a = {
    name: agg_records(recs, with_ci=(len(recs) == 384))
    for name, recs in per_msg.items()
}

# Preserve the pairing of all fitted models within each resampled conversation.
a['matched_seeds'] = {}
for g in ('all', 'folds_1_4'):
    delta = {k: per_msg['fp'][k]['ideal'] - per_msg['bce'][k]['ideal']
             for k in data if fold[k] in groups[g]}
    stats = {}
    for obj in ('fp', 'bce'):
        scores = [a[f'{obj}_s{i}'][g]['ideal'] for i in range(3)]
        stats[obj] = dict(ideal_mean=mean(scores), seed_sd=stdev(scores), seeds=scores)
    stats['fp_minus_bce_ideal'] = dict(mean=100*mean(delta.values()), ci95=chat_boot(delta))
    a['matched_seeds'][g] = stats
    print(g, 'paired gain and 95% interval', stats['fp_minus_bce_ideal'])

# Reconcile wrong_s0 and relative position with run/results.json
assert round(a['wrong_s0']['all']['never'], 1) == old_res['sampled']['control_wrong_message_cv']['all_messages']['never_posted']['value']
assert round(a['fp_s0']['all']['relpos_posted'], 1) == old_res['sampled']['oncue_cv']['posted_only']['relative_position_mean']

# Published 28-config 6-category replay breakdown reconstructed from PITCH Figure 4 vector widths (tools/SCORER_CHECK.md; rounded to 3 decimals, raw predictions unreleased)
pub_6 = [18.612, 31.463, 0.354, 46.389, 0.996, 0.437 + 1.750]
assert abs(sum(pub_6) - 100.0) < 0.01
a['published_6cat'] = dict(zip(['strict', 'win_nonideal', 'between', 'premature', 'late', 'never'], pub_6))
a['published_6cat']['raw_sum'] = round(sum(pub_6), 6)
a['published_6cat']['source'] = 'PITCH Figure 4 vector widths via tools/SCORER_CHECK.md (rounded 3dp; raw predictions unreleased)'
a['published_6cat']['window'] = old_res['published']['replay_28_configurations']['window']
a['published_6cat']['ideal'] = old_res['published']['replay_28_configurations']['ideal']

# Derive and verify Prolific lay-human replay counts directly from data/pitch/human-baseline-data.csv
with (root / 'data/pitch/human-baseline-data.csv').open(newline='', encoding='utf-8') as f:
    lay_rows = list(csv.DictReader(f))
lay_decisions = len(lay_rows)
lay_declined = sum(r['selection_status'] == 'marked_not_relevant' for r in lay_rows)
lay_placed_rows = [r for r in lay_rows if r['selection_status'] == 'placed_at_turn']
lay_placements = len(lay_placed_rows)
assert lay_decisions == 330 and lay_declined == 30 and lay_placements == 300
assert lay_placements + lay_declined == lay_decisions
lay_hits = sum(
    int(r['turn_selected']) in {int(tok) for tok in r['annotator_best_turns'].split(';') if tok}
    for r in lay_placed_rows
)
assert lay_hits == 71
lay_ideal_pct = 100.0 * lay_hits / lay_placements
assert round(lay_ideal_pct, 1) == old_res['published']['lay_humans_replay']['ideal'] == 23.7

a['count'] = {
    'dns': len(dns),
    'votes': sum(t['do_not_surface'] for x in data.values() for t in x['individual_annotations']),
    'chats': len(set(x['conversation_id'] for x in data.values())),
    'messages': len(data),
    'select': sum(f == 0 for f in fold.values()),
    'held': sum(f != 0 for f in fold.values()),
    'trip': len(mix_traces),
    'a': len(collect_out('XT_control_A/scores_ep3.json')),
    'b': len(collect_out('XT_control_B/scores_ep3.json')),
    'lay_decisions': lay_decisions,
    'lay_declined': lay_declined,
    'lay_placements': lay_placements,
    'lay_hits': lay_hits,
}

v = 'bc635b60-959d-4fe3-a4a7-b77a5348f8de'
x = data[v]
t = min(z['window_start'] for z in x['individual_annotations'] if not z['do_not_surface'])
s = lambda p, n: math.prod(1 - z for z in p[:n])
h_s0 = traces['fp_s0']
a['fig'] = dict(
    T=len(h_s0[v]),
    open=t,
    early=1 - s(h_s0[v], t - 1),
    early_base=1 - s(traces['base'][v], t - 1),
    at_open=s(h_s0[v], t - 1) * h_s0[v][t - 1],
    peak=max(range(1, len(h_s0[v]) + 1), key=lambda j: s(h_s0[v], j - 1) * h_s0[v][j - 1]),
)
j = a['fig']['peak']
a['fig']['at_peak'] = s(h_s0[v], j - 1) * h_s0[v][j - 1]
a['endorsement'] = {k: a['fp_s0']['all'][k] / (1 - a['fp_s0']['all']['never'] / 100) for k in ('endorse', 'endorse_window')}

ideal = []
window = []
for m in data.values():
    people = m['individual_annotations']
    assert len(people) > 1
    for person in people:
        if person['do_not_surface']:
            continue
        t_p = person['best_turn']
        others = [p for p in people if p is not person and not p['do_not_surface']]
        ideal.append(sum(p['best_turn'] == t_p for p in others) / (len(people) - 1))
        window.append(sum(p['window_start'] <= t_p <= p['window_end'] for p in others) / (len(people) - 1))
a['participants'] = {'ideal': 100 * mean(ideal), 'window': 100 * mean(window), 'placements': len(ideal)}

with (results / 'folds.csv').open('w') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(['system', 'subset', 'messages', 'ideal', 'strict', 'window', 'win_nonideal', 'between', 'premature', 'late', 'never'])
    for k in ('json', 'base', 'local', 'fp', 'bce', 'fp_s0', 'fp_s1', 'fp_s2', 'bce_s0', 'bce_s1', 'bce_s2', 'blind_s0', 'no_mass_s0', 'wrong_s0', 'cross'):
        for g, fs in groups.items():
            w.writerow([k, g, sum(v in fs for v in fold.values())] + [round(a[k][g][m], 5) for m in ('ideal', 'strict', 'window', 'win_nonideal', 'between', 'premature', 'late', 'never')])

def rounded(value):
    if isinstance(value, dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return round(value, 7) if isinstance(value, float) else value

(results / 'evidence.json').write_text(json.dumps(rounded(a), indent=2, allow_nan=False) + '\n')
for k in ('json', 'base', 'local', 'wrong_s0', 'blind_s0', 'bce', 'no_mass_s0', 'fp_s0', 'fp'):
    d_all = a[k]['all']
    ci = d_all['ideal_chat_ci95']
    c6 = [round(d_all[m], 1) for m in ('strict', 'win_nonideal', 'between', 'premature', 'late', 'never')]
    rp = round(d_all.get('relpos_posted', 0.0), 1)
    print(f"{k:12s} Ideal={d_all['ideal']:5.1f} [{ci[0]:4.1f}, {ci[1]:4.1f}]  F1-4={a[k]['folds_1_4']['ideal']:5.1f}  Win={d_all['window']:5.1f}  6cat={c6}  relpos={rp:4.1f}")
