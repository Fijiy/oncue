"""Write run/split.json: 5 folds over whole conversations, stratified by scenario,
balanced by number of messages. Deterministic (seed fixed). Run once, before any training."""
import json, sys, random, collections
data_path, out_path = sys.argv[1], sys.argv[2]
SEED, K = 20261113, 5
d = json.load(open(data_path, encoding='utf-8'))
convs = collections.OrderedDict()
for it in d:
    c = convs.setdefault(it['conversation_id'], {'scenario': it['scenario'], 'n_turns': it['n_turns'], 'items': []})
    c['items'].append(it['knowledge_item_id'])
rng = random.Random(SEED)
folds = [[] for _ in range(K)]
load = [0] * K
for scen in sorted({c['scenario'] for c in convs.values()}):
    ids = sorted(cid for cid, c in convs.items() if c['scenario'] == scen)
    rng.shuffle(ids)
    ids.sort(key=lambda cid: -len(convs[cid]['items']))  # stable: big conversations first
    for cid in ids:
        # fold with the fewest conversations of this scenario so far, ties by fewest messages
        cnt = [sum(1 for x in f if convs[x]['scenario'] == scen) for f in folds]
        k = min(range(K), key=lambda i: (cnt[i], load[i], i))
        folds[k].append(cid); load[k] += len(convs[cid]['items'])
out = {
    'description': 'PITCH conversations split into 5 groups by whole conversation. Group k is the held-out '
                   'group of fold k; the model of fold k trains on the other four groups. Group 0 is the '
                   'development group used while trying approaches. Written before any training.',
    'seed': SEED, 'k': K, 'created': '2026-11-13',
    'method': 'stratified by scenario (trip/scholar), greedy balance of message counts, seeded shuffle',
    'folds': [{'fold': k, 'conversation_ids': sorted(f),
               'n_conversations': len(f),
               'n_messages': sum(len(convs[c]['items']) for c in f),
               'n_trip': sum(convs[c]['scenario'] == 'trip' for c in f),
               'n_scholar': sum(convs[c]['scenario'] == 'scholar' for c in f),
               'n_turns': sum(convs[c]['n_turns'] for c in f)} for k, f in enumerate(folds)],
    'conversation_to_fold': {c: k for k, f in enumerate(folds) for c in f},
    'message_to_fold': {m: k for k, f in enumerate(folds) for c in f for m in convs[c]['items']},
}
assert sorted(out['conversation_to_fold']) == sorted(convs) and len(out['message_to_fold']) == 384
json.dump(out, open(out_path, 'w'), indent=1)
for f in out['folds']: print({k: v for k, v in f.items() if k != 'conversation_ids'})
