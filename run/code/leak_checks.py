"""Data-side leak checks: are held-out conversations really unseen?"""
import json, sys, hashlib, collections, re
d = json.load(open(sys.argv[1], encoding='utf-8')); split = json.load(open(sys.argv[2]))
c2f = split['conversation_to_fold']
convs = {}
for it in d:
    h = hashlib.md5(json.dumps(it['turns'], sort_keys=True).encode()).hexdigest()
    convs.setdefault(it['conversation_id'], set()).add(h)
print('conversations whose items disagree on the transcript:', sum(len(v) > 1 for v in convs.values()))
hs = collections.Counter(next(iter(v)) for v in convs.values())
print('identical transcripts under two conversation ids:', sum(c > 1 for c in hs.values()))
# turn-level overlap between conversations in different folds
turnsets = {}
for it in d:
    turnsets.setdefault(it['conversation_id'], set(t['text'].strip().lower() for t in it['turns'] if len(t['text'].split()) >= 6))
bad = 0
ids = list(turnsets)
for i in range(len(ids)):
    for j in range(i + 1, len(ids)):
        if c2f[ids[i]] != c2f[ids[j]]:
            ov = len(turnsets[ids[i]] & turnsets[ids[j]])
            if ov: bad += 1; print('  shared long turns across folds:', ids[i][:8], ids[j][:8], ov)
print('conversation pairs in different folds sharing a long turn:', bad)
# identical or near-identical messages across folds
msgs = collections.defaultdict(set)
for it in d:
    key = re.sub(r'\W+', ' ', it['neutralized_ideal_response'].lower()).strip()[:120]
    msgs[key].add(c2f[it['conversation_id']])
print('message texts (first 120 chars) appearing in more than one fold:', sum(len(v) > 1 for v in msgs.values()))
# do message texts contain turn numbers or the word "turn"?
print('messages mentioning "turn <number>":', sum(bool(re.search(r'\bturn\s+\d+', it['neutralized_ideal_response'].lower())) for it in d))
print('messages mentioning "speaker <number>":', sum(bool(re.search(r'speaker\s*\d', it['neutralized_ideal_response'].lower())) for it in d))
print('folds: messages per fold', collections.Counter(split['message_to_fold'].values()))
