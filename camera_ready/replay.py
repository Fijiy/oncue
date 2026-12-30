"""Recompute the local relevance baselines and untuned decisions on CPU."""
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'tools'))
import pitch_score as ps

DATA = ROOT / 'data/pitch/pitch-benchmark-data.json'
items = {v['knowledge_item_id']: v for v in json.loads(DATA.read_text())}
truth = ps.load_messages(DATA)
split = json.loads((ROOT / 'run/split.json').read_text())
fold = split['message_to_fold']
chat = {k: x['conversation_id'] for k, x in items.items()}
folds = set(range(5))
assert len(items) == 384 and len(set(chat.values())) == 35
assert all(fold[k] == split['conversation_to_fold'][c] for k, c in chat.items())
assert all(len({chat[k] for k in items if fold[k] == f}) == 7 for f in folds)
out = ROOT / 'run/out'
prob_grid = [x/1000 for x in range(1,10)] + [x/100 for x in range(1,100)]
lex_grid = [x/100 for x in range(4,60,2)]
traces = {}
for k, x in items.items():
    row = [t['text'] for t in x['turns']]
    assert traces.setdefault(chat[k], row) == row
    assert len(row) == x['n_turns']
assert sum(x['n_turns'] for x in items.values()) == 25729


def clean(s):
    return re.sub(r'\(https?://[^)]*\)', ' ', s).strip()


def tokens(s):
    return re.findall(r"[a-z0-9']+", clean(s.lower()))


words = {c:[tokens(t) for t in ts] for c,ts in traces.items()}


def lexical(train):
    train_chats = {chat[k] for k in train}
    df = Counter()
    n = 0
    for c in train_chats:
        for turn in words[c]:
            df.update(set(turn))
            n += 1

    def vec(seq):
        return {w: count * (math.log((n+1)/(df[w]+1))+1)
                for w,count in Counter(seq).items() if w in df}

    def cosine(a,b):
        norm = math.sqrt(sum(v*v for v in a.values()))*math.sqrt(sum(v*v for v in b.values()))
        return sum(v*b.get(w,0) for w,v in a.items())/norm if norm else 0.

    contexts = {c:[vec(t + (ts[i-1] if i else [])) for i,t in enumerate(ts)]
                for c,ts in words.items()}
    scores = {}
    for k,x in items.items():
        candidate = vec(tokens(x['neutralized_ideal_response']))
        scores[k] = np.array([cosine(candidate, v) for v in contexts[chat[k]]])
    return scores


def embed(path):
    for name,sha in [('model.onnx','6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452'),
                     ('tokenizer.json','be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037')]:
        assert hashlib.sha256((path/name).read_bytes()).hexdigest() == sha
    tok = Tokenizer.from_file(str(path/'tokenizer.json'))
    tok.enable_truncation(max_length=256)
    tok.enable_padding()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    model = ort.InferenceSession(str(path/'model.onnx'), opts, providers=['CPUExecutionProvider'])
    candidates = {k:clean(x['neutralized_ideal_response']) for k,x in items.items()}
    contexts = {c:[clean(' '.join(ts[max(0,i-1):i+1])) for i in range(len(ts))]
                for c,ts in traces.items()}
    texts = sorted(set(candidates.values()).union(*contexts.values()), key=lambda t:(len(t),t))
    vectors = {}
    for i in range(0,len(texts),32):
        batch = texts[i:i+32]
        enc = tok.encode_batch(batch)
        feed = {name: np.array([getattr(e,attr) for e in enc], dtype=np.int64)
                for name,attr in [('input_ids','ids'),('attention_mask','attention_mask'),
                                  ('token_type_ids','type_ids')]}
        hidden = model.run(None,feed)[0]
        mask = feed['attention_mask'][:,:,None]
        pooled = (hidden*mask).sum(axis=1)/mask.sum(axis=1)
        pooled /= np.linalg.norm(pooled,axis=1,keepdims=True)
        assert np.isfinite(pooled).all()
        vectors.update(zip(batch,pooled))
    return {k:np.asarray([vectors[t] @ vectors[v] for t in contexts[chat[k]]])
            for k,v in candidates.items()}


def select(group):
    return [k for k in items if fold[k] in group]


def predict(scores, keys, threshold):
    preds = {}
    for k in keys:
        above = np.flatnonzero(scores[k] >= threshold)
        preds[k] = int(above[0])+1 if len(above) else None
    return preds


def tune(scores, keys, grid):
    def hits(th):
        p = predict(scores,keys,th)
        return sum(t in truth[k]['ideal_turns'] for k,t in p.items())
    return max(grid,key=hits)


def logistic(lex,sem,train,test):
    assert set(map(chat.get,train)).isdisjoint(map(chat.get,test))
    def features(k):
        return np.column_stack((lex[k],sem[k],np.log(np.arange(1,len(sem[k])+1))))
    X = np.vstack([features(k) for k in train])
    y = [int(t in truth[k]['ideal_turns']) for k in train for t in range(1,len(sem[k])+1)]
    model = make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=0))
    model.fit(X,y)
    return {k:model.predict_proba(features(k))[:,1] for k in test}


def saved(prefix,ep):
    scores = {}
    for f in sorted(folds):
        rows = json.loads((out/f'{prefix}_f{f}'/f'scores_ep{ep}.json').read_text())
        assert set(rows) == set(select({f}))
        for k,v in rows.items():
            z = np.array(v['z'])
            assert len(z) == items[k]['n_turns']
            scores[k] = 1/(1+np.exp(-z))
    return scores


def collect(path):
    sem = embed(path)
    base = saved('CV',0)
    predictions, thresholds, local = {}, {}, {}
    for f in sorted(folds):
        train, test = select(folds-{f}), select({f})
        lex = lexical(train)
        inner = {}
        for v in sorted(folds-{f}):
            tr = select(folds-{f,v})
            inner.update(logistic(lexical(tr),sem,tr,select({v})))
        assert set(inner) == set(train)
        outer = logistic(lex,sem,train,test)
        local.update({k:v.tolist() for k,v in outer.items()})
        for name,cal,score,grid in [
            ('tfidf',lex,lex,lex_grid),('embedding',sem,sem,[i/100 for i in range(101)]),
            ('logistic',inner,outer,prob_grid),
            ('base_calibrated',base,base,prob_grid)]:
            th = tune(cal,train,grid)
            thresholds.setdefault(name,[]).append(th)
            predictions.setdefault(name,{}).update(predict(score,test,th))
        print('Completed fold',f)
    predictions['base_greedy'] = predict(base, items, .5)
    return predictions, thresholds, local


if __name__ == '__main__':
    predictions, thresholds, local = collect(Path(sys.argv[1]))
    saved = HERE / 'saved'
    for name, actual in [('baseline_decisions', predictions), ('baseline_thresholds', thresholds)]:
        reference = json.loads((saved / (name + '.json')).read_text())
        if actual != reference:
            raise ValueError(f'{name} differs from the archived replay')
    ref = json.loads((saved / 'local.json').read_text())
    assert set(local) == set(ref) == set(items)
    for k in items:
        np.testing.assert_allclose(local[k], ref[k], atol=1e-6, rtol=1e-5)
    print('Verified all local probabilities, thresholds and 5 x 384 decisions.')
