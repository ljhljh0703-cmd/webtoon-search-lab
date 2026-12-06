# 인기순 기준선과 시스템 6개를 시험용, 비인기작 질의로 평가하고 유형별 표와 실패 사례를 남긴다
import pickle, json, numpy as np, pandas as pd, lightgbm as lgb
import engine as E

rows = pickle.load(open('scores.pkl', 'rb'))
N = E.N

def norm(x):
    x = np.asarray(x, float); lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)

def systems(r):
    s = r['s']; ko = E.is_ko(r['Q']['q'])
    out = {}
    out['0 인기순만'] = E.LOGPOP.copy()
    out['1 키워드(BM25)'] = s['bm25']
    out['2 제목 보정'] = s['title']
    out['3 의미 검색(e5-small)'] = s['e5']
    out['4 결합(RRF: 1+2+3)'] = E.rrf([s['bm25'], s['title'], s['e5']])
    # 5 질의 해석: 제목 의도면 제목 채널 우선, 아니면 사전 확장 키워드와 태그 일치를 결합에 추가
    # 태그 일치 채널은 동점을 인기순으로 푼다. 인기작을 먼저 보여주는 신호를 일부러 넣었다
    base = E.rrf([s['bm25_x'], s['title_hy'], s['e5'], s['tagm'] + 1e-6 * E.LOGPOP])
    if s['title_hy'].max() >= 90:
        base = base + 10 * (s['title_hy'] >= s['title_hy'].max() - 1e-9)
    out['5 결합 + 질의 해석'] = base
    return out

FEATS = ['bm25', 'bm25_x', 'title', 'title_hy', 'e5', 'tagm']
def feat_matrix(r, cand):
    s = r['s']; ko = float(E.is_ko(r['Q']['q']))
    cols = [norm(s[f])[cand] for f in FEATS] + [E.LOGPOP[cand] / E.LOGPOP.max(), np.full(len(cand), ko),
            np.full(len(cand), float(s['title_hy'].max() >= 90))]
    return np.vstack(cols).T

def candidates(r, n=50):
    s = r['s']; c = set()
    for f in ['bm25', 'bm25_x', 'title', 'title_hy', 'e5', 'tagm']:
        c |= set(np.argsort(-s[f])[:n].tolist())
    return np.array(sorted(c))

# 학습 순위: 개발용 질의로만 학습
dev = [r for r in rows if r['Q']['split'] == 'dev']; test = [r for r in rows if r['Q']['split'] == 'test']
long = [r for r in rows if r['Q']['split'] == 'longtail']
X, y, grp = [], [], []
for r in dev:
    c = candidates(r); X.append(feat_matrix(r, c)); y.append(r['rel'][c].astype(int)); grp.append(len(c))
model = lgb.LGBMRanker(objective='lambdarank', n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=5, verbose=-1)
model.fit(np.vstack(X), np.concatenate(y), group=grp)

def ltr_scores(r):
    c = candidates(r); p = model.predict(feat_matrix(r, c))
    out = np.full(N, -1e9); out[c] = p; return out

res = []; fails = []
for split, rs in [('dev', dev), ('test', test), ('longtail', long)]:
    for r in rs:
        sy = systems(r); sy['6 학습 순위(LambdaMART)'] = ltr_scores(r)
        for name, sc in sy.items():
            order = np.argsort(-sc)
            res.append(dict(split=split, type=r['Q']['type'], q=r['Q']['q'], sys=name,
                            ndcg=E.ndcg(r['rel'], order), mrr=E.mrr(r['rel'], order), hit=E.hit(r['rel'], order)))
            if split in ('test', 'longtail') and name.startswith('6') and r['Q']['type'] not in ('ko_genre', 'en_genre') and E.mrr(r['rel'], order) == 0:
                fails.append(dict(split=split, type=r['Q']['type'], q=r['Q']['q'], gold=E.K.title_romaji[E.ID2I[r['Q']['gold']]],
                                  got=[E.K.title_romaji[i] for i in order[:3]]))
D = pd.DataFrame(res)
D.to_csv('results.csv', index=False)
T = D[D.split == 'test']
print('test queries', T.q.nunique(), 'dev', D[D.split == 'dev'].q.nunique())
print(T.groupby('sys')[['ndcg', 'mrr', 'hit']].mean().round(3))
print(T.pivot_table(index='sys', columns='type', values='ndcg', aggfunc='mean').round(2))
imp = dict(zip(FEATS + ['logpop', 'is_ko', 'title_intent'], model.feature_importances_.tolist()))
print(imp)
# 질의 해석(5)과 학습 순위(6) 차이의 부트스트랩 95% 구간
a=T[T.sys.str.startswith('5')].set_index('q').ndcg; b=T[T.sys.str.startswith('6')].set_index('q').ndcg
d=(b-a.reindex(b.index)).values; rng=np.random.default_rng(0)
bs=[rng.choice(d,len(d)).mean() for _ in range(2000)]
print('6-5 diff', round(d.mean(),3), 'CI', np.percentile(bs,[2.5,97.5]).round(3), 'win/tie/loss', (d>1e-9).sum(), (abs(d)<=1e-9).sum(), (d<-1e-9).sum())
# 생성 유형(로마자 오타, 한영 오타)과 태그 순환 유형(한국어 장르)을 뺀 평균
R=T[~T.type.isin(['romaji_typo','hanyoung','ko_genre'])]
print('no generated, no ko_genre', R.q.nunique()); print(R.groupby('sys')[['ndcg','mrr','hit']].mean().round(3))
# 비인기작 질의(인기 300위 밖 정답, 시스템 고정 뒤 작성)
L=D[D.split=='longtail']; print('longtail', L.q.nunique())
print(L.groupby('sys')[['ndcg','mrr','hit']].mean().round(3))
print(L.pivot_table(index='sys', columns='type', values='ndcg', aggfunc='mean').round(2))
gain = dict(zip(FEATS + ['logpop', 'is_ko', 'title_intent'], model.booster_.feature_importance('gain').round(1).tolist()))
print('gain', gain)
json.dump(dict(fails=fails, imp=imp, gain=gain), open('fails.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(fails, ensure_ascii=False, indent=0)[:3000])
