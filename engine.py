# 웹툰 검색 실험: 키워드, 제목 보정, 의미 검색, 결합 순위, 질의 해석, 학습 순위를 같은 평가셋으로 비교
import re, math, json, random, hashlib, unicodedata
import numpy as np, pandas as pd
from rank_bm25 import BM25Okapi
from rapidfuzz import fuzz
from ko_titles import KO
from queries import KNOWN, GENRE, LONGTAIL, LONGTAIL_TYPO

K = pd.read_pickle('kr_clean.pkl').reset_index(drop=True)
K['ko'] = K.id.map(KO).fillna('')
N = len(K)
ID2I = {v: i for i, v in enumerate(K.id)}

def tok(s):
    return re.findall(r'[a-z0-9]+|[가-힣]+', s.lower())

TEXT = (K.title_romaji + ' . ' + K.genres.apply(' '.join) + ' . ' + K.tags.apply(lambda t: ', '.join(t)) + ' . ' + K.desc).tolist()
BM = BM25Okapi([tok(t) for t in TEXT])

# 한국어 장르어 사전 (질의 해석). 값은 데이터의 영어 태그와 장르
KDICT = {
 '회귀': ['age regression', 'time manipulation'], '회귀자': ['age regression', 'time manipulation'], '환생': ['reincarnation'], '환생한': ['reincarnation'],
 '빙의': ['isekai', 'reincarnation'], '빙의했는데': ['isekai'], '들어간': ['isekai'], '들어가서': ['isekai'], '이세계': ['isekai'],
 '악녀': ['villainess'], '악녀로': ['villainess'], '악역': ['villainess'], '로판': ['romance', 'fantasy', 'female protagonist'],
 '무협': ['martial arts', 'wuxia'], '무림': ['martial arts', 'wuxia'], '수련하는': ['cultivation'], '고수': ['martial arts'], '문파': ['martial arts', 'wuxia'], '검객이': ['swordplay', 'martial arts'],
 '던전': ['dungeon'], '헌터': ['dungeon', 'urban fantasy', 'super power'], '레벨업': ['dungeon', 'video games', 'super power'],
 '대마법사': ['magic'], '마법사': ['magic'], '드래곤': ['dragons'], '판타지': ['fantasy', 'magic'],
 '아포칼립스': ['post-apocalyptic'], '멸망한': ['post-apocalyptic'], '생존물': ['survival'], '생존': ['survival'], '살아남는': ['survival'],
 '일진': ['delinquents'], '학원': ['school'], '고등학생이': ['school'], '고등학교': ['school'], '학교': ['school'], '싸움': ['martial arts', 'delinquents'],
 '게임': ['video games', 'virtual world'], '게임에서': ['video games', 'virtual world'], 'VR': ['virtual world'],
 '영지': ['kingdom management'], '경영물': ['kingdom management'], '귀족': ['royal affairs'], '공주로': ['royal affairs'],
 '복수하는': ['revenge'], '복수': ['revenge'], '육아': ['family life', 'parenthood', 'adoption'],
 '뱀파이어': ['vampire'], '뱀파이어가': ['vampire'], '로맨스': ['romance', 'heterosexual'], '좀비': ['zombie'],
 '아이돌': ['idol'], '연예계': ['acting'], '계약': ['fake relationship', 'arranged marriage'], '결혼': ['marriage'],
 '괴물로': ['demons', 'body horror'], '탑': ['tower'], '탑을': ['tower'], '탑이': ['tower'], '권투': ['boxing'], '태권도': ['martial arts'],
 '용병으로': ['military', 'guns'], '해골': ['skeleton'], '서큐버스': ['succubus'], '고양이': ['animals'], '대장장이': ['blacksmith'],
}

def is_ko(q): return bool(re.search('[가-힣]', q))

JOSA = ['에서는', '했는데', '에서', '으로', '하는', '하고', '이가', '은', '는', '이', '가', '을', '를', '에', '로', '의', '와', '과', '도', '만', '한']
def stem(t):
    for j in JOSA:
        if len(t) > len(j) + 1 and t.endswith(j): return t[:-len(j)]
    return t

BASE = {}
for k_, v_ in KDICT.items():
    BASE.setdefault(stem(k_), [])
    for x in v_:
        if x not in BASE[stem(k_)]: BASE[stem(k_)].append(x)
ACTIVE = dict(BASE)  # set_dict_from_dev 로 개발용 질의에 나온 말만 남긴다

def set_dict_from_dev(dev_queries):
    global ACTIVE
    seen = {stem(t) for q in dev_queries for t in q.split()}
    ACTIVE = {k: v for k, v in BASE.items() if k in seen}
    return len(BASE), len(ACTIVE)

def expand(q):
    toks = q.split(); out = []; tags = []
    for t in toks:
        st = stem(t)
        if st in ACTIVE: out += ACTIVE[st]; tags += ACTIVE[st]
        else: out.append(t)
    return ' '.join(out), tags

def nospace(s): return re.sub(r'[\s,!:]', '', s.lower())

def abbrev_hit(q, title):
    # 줄임말: 질의 음절이 제목 안에 순서대로 들어 있고 첫 음절이 같으면 적중
    q = nospace(q); t = nospace(title)
    if not q or not t or q[0] != t[0] or len(q) < 2: return 0
    j = 0
    for ch in t:
        if j < len(q) and ch == q[j]: j += 1
    return 100 if j == len(q) else 0

def title_scores(q):
    s = np.zeros(N)
    qn = nospace(q)
    for i, (r, k) in enumerate(zip(K.title_romaji, K.ko)):
        a = fuzz.ratio(qn, nospace(r))
        b = fuzz.partial_ratio(qn, nospace(r)) * 0.9 if len(qn) >= 6 else 0
        c = fuzz.ratio(qn, nospace(k)) if k else 0
        d = fuzz.partial_ratio(qn, nospace(k)) * 0.95 if k and len(qn) >= 3 else 0
        e = abbrev_hit(q, k) if k else 0
        s[i] = max(a, b, c, d, e)
    return s

_dense = {}
def dense_model(name):
    if name not in _dense:
        from sentence_transformers import SentenceTransformer
        import os
        m = SentenceTransformer(name); m.max_seq_length = 256
        fn = 'emb_' + name.split('/')[-1] + '.npy'
        if os.path.exists(fn): E = np.load(fn)
        else:
            pre = 'passage: ' if 'e5' in name else ''
            E = m.encode([pre + t[:1200] for t in TEXT], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            np.save(fn, E)
        _dense[name] = (m, E)
    return _dense[name]

def dense_scores(q, name):
    m, E = dense_model(name)
    pre = 'query: ' if 'e5' in name else ''
    v = m.encode([pre + q], normalize_embeddings=True)[0]
    return E @ v

def rrf(score_list, k=60, topn=100):
    out = np.zeros(N)
    for s in score_list:
        order = np.argsort(-s)[:topn]
        for r, i in enumerate(order): out[i] += 1.0 / (k + r + 1)
    return out

LOGPOP = np.log1p(K.popularity.fillna(0).values)

def tag_match(tags):
    if not tags: return np.zeros(N)
    st = set(tags)
    return np.array([len(st & set(t + [g.lower() for g in gs])) / len(st) for t, gs in zip(K.tags, K.genres)])

# 정답
def labels(qtype, q, gold):
    rel = np.zeros(N)
    if qtype in ('ko_genre', 'en_genre'):
        for i, ts in enumerate(K.tags):
            n = sum(any(t in ts for t in grp) for grp in gold)
            if n == len(gold): rel[i] = 2
            elif len(gold) >= 2 and n >= math.ceil(len(gold) / 2): rel[i] = 1
    else:
        rel[ID2I[gold]] = 2
    return rel

def build_queries():
    Q = [(t, q, g) for t, q, g in KNOWN] + [(t, q, g) for t, q, g in GENRE]
    rnd = random.Random(7)
    ids = list(KO.keys())[:24]
    for gid in ids:
        r = K.title_romaji[ID2I[gid]]
        s = r.lower()
        kind = len([x for x in Q if x[0] == 'romaji_typo']) % 3
        if kind == 0 and len(s) > 4:
            p = rnd.randrange(1, len(s) - 1); s = s[:p] + s[p + 1:]
        elif kind == 1 and len(s) > 4:
            p = rnd.randrange(1, len(s) - 2); s = s[:p] + s[p + 1] + s[p] + s[p + 2:]
        else:
            s = s.replace(' ', '')
        Q.append(('romaji_typo', s, gid))
    from hanyoung import KEY
    rev = {v: k for k, v in KEY.items() if not (k.isupper() and k.lower() in KEY and KEY[k.lower()] == v)}
    def to_keys(h):
        out = []
        for ch in h.replace(' ', ''):
            o = ord(ch) - 0xAC00
            if 0 <= o < 11172:
                from hanyoung import CHO, JUNG, JONG, VV, CC
                c, v, j = CHO[o // 588], JUNG[(o % 588) // 28], JONG[o % 28]
                vv = {b: a for a, b in VV.items()}; cc = {b: a for a, b in CC.items()}
                parts = [c] + (list(vv[v]) if v in vv else [v]) + ((list(cc[j]) if j in cc else [j]) if j else [])
                out += [rev[p] for p in parts]
            else: out.append(ch)
        return ''.join(out)
    for gid in list(KO.keys())[30:50]:
        Q.append(('hanyoung', to_keys(KO[gid]), gid))
    LT = [(t, q, g) for t, q, g in LONGTAIL]
    for gid in LONGTAIL_TYPO:
        x = K.title_romaji[ID2I[gid]].lower()
        p = rnd.randrange(1, len(x) - 1); LT.append(('romaji_typo', x[:p] + x[p + 1:], gid))
    # 개발용과 시험용: 유형마다 번갈아 나눔
    # 아는 작품 찾기는 정답 작품 단위로 나눠 같은 작품이 양쪽에 들어가지 않게 한다. 장르 질의는 유형 안에서 번갈아
    def work_split(g):
        return 'dev' if int(hashlib.md5(str(g).encode()).hexdigest(), 16) % 2 == 0 else 'test'
    seen = {}
    out = []
    for t, q, g in Q:
        if t in ('ko_genre', 'en_genre'):
            seen[t] = seen.get(t, 0) + 1
            sp = 'dev' if seen[t] % 2 else 'test'
        else:
            sp = work_split(g)
        out.append(dict(type=t, q=q, gold=g, split=sp))
    out += [dict(type=t, q=q, gold=g, split='longtail') for t, q, g in LT]
    return out

def ndcg(rel, order, k=10):
    g = rel[order[:k]]
    dcg = sum((2 ** x - 1) / math.log2(i + 2) for i, x in enumerate(g))
    ideal = np.sort(rel)[::-1][:k]
    idcg = sum((2 ** x - 1) / math.log2(i + 2) for i, x in enumerate(ideal))
    return dcg / idcg if idcg else 0

def mrr(rel, order, k=10):
    for i, x in enumerate(order[:k]):
        if x is not None and rel[x] >= 2: return 1 / (i + 1)
    return 0

def hit(rel, order, k=10):
    # 적중률@10: 정답이 1편이면 상위 10개 안에 있는가(0 또는 1), 장르 질의는 상위 10개 중 2점 정답 비율
    tot = (rel >= 2).sum()
    return (rel[order[:k]] >= 2).sum() / min(tot, k) if tot else 0
