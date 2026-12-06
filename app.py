# 웹툰 검색 API: 5번 방식(결합 + 사전 확장, 한영 복원)으로 상위 10편과 각 작품을 찾은 신호를 돌려준다
import time
import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import engine as E
from hanyoung import to_hangul, looks_latin_typed_korean

E5 = 'intfloat/multilingual-e5-small'
E.set_dict_from_dev([q['q'] for q in E.build_queries() if q['split'] == 'dev'])
E.dense_model(E5)
RANK = {i: r + 1 for r, i in enumerate(np.argsort(-E.K.popularity.fillna(0).values))}
app = FastAPI()
app.mount('/static', StaticFiles(directory='static'), name='static')

def search(q, k=10):
    qx, tags = E.expand(q)
    restored = to_hangul(q.replace(' ', '')) if looks_latin_typed_korean(q) else ''
    title = E.title_scores(q)
    hy = E.title_scores(restored) if restored else np.zeros_like(title)
    title_hy = np.maximum(title, hy) if restored else title
    if hy.max() < max(80, title.max()): restored = ''  # 복원한 글자가 제목과 맞을 때만 복원으로 보여 준다
    ch = {'키워드': E.BM.get_scores(E.tok(qx)), '제목': title_hy, '의미': E.dense_scores(q, E5), '태그': E.tag_match(tags)}
    base = E.rrf([ch['키워드'], ch['제목'], ch['의미'], ch['태그'] + 1e-6 * E.LOGPOP])
    if title_hy.max() >= 90:
        base = base + 10 * (title_hy >= title_hy.max() - 1e-9)
    top = {n: set(np.argsort(-s)[:10].tolist()) if s.max() > 0 else set() for n, s in ch.items()}
    out = []
    for i in np.argsort(-base)[:k]:
        out.append(dict(id=int(E.K.id[i]), ko=E.K.ko[i], romaji=E.K.title_romaji[i], genres=list(E.K.genres[i])[:3],
                        pop_rank=RANK[i], signals=[n for n in ch if i in top[n]]))
    return dict(q=q, restored=restored, tags=sorted(set(tags)), results=out)

@app.get('/search')
def api(q: str, k: int = 10):
    t = time.perf_counter(); r = search(q, k); r['ms'] = round((time.perf_counter() - t) * 1000)
    return r

@app.get('/')
def page():
    return FileResponse('static/index.html')
