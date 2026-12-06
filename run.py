# 질의마다 채널 점수(키워드, 확장 키워드, 제목, 한영 복원 제목, 의미 검색, 태그 일치)를 계산해 저장
import json, pickle, time, numpy as np, pandas as pd
import engine as E

QS = E.build_queries()
print('dict', E.set_dict_from_dev([q['q'] for q in QS if q['split'] == 'dev']))
t0 = time.time()
E5 = 'intfloat/multilingual-e5-small'
E.dense_model(E5); print('e5 ready', round(time.time() - t0)); 

rows = []
for qi, Q in enumerate(QS):
    q, t = Q['q'], Q['type']
    rel = E.labels(t, q, Q['gold'])
    qx, tags = E.expand(q)
    s = {}
    s['bm25'] = E.BM.get_scores(E.tok(q))
    s['title'] = E.title_scores(q)
    from hanyoung import to_hangul, looks_latin_typed_korean
    s['title_hy'] = np.maximum(s['title'], E.title_scores(to_hangul(q.replace(' ','')))) if looks_latin_typed_korean(q) else s['title']
    s['e5'] = E.dense_scores(q, E5)
    s['bm25_x'] = E.BM.get_scores(E.tok(qx))
    s['tagm'] = E.tag_match(tags)
    s['e5_x'] = E.dense_scores(qx, E5) if tags else s['e5']
    rows.append(dict(Q=Q, rel=rel, s=s, tags=tags))
    if qi % 20 == 0: print(qi, round(time.time() - t0))
pickle.dump(rows, open('scores.pkl', 'wb'))
print('done', len(rows))
