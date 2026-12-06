# 처리 시간 측정: 질의 하나를 받아 5번 방식(결합 + 질의 해석)의 순위를 내기까지 걸린 시간을 시험용 질의로 잰다
import time, numpy as np
import engine as E
from hanyoung import to_hangul, looks_latin_typed_korean

E5 = 'intfloat/multilingual-e5-small'
QS = E.build_queries()
E.set_dict_from_dev([q['q'] for q in QS if q['split'] == 'dev'])
E.dense_model(E5)

def search(q):
    qx, tags = E.expand(q)
    title = E.title_scores(q)
    title_hy = np.maximum(title, E.title_scores(to_hangul(q.replace(' ', '')))) if looks_latin_typed_korean(q) else title
    base = E.rrf([E.BM.get_scores(E.tok(qx)), title_hy, E.dense_scores(q, E5), E.tag_match(tags) + 1e-6 * E.LOGPOP])
    if title_hy.max() >= 90:
        base = base + 10 * (title_hy >= title_hy.max() - 1e-9)
    return np.argsort(-base)[:10]

test = [q['q'] for q in QS if q['split'] == 'test']
for q in test[:5]: search(q)  # 예열
ms = []
for _ in range(3):
    for q in test:
        t = time.perf_counter(); search(q); ms.append((time.perf_counter() - t) * 1000)
print(f'질의 {len(test)}개 x 3회, 중앙값 {np.median(ms):.0f}ms, p95 {np.percentile(ms, 95):.0f}ms (CPU, 작품 {E.N}편)')
