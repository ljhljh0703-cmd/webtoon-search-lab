# 데이터 받기: HuggingFace rslwnyx/webtoon_data에서 한국 작품만 남기고 성인 장르를 뺀다
import ast, os, urllib.request, pandas as pd
os.makedirs('data', exist_ok=True)
fn = 'data/rslwnyx.csv'
if not os.path.exists(fn):
    urllib.request.urlretrieve('https://huggingface.co/datasets/rslwnyx/webtoon_data/resolve/main/data_processed.csv', fn)
d = pd.read_csv(fn); k = d[d.country == 'KR'].copy()
k['tags'] = k.tags.apply(ast.literal_eval); k['genres'] = k.genres.apply(ast.literal_eval)
k['desc'] = k.description.fillna('').str.replace(r'<[^>]+>', ' ', regex=True).str.replace(r'\s+', ' ', regex=True)
k = k.sort_values('popularity', ascending=False)
k = k[~k.genres.apply(lambda g: 'Hentai' in g)].reset_index(drop=True)
k.to_pickle('kr_clean.pkl'); print(len(k))
