"""Latih klasifikasi percakapan lokal. Tidak memerlukan unduhan data."""
from pathlib import Path
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from latih_intent import buckets, encode, N

root=Path(__file__).resolve().parents[1]
rows={}
for line in (root/'training/parafrasa.txt').read_text().splitlines():
    label,*samples=line.split('|')
    for sample in samples:
        for prefix,suffix in [('',''),('halo ',' dong'),('',' ya'),('tolong ',' sih'),('',' sekarang'),('jadi ',' nih'),('',' kak')]:
            rows[prefix+sample+suffix]=label
vec=TfidfVectorizer(analyzer=buckets, lowercase=False, vocabulary={i:i for i in range(N)}, binary=True)
x=vec.fit_transform(rows.keys())
net=LinearSVC(C=4,dual=True,random_state=17).fit(x,list(rows.values()))
scale=np.max(abs(net.coef_),axis=1)/127
weights=np.rint(net.coef_/scale[:,None]).astype('int8')
model=dict(labels=net.classes_.tolist(),bias=net.intercept_.tolist(),scale=scale.tolist(),
           idf=encode(vec.idf_.astype('<f4')),weights=encode(weights.T))
(root/'model/parafrasa.json').write_text(json.dumps(model,separators=(',',':'))+'\n')
print(len(rows),len(net.classes_))
