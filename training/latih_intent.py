"""Train from the Indonesian split of MASSIVE 1.1 (CC BY 4.0)."""
import base64, hashlib, io, json, re, sys, tarfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

URL = 'https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz'
DIGEST = '93e2b96ce2472caabf15d3959572e88a2f17ff425fbbe9b057f9df7ec0c4b534'
N = 16384
ROOT = Path(__file__).resolve().parents[1]

def load():
    if len(sys.argv) > 1:
        data = Path(sys.argv[1]).read_bytes()
    else:
        with urlopen(URL, timeout=120) as response:
            archive = response.read()
        if hashlib.sha256(archive).hexdigest() != '4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577':
            raise ValueError('Periksa versi arsip MASSIVE')
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            data = tar.extractfile('1.1/data/id-ID.jsonl').read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError('Periksa checksum id-ID.jsonl')
    return [json.loads(line) for line in data.splitlines()]

def features(text):
    words = re.findall('[a-z0-9]+', text.lower())
    for i, word in enumerate(words):
        yield 'w'+word
        if i:
            yield words[i-1]+' '+word
        padded = '^'+word+'$'
        for width in (3,4):
            for j in range(len(padded)-width+1):
                yield padded[j:j+width]

def buckets(text):
    for term in features(text):
        h = 0
        for char in term:
            h = (h*31 + ord(char)) % N
        yield h

def encode(arr):
    return base64.b64encode(arr.tobytes()).decode()

def main():
    rows = load()
    train = [r for r in rows if r['partition']=='train']
    vec = TfidfVectorizer(analyzer=buckets, lowercase=False, vocabulary={i:i for i in range(N)}, binary=True)
    x = vec.fit_transform(r['utt'] for r in train)
    net = LinearSVC(C=3, dual=True, random_state=17, max_iter=3000)
    net.fit(x, [r['intent'] for r in train])
    scale = np.max(np.abs(net.coef_),axis=1)/127
    weights = np.rint(net.coef_/scale[:,None]).astype('int8')
    idf = vec.idf_.astype('<f4')
    vec.idf_ = idf
    model = dict(labels=net.classes_.tolist(),bias=net.intercept_.tolist(),scale=scale.tolist(),
                 idf=encode(idf),weights=encode(weights.T))
    seen = {r['utt'].lower().strip() for r in train}
    for split in ['dev','test']:
        part = [r for r in rows if r['partition']==split]
        scores = vec.transform(r['utt'] for r in part) @ weights.T * scale + net.intercept_
        good = net.classes_[scores.argmax(axis=1)] == [r['intent'] for r in part]
        fresh = np.array([r['utt'].lower().strip() not in seen for r in part])
        print(split, int(good.sum()), len(part), 'unseen', int(good[fresh].sum()), int(fresh.sum()))
    (ROOT/'model/intent.json').write_text(json.dumps(model,separators=(',',':'))+'\n')

if __name__=='__main__':
    main()
