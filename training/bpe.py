"""Byte Pair Encoding dari nol. ID 0–3 untuk kontrol, 4–259 untuk byte."""
from collections import Counter
import re


def merge(seq, pair, code):
    out = []
    i = 0
    while i < len(seq):
        if i + 1 < len(seq) and (seq[i], seq[i+1]) == pair:
            out.append(code)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


class BPE:
    def __init__(self, pairs=()):
        self.parts = [b''] * 4 + [bytes([i]) for i in range(256)]
        self.pairs = list(pairs)
        for a, b in pairs:
            self.parts.append(self.parts[a] + self.parts[b])
        self.ranks = {p: i for i, p in enumerate(pairs, 260)}

    @staticmethod
    def pieces(text):
        return re.findall(r'\s+|[^\s]+', text)

    @classmethod
    def fit(cls, texts):
        counts = Counter(w for t in texts for w in cls.pieces(t))
        seqs = {w: [4+b for b in w.encode()] for w in counts}
        pairs = []
        for code in range(260, 1024):
            freq = Counter()
            for w, seq in seqs.items():
                for p in zip(seq, seq[1:]):
                    freq[p] += counts[w]
            if not freq:
                break
            pair, count = freq.most_common(1)[0]
            if count < 2:
                break
            pairs.append(pair)
            for w in seqs:
                seqs[w] = merge(seqs[w], pair, code)
        return cls(pairs)

    def encode(self, text):
        ids = []
        for word in self.pieces(text):
            seq = [4+b for b in word.encode()]
            while len(seq) > 1:
                code = min(self.ranks.get(p, 9999) for p in zip(seq, seq[1:]))
                if code == 9999:
                    break
                seq = merge(seq, self.pairs[code-260], code)
            ids.extend(seq)
        return ids

    def decode(self, ids):
        return b''.join(self.parts[i] for i in ids).decode(errors='replace')
