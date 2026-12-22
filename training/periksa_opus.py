"""Ukur semua pasangan dengan BPE lokal tanpa menjalankan isi dataset."""
import hashlib
import json
import statistics
import sys
from functools import lru_cache
from pathlib import Path
from bpe import BPE

CHECKSUMS = {
    'full_train_no_reasoning.jsonl': '30860240458408001e48371e2009da400062b65097e508fe5ffb6ba38b73de7a',
    'full_train.jsonl': '6d9fd97e13da19cdb86f6ffd6876285e4a21d9c8a371cc25e0f9368dbb61c6c8',
}

def inspect(folder, bpe):
    @lru_cache(maxsize=150000)
    def tokens(piece):
        return len(bpe.encode(piece))

    def size(text):
        return sum(tokens(p) for p in bpe.pieces(text))

    for filename, checksum in CHECKSUMS.items():
        path = folder / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f'Checksum tidak cocok untuk {filename}')
        lengths, conversations, categories = [], [], set()
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                categories.add(row['category'])
                messages = [m for m in row['messages'] if m['role'] != 'system']
                total = 0
                for i in range(0, len(messages), 2):
                    user, answer = messages[i:i+2]
                    if (user['role'], answer['role']) != ('user', 'assistant'):
                        raise ValueError('Urutan pesan berubah')
                    q = ' '.join(user['content'].lower().strip(' ?!.').split())
                    length = 3 + size(q) + size(answer['content'].strip())
                    lengths.append(length)
                    total += length
                conversations.append(total)
        print(filename, len(conversations), 'percakapan,', len(categories), 'kategori,',
              len(lengths), 'pasangan, median', statistics.median(lengths),
              'token, minimum', min(lengths), 'token,',
              sum(n <= 64 for n in lengths), 'pasangan muat,',
              sum(n <= 64 for n in conversations), 'percakapan muat', flush=True)

if __name__ == '__main__':
    pairs = Path(__file__).resolve().parents[1] / 'model/pairs.json'
    inspect(Path(sys.argv[1]), BPE([tuple(p) for p in json.loads(pairs.read_text())]))
