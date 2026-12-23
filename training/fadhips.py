"""Fadhips 1.0 — latihan prediksi token berikutnya di CPU."""
import argparse
from bpe import BPE
from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(2)
PAD, START, ANSWER, END, UNKNOWN = range(5)
LIMIT = 64


def words(question):
    return question.lower().strip(" ?!.").split()


class Fadhips(nn.Module):
    def __init__(self, size, width, depth, limit=LIMIT, ff=None):
        super().__init__()
        self.token = nn.Embedding(size, width)
        self.position = nn.Embedding(limit, width)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width, 4, ff or 4 * width, dropout=0,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(depth)
        ])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, size))

    def forward(self, ids):
        n = ids.shape[1]
        x = self.token(ids) + self.position(torch.arange(n))
        # Masker segitiga menutup semua token masa depan.
        mask = torch.ones(n, n, dtype=torch.bool).triu(1)
        for layer in self.blocks:
            x = layer(x, src_mask=mask)
        return self.head(x)


def train(path, large, steps, resume, angka=False):
    torch.manual_seed(42)
    pairs = []
    lines = (ROOT / "data.txt").read_text().splitlines()
    if angka:
        lines += (ROOT / "angka.txt").read_text().splitlines()
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        q, _, a = line.partition("|")
        if not words(q) or not a.split() or len(words(q)) + len(a.split()) + 3 > LIMIT:
            raise ValueError(f"Periksa format atau panjang baris {i}")
        pairs.append((" ".join(words(q)), a.strip()))
    if not pairs:
        raise ValueError("Data kosong")
    vocab = BPE.fit(t for pair in pairs for t in pair)
    rows, labels = [], []
    for q, a in pairs:
        prefix = [START] + vocab.encode(q) + [ANSWER]
        target = vocab.encode(a) + [END]
        if len(prefix) + len(target) > LIMIT:
            raise ValueError(f"Lebih dari 64 token: {q}")
        rows.append(torch.tensor(prefix + target[:-1]))
        # Hanya nilai kesalahan pada bagian jawaban.
        labels.append(torch.tensor([PAD] * (len(prefix) - 1) + target))
    x, y = [nn.utils.rnn.pad_sequence(t, batch_first=True) for t in (rows, labels)]
    config = (len(vocab.parts), 256, 6) if large else (len(vocab.parts), 144, 3)
    model = Fadhips(*config)
    print(sum(p.numel() for p in model.parameters()), "parameter")
    opt = torch.optim.AdamW(model.parameters(), lr=0.0005 if large else 0.0015)
    save = path.with_suffix(".resume")
    start = 0
    if resume:
        saved, weights, optimizer, start, rng = torch.load(save, weights_only=True)
        if saved != pairs:
            raise ValueError("Data berubah. Latih ulang tanpa --lanjut.")
        model.load_state_dict(weights)
        opt.load_state_dict(optimizer)
        torch.set_rng_state(rng)
    for step in range(start + 1, start + steps + 1):
        batch = torch.randperm(len(rows))[:8 if large else 16]
        logits = model(x[batch])
        loss = nn.functional.cross_entropy(logits.transpose(1, 2), y[batch], ignore_index=PAD)
        if not large and step > 1600:
            opt.param_groups[0]["lr"] = 0.0002
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 25 == 0 or step == start + steps:
            print(f"Langkah {step} | loss {loss.item():.5f}")
        if step % 100 == 0 or step == start + steps:
            tmp = save.with_suffix(".tmp")
            torch.save((pairs, model.state_dict(), opt.state_dict(), step, torch.get_rng_state()), tmp)
            tmp.replace(save)
    torch.save((config, vocab.pairs, model.state_dict()), path)


@torch.inference_mode()
def reply(model, vocab, question):
    q = vocab.encode(" ".join(words(question)))
    if not q or len(q) > LIMIT - 4:
        return "Coba tulis pertanyaan singkat hingga 60 token."
    seq = [START] + q + [ANSWER]
    result = []
    while len(seq) < LIMIT:
        token = model(torch.tensor([seq]))[0, -1].argmax().item()
        if token < 4:
            break
        seq.append(token)
        result.append(token)
    return vocab.decode(result).strip() or "Aku belum bisa menjawab."


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("aksi", choices=["latih", "chat", "uji"])
    parser.add_argument("--besar", action="store_true")
    parser.add_argument("--langkah", type=int, default=2000)
    parser.add_argument("--lanjut", action="store_true")
    parser.add_argument("--angka", action="store_true")
    args = parser.parse_args()
    path = ROOT / ("besar.pt" if args.besar else "mini.pt")
    if args.aksi == "latih":
        if args.langkah < 1:
            parser.error("Jumlah langkah minimal 1")
        train(path, args.besar, args.langkah, args.lanjut, args.angka)
    else:
        if not path.exists():
            parser.error("Latih ukuran ini dahulu.")
        config, vocab, state = torch.load(path, weights_only=True)
        vocab = BPE(vocab)
        model = Fadhips(*config)
        model.load_state_dict(state)
        model.eval()
        if args.aksi == "uji":
            seen = set()
            for name in ("data.txt", "uji.txt"):
                rows = [s.split("|", 1) for s in (ROOT / name).read_text().splitlines() if s.strip()]
                hits = 0
                for question, expected in rows:
                    key = tuple(words(question))
                    if key in seen:
                        raise ValueError(f"Pertanyaan berulang: {question}")
                    seen.add(key)
                    answer = reply(model, vocab, question)
                    if answer == expected.strip():
                        hits += 1
                    else:
                        print(f"{question} -> {answer} (acuan: {expected})")
                print(f"{name} | jawaban persis {hits}/{len(rows)}")
        else:
            print("Fadhips • ketik /keluar untuk selesai")
            while True:
                try:
                    question = input("Kamu > ")
                except (EOFError, KeyboardInterrupt):
                    break
                if question.strip() == "/keluar":
                    break
                print("Fadhips >", reply(model, vocab, question))
