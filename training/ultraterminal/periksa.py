"""Periksa katalog lokal tanpa menjalankan kode dari dataset."""
from pathlib import Path
from datasets import load_dataset
import json

base = Path(__file__).resolve().parent
counts = dict(coding=885, cyber=1000, knowledge_work=712, hard=2326)
data = load_dataset("json", data_files={k: str(base / "data" / f"{k}.jsonl") for k in counts},
                    cache_dir=str(base / "cache"))
ids = {uid for split in data.values() for uid in split["task_id"]}
with (base / "data/tasks.jsonl").open() as src:
    index = [json.loads(line)["task_id"] for line in src]
if data.num_rows != counts or len(ids) != 4923 or len(index) != len(ids) or ids != set(index):
    raise ValueError("Katalog tidak konsisten")
print(data.num_rows, len(ids), "ID unik")
