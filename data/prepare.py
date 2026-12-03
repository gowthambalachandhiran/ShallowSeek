"""Prepare WikiText-103 for ShallowSeek.

raw lines -> documents -> (light detokenize) -> Mistral ids with <s> ... </s> -> one uint16 stream per split.

Outputs (in --out_dir):  train.bin, val.bin, test.bin, meta.json
Each .bin is a flat array of uint16 token ids (vocab is 32000, so uint16 is enough).
Training later cuts random windows of context_length + 1 ids out of this stream.

Usage (from the repo root):
    python data/prepare.py                              # downloads via Hugging Face datasets
    python data/prepare.py --source local --text_dir path/to/wikitext-103-raw
    python data/prepare.py --max_docs 200               # tiny smoke run
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Tokenizer.tokenizer import ShallowTokenizer  # noqa: E402

SPLITS = {"train": "train", "val": "validation", "test": "test"}
LOCAL_FILES = {"train": "wiki.train.raw", "val": "wiki.valid.raw", "test": "wiki.test.raw"}


def load_lines(split, source, text_dir):
    if source == "hf":
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=SPLITS[split])
        return ds["text"]
    path = Path(text_dir) / LOCAL_FILES[split]
    return path.read_text(encoding="utf-8").splitlines()


def is_title(line):
    """Level-1 heading ' = Title = ' starts a new article (' = = Section = = ' does not)."""
    s = line.strip()
    return s.startswith("= ") and s.endswith(" =") and not s.startswith("= =")


def clean_heading(line):
    s = line.strip()
    if s.startswith("= ") and s.endswith(" ="):
        n = 0
        while s.startswith("= "):
            s, n = s[2:], n + 1
        while s.endswith(" ="):
            s = s[:-2]
        return "#" * max(n, 1) + " " + s.strip()
    return line.strip()


def detokenize(text):
    """Undo WikiText's word-level tokenization (spaces around punctuation, @-@ markers)."""
    text = text.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    text = re.sub(r" ([.,;:!?%)\]])", r"\1", text)
    text = re.sub(r"([(\[$]) ", r"\1", text)
    text = text.replace(" 's", "'s").replace(" n't", "n't")
    text = re.sub(r'" (.*?) "', r'"\1"', text)
    return text


def split_documents(lines, detok=True):
    docs, cur = [], []
    for line in lines:
        line = line.rstrip("\n")
        if not line.strip():
            continue
        if is_title(line) and cur:
            docs.append(cur)
            cur = []
        cur.append(clean_heading(line))
    if cur:
        docs.append(cur)
    texts = ["\n".join(d) for d in docs]
    return [detokenize(t) for t in texts] if detok else texts


def tokenize_split(docs, tok, out_path, batch=256):
    """Encode docs as <s> text </s> and append them to one uint16 file. Returns token count."""
    total = 0
    with open(out_path, "wb") as f:
        for i in range(0, len(docs), batch):
            for ids in tok.encode_batch(docs[i:i + batch], add_bos=True, add_eos=True):
                arr = np.asarray(ids, dtype=np.uint16)
                arr.tofile(f)
                total += arr.size
            if (i // batch) % 20 == 0:
                print(f"  {out_path.name}: {i + len(docs[i:i + batch])}/{len(docs)} docs, {total:,} tokens", flush=True)
    return total


def load_bin(path):
    """Memory-map a .bin file as a flat uint16 array (nothing is loaded into RAM)."""
    return np.memmap(path, dtype=np.uint16, mode="r")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["hf", "local"], default="hf")
    ap.add_argument("--text_dir", default=None, help="folder with wiki.train.raw / wiki.valid.raw / wiki.test.raw")
    ap.add_argument("--out_dir", default=str(ROOT / "data" / "wikitext103"))
    ap.add_argument("--max_docs", type=int, default=0, help="limit documents per split (0 = all)")
    ap.add_argument("--no_detok", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = ShallowTokenizer()
    meta = {"vocab_size": tok.vocab_size, "dtype": "uint16", "bos_id": 1, "eos_id": 2}

    for split in ("train", "val", "test"):
        print(f"[{split}] reading lines")
        docs = split_documents(load_lines(split, args.source, args.text_dir), detok=not args.no_detok)
        if args.max_docs:
            docs = docs[:args.max_docs]
        print(f"[{split}] {len(docs):,} documents")
        n = tokenize_split(docs, tok, out / f"{split}.bin")
        meta[f"{split}_docs"] = len(docs)
        meta[f"{split}_tokens"] = n
        print(f"[{split}] {n:,} tokens")

    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()