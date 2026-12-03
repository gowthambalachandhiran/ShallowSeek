
"""Mistral 32k tokenizer wrapper for ShallowSeek.

Ids: <unk>=0, <s>=1 (BOS), </s>=2 (EOS). There is no pad token; mask padding in the loss.
The tokenizer.json post-processor would add <s> automatically; we turn that off and
add BOS/EOS ourselves so training data is built the same way everywhere.
"""
from pathlib import Path
from typing import List, Optional

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
DEFAULT_PATH = HERE / "tokenizer.json"

UNK_ID, BOS_ID, EOS_ID = 0, 1, 2
VOCAB_SIZE = 32000


class ShallowTokenizer:
    def __init__(self, path: Optional[str] = None):
        self.tok = Tokenizer.from_file(str(path or DEFAULT_PATH))
        self.vocab_size = self.tok.get_vocab_size()
        assert self.vocab_size == VOCAB_SIZE, f"expected {VOCAB_SIZE} tokens, got {self.vocab_size}"
        assert self.tok.token_to_id("<unk>") == UNK_ID
        assert self.tok.token_to_id("<s>") == BOS_ID
        assert self.tok.token_to_id("</s>") == EOS_ID

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        ids = self.tok.encode(text, add_special_tokens=False).ids
        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]
        return ids

    def encode_batch(self, texts: List[str], add_bos: bool = True, add_eos: bool = False) -> List[List[int]]:
        encs = self.tok.encode_batch(texts, add_special_tokens=False)
        out = []
        for e in encs:
            ids = e.ids
            if add_bos:
                ids = [BOS_ID] + ids
            if add_eos:
                ids = ids + [EOS_ID]
            out.append(ids)
        return out

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=skip_special)

    def tokens(self, ids: List[int]) -> List[str]:
        return [self.tok.id_to_token(i) for i in ids]


if __name__ == "__main__":
    t = ShallowTokenizer()
    ids = t.encode("Ganga is river blue in colour", add_bos=True, add_eos=True)
    print("vocab_size:", t.vocab_size)
    print("ids:", ids)
    print("tokens:", t.tokens(ids))
    print("decoded:", t.decode(ids))