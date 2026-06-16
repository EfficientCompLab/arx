import os
import re
import json

# GPT-2 byte-level BPE (ASCII-approx pretokenizer), shared by the TinyStories benches.


def _b2u():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class BPE:
    def __init__(self, mdir):
        self.be = _b2u(); self.bd = {v: k for k, v in self.be.items()}
        self.vocab = json.load(open(os.path.join(mdir, "vocab.json")))
        self.inv = {v: k for k, v in self.vocab.items()}
        merges = [tuple(l.split()) for l in open(os.path.join(mdir, "merges.txt")).read().split("\n")[1:]
                  if len(l.split()) == 2]
        self.ranks = {m: i for i, m in enumerate(merges)}
        self.pat = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")

    def _bpe(self, w):
        w = tuple(w)
        while len(w) > 1:
            pairs = set(zip(w[:-1], w[1:]))
            bg = min(pairs, key=lambda p: self.ranks.get(p, 1e10))
            if bg not in self.ranks: break
            f, s = bg; nw = []; i = 0
            while i < len(w):
                try: j = w.index(f, i)
                except ValueError: nw.extend(w[i:]); break
                nw.extend(w[i:j])
                if j < len(w) - 1 and w[j + 1] == s: nw.append(f + s); i = j + 2
                else: nw.append(w[j]); i = j + 1
            w = tuple(nw)
        return w

    def encode(self, text):
        ids = []
        for p in self.pat.findall(text):
            t = "".join(self.be[b] for b in p.encode("utf-8"))
            ids += [self.vocab[x] for x in self._bpe(t)]
        return ids

    def decode(self, ids):
        t = "".join(self.inv[i] for i in ids)
        return bytearray(self.bd[c] for c in t).decode("utf-8", errors="replace")
