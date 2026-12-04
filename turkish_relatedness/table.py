"""Reader for the exported relatedness table (see pipeline/12c_export_table.py for the format)."""
from __future__ import annotations

import json
import os
import unicodedata

import numpy as np

EPS = 1e-4


def normalize(word: str) -> str:
    """Turkish lower case (İ -> i, I -> ı), NFC, surrounding whitespace removed."""
    w = unicodedata.normalize('NFC', word.strip())
    return unicodedata.normalize('NFC', w.replace('İ', 'i').replace('I', 'ı').lower().replace('i̇', 'i'))


def _logit(s):
    s = np.clip(np.asarray(s, dtype=np.float64), EPS, 1 - EPS)
    return np.log(s / (1 - s))


class Table:
    """Precomputed top-k related words for every vocabulary word, with calibrated percentages.

    >>> t = Table('turkish-relatedness-v1')
    >>> t.relatedness('çay', 'fincan')
    97
    """

    def __init__(self, path: str):
        meta = json.load(open(os.path.join(path, 'meta.json'), encoding='utf8'))
        if not str(meta.get('format', '')).startswith('turkish-relatedness/'):
            raise ValueError(f'{path}: unknown table format {meta.get("format")!r}')
        self.meta = meta
        n, k = meta['n'], meta['k']
        self.words = open(os.path.join(path, 'words.txt'), encoding='utf8').read().split('\n')[:n]
        self.ids = np.fromfile(os.path.join(path, 'ids.i32'), dtype='<i4').reshape(n, k)
        self.scores = np.fromfile(os.path.join(path, 'score.f32'), dtype='<f4').reshape(n, k)
        self.index = {w: i for i, w in enumerate(self.words)}
        knots = meta['knots']
        self._kx = _logit([s for s, _ in knots])
        self._ky = np.array([p for _, p in knots], dtype=np.float64)
        self.threshold = int(meta.get('threshold_pct', 40))

    def __contains__(self, word: str) -> bool:
        return normalize(word) in self.index

    def __len__(self) -> int:
        return len(self.words)

    def percent(self, score: float) -> int:
        """Model score P(related) -> calibrated percent 0..99 (monotonic, piecewise linear in logit space)."""
        p = np.interp(_logit(score), self._kx, self._ky, left=self._ky[0], right=self._ky[-1])
        return int(np.clip(np.round(p), 0, 99))

    def score(self, a: str, b: str) -> float | None:
        """Raw model score of the pair (the higher of the two rows); 0.0 when neither word lists the other,
        None when a word is not in the vocabulary."""
        i, j = self.index.get(normalize(a)), self.index.get(normalize(b))
        if i is None or j is None:
            return None
        if i == j:
            return 1.0
        best = 0.0
        for x, y in ((i, j), (j, i)):
            m = np.flatnonzero(self.ids[x] == y)
            if len(m):
                best = max(best, float(self.scores[x, m[0]]))
        return best

    def relatedness(self, a: str, b: str) -> int | None:
        """How related two words are, in percent (0-99). Pairs outside both top-k lists are 0.
        None when a word is not in the vocabulary. ``>= self.threshold`` (default 40) counts as related."""
        s = self.score(a, b)
        if s is None:
            return None
        if s <= 0:
            return 0
        return self.percent(s)

    def neighbors(self, word: str, k: int = 10) -> list[tuple[str, int]]:
        """The k most related words with their percent, strongest first. Empty for unknown words."""
        i = self.index.get(normalize(word))
        if i is None:
            return []
        out = []
        for j, s in zip(self.ids[i, :k], self.scores[i, :k]):
            out.append((self.words[int(j)], self.percent(float(s))))
        return out
