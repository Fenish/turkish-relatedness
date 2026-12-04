"""Exports the final table in the release format read by the turkish_relatedness package and examples/node.

  python 12c_export_table.py [rel.npz] [OUT_DIR]
      default rel.npz = the newest of rel-final.npz, rel-verified.npz, rel.npz in data/work/rel; needs calib.json next to it (12b)
      default OUT_DIR = data/export/turkish-relatedness-v2

Release format (little-endian, row i = word i of words.txt, columns sorted by score descending, self excluded):
  words.txt   one word per line
  ids.i32     int32  [n, k]   neighbor word ids
  score.f32   float32 [n, k]  model P(related)
  meta.json   {"format", "n", "k", "threshold_score", "threshold_pct", "knots": [[score, percent], ...], ...}
"""
import json
import os
import sys

import numpy as np

from common import CFG, DATA, REL

src = sys.argv[1] if len(sys.argv) > 1 else next(
    p for p in (os.path.join(REL, n) for n in ('rel-final.npz', 'rel-verified.npz', 'rel.npz')) if os.path.exists(p))
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DATA, 'export', 'turkish-relatedness-v2')
k = CFG['export']['top_k']

z = np.load(src)
ids, score = z['ids'][:, :k].astype('<i4'), z['score'][:, :k].astype('<f4')
words = open(os.path.join(os.path.dirname(src), 'rel-words.txt'), encoding='utf8').read().split('\n')
if words and words[-1] == '':
    words.pop()
assert len(words) == len(ids), (len(words), ids.shape)
cal = json.load(open(os.path.join(os.path.dirname(src), 'calib.json'), encoding='utf8'))

os.makedirs(out, exist_ok=True)
open(os.path.join(out, 'words.txt'), 'w', encoding='utf8').write('\n'.join(words) + '\n')
ids.tofile(os.path.join(out, 'ids.i32'))
score.tofile(os.path.join(out, 'score.f32'))
meta = {
    'format': 'turkish-relatedness/1',
    'n': len(words), 'k': int(ids.shape[1]),
    'score': {'rel-final.npz': 'graded link strength (teacher 0-3 grades combined with the sources, 17_final.py)', 'rel-verified.npz': 'P(related), student + teacher verification'}.get(os.path.basename(src), 'P(related), student'),
    'source_table': os.path.basename(src),
    'threshold_score': cal['thr_score'], 'threshold_pct': cal['threshold'],
    'knots': cal['knots'],
}
json.dump(meta, open(os.path.join(out, 'meta.json'), 'w', encoding='utf8'), indent=1, ensure_ascii=False)
print('exported', ids.shape, '->', out)
