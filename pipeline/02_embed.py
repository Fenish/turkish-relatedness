"""Embeds data/work/vocab.txt into data/work/<name>.f32 (unit rows, float32, one row per vocab word).

  python 02_embed.py qw8        # Qwen3-Embedding-8B, 4-bit (fits a 12 GB GPU), instruction template from config.toml
  python 02_embed.py trbert     # Turkish NLI/STS BERT
  python 02_embed.py ft         # fastText cc.tr.300 vectors (data/raw/cc.tr.300.vec.gz); missing words -> zero row
  python 02_embed.py <name> <hf-model> [template]   # any other sentence-transformers model; template uses {w}
"""
import gzip
import os
import sys

import numpy as np

from common import CFG, RAW, WORK

name = sys.argv[1]
vocab = open(os.path.join(WORK, 'vocab.txt'), encoding='utf8').read().split('\n')
if vocab and vocab[-1] == '':
    vocab.pop()
out = os.path.join(WORK, name + '.f32')

if name == 'ft':
    at = {w: i for i, w in enumerate(vocab)}
    e = np.zeros((len(vocab), 300), np.float32)
    with gzip.open(os.path.join(RAW, 'cc.tr.300.vec.gz'), 'rt', encoding='utf8', errors='replace') as f:
        next(f)
        for l in f:
            w, rest = l.split(' ', 1)
            i = at.get(w)
            if i is not None and not e[i].any():
                e[i] = np.array(rest.split(), np.float32)
    n = np.linalg.norm(e, axis=1, keepdims=True)
    e = e / np.maximum(n, 1e-8)
else:
    import torch
    from sentence_transformers import SentenceTransformer
    M = CFG['models']
    model = sys.argv[2] if len(sys.argv) > 2 else M['embed_' + name]
    tpl = sys.argv[3] if len(sys.argv) > 3 else M.get(f'embed_{name}_template', '{w}')
    tpl = tpl.replace('\\n', '\n')
    if name == 'qw8' or os.environ.get('QUANT') == '4bit':
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type='nf4')
        m = SentenceTransformer(model, device='cuda', trust_remote_code=True, model_kwargs={'quantization_config': q})
    else:
        m = SentenceTransformer(model, device='cuda', trust_remote_code=True)
        m.half()
    e = m.encode([tpl.format(w=w) for w in vocab], batch_size=256, normalize_embeddings=True, show_progress_bar=True,
                 convert_to_numpy=True)
e.astype(np.float32).tofile(out)
print(name, e.shape, '->', out)
