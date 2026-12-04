"""Lemma fastText: Turkish Wikipedia with every word reduced to its Zemberek lemma (morph/forms.tsv), then fastText
skipgram without subwords, so look-alikes (kayak/kazak) share nothing and inflections (gecesi, geceleri) count as gece.
CPU only, a few hours on 8 cores. Writes data/work/ft-lemma/{ft-lemma.vec, mat.npy, ft.log}; mat.npy holds unit
vectors in rel-words.txt row order (a zero row for a word without a vector).
usage: python 16_lemma_fasttext.py   (needs morph/morph.sh first)"""
import os
import re
import subprocess
import sys
import time

import numpy as np

from common import RAW, REL, WORK

HERE = os.path.join(WORK, 'ft-lemma')
TMP = os.path.join(HERE, 'tmp')
os.makedirs(TMP, exist_ok=True)
LOG = open(os.path.join(HERE, 'ft.log'), 'a')


def log(m):
    print(m, flush=True)
    LOG.write(m + '\n')
    LOG.flush()


def sh(c):
    t = time.time()
    subprocess.run(c, shell=True, check=True)
    log(f'{time.time() - t:.0f}s  {c[:90]}')


def text_lines(path):
    """Article text from the XML dump, markup stripped roughly (the tokenizer keeps only letters anyway)."""
    import bz2
    drop = [re.compile(x, re.S) for x in (r'<ref[^>]*/>', r'<ref.*?</ref>', r'\{\{[^{}]*\}\}', r'\{\|.*?\|\}',
                                           r'\[\[(?:Dosya|File|Resim|Image|Kategori|Category):[^\]]*\]\]', r'<[^>]+>')]
    link = re.compile(r'\[\[(?:[^\]|]*\|)?([^\]]*)\]\]')
    buf, inside = [], False
    for line in bz2.open(path, 'rt', encoding='utf-8', errors='ignore'):
        if not inside:
            i = line.find('<text')
            if i < 0:
                continue
            inside, line = True, line[line.find('>', i) + 1:]
        j = line.find('</text>')
        buf.append(line if j < 0 else line[:j])
        if j >= 0:
            inside = False
            t = ''.join(buf)
            buf = []
            if t.startswith('#'):
                continue
            for _ in range(2):
                for r in drop:
                    t = r.sub(' ', t)
            yield from link.sub(r'\1', t).split('\n')


def main():
    if not os.path.exists(os.path.join(TMP, 'fastText', 'fasttext')):
        sh(f'cd {TMP} && git clone -q --depth 1 https://github.com/facebookresearch/fastText && cd fastText && make -j8 -s')
    lemma = {}
    for l in open(os.path.join(WORK, 'morph', 'forms.tsv'), encoding='utf-8'):
        if l.startswith('#'):
            continue
        f = l.rstrip('\n').split('\t')
        if len(f) >= 2:
            lemma[f[0]] = f[1].split(',')[0]
    log(f'forms {len(lemma)}')
    up = str.maketrans('İI', 'iı')
    tok = re.compile(r"[a-zçğıöşüâîû]+")
    n = hit = 0
    t = time.time()
    with open(os.path.join(TMP, 'corpus.txt'), 'w', encoding='utf-8') as out:
        for line in text_lines(os.path.join(RAW, 'trwiki-latest-pages-articles.xml.bz2')):
            ws = tok.findall(line.translate(up).lower())
            if len(ws) < 3:
                continue
            o = []
            for w in ws:
                m = lemma.get(w)
                if m:
                    hit += 1
                o.append(m or w)
            n += len(ws)
            out.write(' '.join(o) + '\n')
    log(f'corpus {time.time() - t:.0f}s tokens {n} lemmatized {hit / max(n, 1):.2%}')
    sh(f'{TMP}/fastText/fasttext skipgram -input {TMP}/corpus.txt -output {TMP}/ft -dim 300 -epoch 5 -minCount 5 -ws 5 '
       f'-minn 0 -maxn 0 -thread {os.cpu_count()} -verbose 1')
    words, vecs = [], []
    with open(os.path.join(TMP, 'ft.vec'), encoding='utf-8') as f, open(os.path.join(HERE, 'ft-lemma.vec'), 'w', encoding='utf-8') as o:
        total = int(f.readline().split()[0])
        k = min(total, 200000)
        o.write(f'{k} 300\n')
        for _ in range(k):
            line = f.readline()
            o.write(line)
            p = line.rstrip().split(' ')
            words.append(p[0])
            vecs.append(np.array(p[1:], np.float32))
    V = np.stack(vecs)
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
    wi = {w: i for i, w in enumerate(words)}
    for q in ['kobra', 'gece', 'dürbün', 'lastik', 'parmak', 'kayak', 'çamaşır', 'kaleci']:
        if q in wi:
            s = V @ V[wi[q]]
            log(q + ': ' + ', '.join(words[i] for i in np.argsort(-s)[1:13]))
    # the vectors of the table's words, in its row order
    rows = [l.rstrip('\n') for l in open(os.path.join(REL, 'rel-words.txt'), encoding='utf-8')]
    M = np.zeros((len(rows), V.shape[1]), np.float32)
    for r, w in enumerate(rows):
        if w in wi:
            M[r] = V[wi[w]]
    np.save(os.path.join(HERE, 'mat.npy'), M.astype(np.float16))
    log(f'mat.npy: {int(M.any(1).sum())} of {len(rows)} words have a vector')


if __name__ == '__main__':
    main()
