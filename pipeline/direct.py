"""Pilot: graded 0-3 'direct link' prompt vs the yes/no v5 prompt on vocab2/strength.tsv.
usage: python direct.py [out.tsv]"""
import math
import os
import sys

import numpy as np

import teacher as T
from common import GOLD, REL, WORK  # noqa: F401

INSTR_D = (
    "İki Türkçe kelime verilecek: A ve B. A'dan B'ye doğrudan bir çağrışım bağı var mı diye karar veriyorsun. "
    "Soru: B, A'nın kendi dünyasına doğrudan ait mi? Yani A'yı duyan biri B'yi kendiliğinden akla getirir mi?\n"
    "3 = çok güçlü: akla ilk gelenler; parça-bütün, eş/yakın anlam, kalıplaşmış ikili (bozuk para, çizgi film), "
    "A'nın asıl işlevi veya asıl kullanıldığı şey.\n"
    "2 = açık ve doğrudan bağ: aynı dar konu, tipik olarak birlikte bulunan şeyler, A'nın türü veya bilinen bir özelliği.\n"
    "1 = dolaylı veya zorlama: ancak bir senaryo kurarak bağlanıyor (\"tavla parmakla oynanır\", \"her şey elle tutulur\"), "
    "ya da çok genel bir bağ (\"hayvanlar avlanabilir\").\n"
    "0 = ilgisiz; yazılışı/sesi benzeyen kelimeler (çivi-ceviz, kayak-kazak); sadece bir deyimin içinde yan yana gelenler "
    "(\"beş para etmez\" yüzünden para-beş).\n"
    "Sıra önemli değil: A–B ile B–A aynı puanı alır. Bir hayvanın kendi uzvu, bir eşyanın kendi parçası, "
    "bir yerin asıl kişisi 3 alır.\n"
    "Sadece rakamı yaz (0, 1, 2 veya 3).\n\n"
    "Örnekler:\n"
    "parmak – tırnak → 3\nparmak – yüzük → 2\nparmak – güreş → 2\nparmak – tavla → 1\nparmak – zar → 0\n"
    "çay – fincan → 3\nçay – şeker → 2\nçay – akşam → 1\nhayvan – veteriner → 3\nhayvan – avlanmak → 1\n"
    "bozuk – para → 3\npara – beş → 0\nçivi – ceviz → 0\nkalem – kağıt → 3\nkalem – masa → 1\n"
    "deniz – dalga → 3\ndeniz – kum → 2\ndeniz – ekmek → 0\nokul – öğretmen → 3\nokul – otobüs → 1\n"
    "tavla – zar → 3\nkılıç – kın → 3\naslan – yele → 3\nmahkeme – hakim → 3\ntırnak – manikür → 3\ntırnak – berberlik → 0\nkedi – süt → 2\nkedi – yayınevi → 0"
)
SHOTS = {tuple(l.split(' → ')[0].split(' – ')) for l in INSTR_D.split('\n') if ' → ' in l}


def msgs_d(a, b):
    return [{'role': 'system', 'content': INSTR_D},
            {'role': 'user', 'content': f"A: {a}\nB: {b}\nPuan (0-3):"}]


def score_d(t, pairs, chunk=20000):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
    dig = {d: t.digits[str(d)] for d in range(4)}
    out = np.zeros(len(pairs), np.float32)
    for s in range(0, len(pairs), chunk):
        res = t.llm.generate([t.prompt(msgs_d, a, b) for a, b in pairs[s:s + chunk]], sp, use_tqdm=False)
        for i, r in enumerate(res):
            lp = r.outputs[0].logprobs[0]
            num = den = 0.0
            for d, tok in dig.items():
                if tok in lp:
                    p = math.exp(lp[tok].logprob)
                    num += d * p
                    den += p
            out[s + i] = num / den if den > 0 else 0.0
    return out


def auc(pos, neg):
    x = np.concatenate([pos, neg])
    r = x.argsort().argsort() + 1.0
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    here = REL
    rows = []
    for l in open(os.path.join(GOLD, 'strength.tsv'), encoding='utf-8'):
        if l.startswith('#') or not l.strip():
            continue
        f = l.rstrip('\n').split('\t')
        if f[2].isdigit() and (f[0], f[1]) not in SHOTS and (f[1], f[0]) not in SHOTS:
            rows.append((f[0], f[1], int(f[2])))
    extra = [('parmak', 'tavla'), ('parmak', 'zar'), ('tırnak', 'berberlik'), ('gümüş', 'yüzük'), ('yüzük', 'parmak'),
             ('tavla', 'eğlence'), ('düğün', 'horon'), ('alüminyum', 'boksit'), ('boksit', 'maden'), ('parmak', 'el'),
             ('parmak', 'tespih'), ('parmak', 'beş'), ('parmak', 'dokunmak'), ('tavla', 'kahvehane'), ('tavla', 'zar'), ('el', 'piyano'), ('ayak', 'top'), ('göz', 'kitap'), ('kulak', 'müzik'), ('burun', 'parfüm'), ('kol', 'saat'), ('parmak', 'satranç'), ('parmak', 'kalem'), ('kedi', 'fare'), ('fil', 'hortum')]
    pairs = [(a, b) for a, b, _ in rows]
    allp = pairs + [(b, a) for a, b in pairs] + extra + [(b, a) for a, b in extra]
    t = T.Teacher(gpu=float(os.environ.get('GPU', '0.75')))
    d = score_d(t, allp)
    v = t.score(allp, 'v5')
    n, m = len(pairs), len(extra)
    D = (d[:n] + d[n:2 * n]) / 2
    V = (v[:n] + v[n:2 * n]) / 2
    g = np.array([x for _, _, x in rows])
    lines = [f"pairs {n} (few-shot pairs excluded)"]
    for name, s in [('v5 P(evet)', V), ('direct 0-3', D)]:
        lines.append(f"{name}: mean by grade " + ' '.join(f"g{k}={s[g == k].mean():.2f}" for k in range(4)))
        lines.append(f"   AUC strong(>=2) vs weak(<=1) {auc(s[g >= 2], s[g <= 1]):.4f}   "
                     f"AUC g1 vs g0 {auc(s[g == 1], s[g == 0]):.4f}   AUC g3 vs g2 {auc(s[g == 3], s[g == 2]):.4f}")
    lines.append("extra pairs: a b  direct(a>b,b>a)  v5(a>b,b>a)")
    for i, (a, b) in enumerate(extra):
        lines.append(f"  {a} {b}  {d[2 * n + i]:.2f},{d[2 * n + m + i]:.2f}  {v[2 * n + i]:.2f},{v[2 * n + m + i]:.2f}")
    print('\n'.join(lines))
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, 'direct_pilot.tsv')
    with open(out, 'w', encoding='utf-8') as f:
        for (a, b, k), x, y in zip(rows, D, V):
            f.write(f"{a}\t{b}\t{k}\t{x:.3f}\t{y:.3f}\n")


if __name__ == '__main__':
    main()
