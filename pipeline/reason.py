"""Pilot: borderline pairs get a one-sentence rationale before the 0-3 grade (Turkish direct prompt).
Reads direct_en_pilot.tsv (a b grade tr_ab tr_ba en_ab en_ba); pairs whose tr mean is in [LO, HI] are re-graded.
usage: python reason.py"""
import math
import os
import sys

import numpy as np

import teacher as T
import direct as RD
from common import GOLD, REL, WORK  # noqa: F401

LO, HI = float(os.environ.get('LO', '0.8')), float(os.environ.get('HI', '2.2'))

INSTR_R = RD.INSTR_D.replace(
    "Sadece rakamı yaz (0, 1, 2 veya 3).\n\n",
    "Önce tek kısa cümleyle bağın ne olduğunu yaz: B gerçekten A'nın kendi dünyasında mı, yoksa ancak bir senaryo "
    "kurarak mı bağlanıyor? Sonra puanı ver.\nBiçim:\nGerekçe: <tek cümle>\nPuan: <0-3>\n\n"
    "Gerekçe örnekleri:\n"
    "parmak – tavla → Gerekçe: Tavla parmakla oynanır ama her oyun elle oynanır; parmak tavlayı akla getirmez. Puan: 1\n"
    "parmak – tırnak → Gerekçe: Tırnak parmağın kendi parçasıdır. Puan: 3\n"
    "dede – nine → Gerekçe: Büyükanne ve büyükbaba akla birlikte gelen bir ikilidir. Puan: 3\n"
    "çöl – deve → Gerekçe: Deve çölün simge hayvanıdır, çöl denince akla gelir. Puan: 3\n"
    "kafa – kafe → Gerekçe: Sadece yazılışları benziyor, anlam bağı yok. Puan: 0\n"
    "parmak – satranç → Gerekçe: Satranç taşları elle oynanır ama bu her oyun için geçerli; doğrudan bağ yok. Puan: 1\n\n")


def msgs_r(a, b):
    return [{'role': 'system', 'content': INSTR_R},
            {'role': 'user', 'content': f"A: {a}\nB: {b}"}]


def score_r(t, pairs):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    heads = [t.prompt(msgs_r, a, b) + "Gerekçe:" for a, b in pairs]
    gen = t.llm.generate(heads, SamplingParams(temperature=0, max_tokens=70, stop=['\n', 'Puan']), use_tqdm=False)
    why = [g.outputs[0].text.strip() for g in gen]
    sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20,
                        structured_outputs=StructuredOutputsParams(choice=['0', '1', '2', '3']))
    res = t.llm.generate([h + " " + w + "\nPuan: " for h, w in zip(heads, why)], sp, use_tqdm=False)
    out = np.zeros(len(pairs), np.float32)
    for i, r in enumerate(res):
        lp = r.outputs[0].logprobs[0]
        num = den = 0.0
        for d in range(4):
            tok = t.digits[str(d)]
            if tok in lp:
                p = math.exp(lp[tok].logprob)
                num += d * p
                den += p
        out[i] = num / den if den > 0 else 0.0
    return out, why


def main():
    here = REL
    R = [l.rstrip('\n').split('\t') for l in open(os.path.join(here, 'direct_en_pilot.tsv'), encoding='utf-8')]
    g = np.array([int(r[2]) for r in R])
    tr = np.array([(float(r[3]) + float(r[4])) / 2 for r in R])
    idx = [i for i in range(len(R)) if LO <= tr[i] <= HI]
    extra = [('parmak', 'tavla'), ('parmak', 'zar'), ('tırnak', 'berberlik'), ('parmak', 'satranç'),
             ('parmak', 'kalem'), ('el', 'piyano'), ('göz', 'kitap'), ('tavla', 'kahvehane'), ('fil', 'hortum'),
             ('kol', 'saat'), ('burun', 'parfüm'), ('yüzük', 'parmak'), ('inek', 'ahır'), ('fare', 'peynir')]
    pairs = [(R[i][0], R[i][1]) for i in idx]
    allp = pairs + [(b, a) for a, b in pairs] + extra + [(b, a) for a, b in extra]
    t = T.Teacher(gpu=float(os.environ.get('GPU', '0.87')))
    s, why = score_r(t, allp)
    n, m = len(pairs), len(extra)
    new = tr.copy()
    new[idx] = (s[:n] + s[n:2 * n]) / 2
    lines = [f"borderline {n}/{len(R)} in [{LO},{HI}]"]
    for name, x in [('tr direct', tr), ('tr + reason', new)]:
        strong = np.sort(x[g >= 2])
        thr = strong[int(len(strong) * 0.10)]
        best = max((((x >= c) == (g >= 2)).mean(), c) for c in np.arange(0.5, 3, 0.05))
        lines.append(f"{name}: AUC strong/weak {RD.auc(x[g >= 2], x[g <= 1]):.4f} g1/g0 {RD.auc(x[g == 1], x[g == 0]):.4f}"
                     f" @90%strong g1 acc {(x[g == 1] >= thr).mean():.2f} g0 acc {(x[g == 0] >= thr).mean():.2f}"
                     f" best acc {best[0]:.3f}@{best[1]:.2f}")
    sub = np.array(idx)
    lines.append(f"borderline only: AUC strong/weak before {RD.auc(tr[sub][g[sub] >= 2], tr[sub][g[sub] <= 1]):.4f}"
                 f" after {RD.auc(new[sub][g[sub] >= 2], new[sub][g[sub] <= 1]):.4f}")
    lines.append("extra (a>b, b>a):")
    for i, (a, b) in enumerate(extra):
        j, k = 2 * n + i, 2 * n + m + i
        lines.append(f"  {a} {b}  {s[j]:.2f},{s[k]:.2f}  | {why[j][:110]}")
    print('\n'.join(lines))
    with open(os.path.join(here, 'reason_pilot.tsv'), 'w', encoding='utf-8') as f:
        for q, i in enumerate(idx):
            f.write(f"{R[i][0]}\t{R[i][1]}\t{g[i]}\t{tr[i]:.3f}\t{new[i]:.3f}\t{why[q]}\t{why[n + q]}\n")


if __name__ == '__main__':
    main()
