"""Pilot: English instructions + constrained 0-3 output, vs the Turkish direct prompt and v5.
usage: python 13p_direct_pilot.py [out.tsv]"""
import math
import os
import sys

import numpy as np

import teacher as T
import direct as RD
from common import GOLD, REL

EXAMPLES = "\n".join(l for l in RD.INSTR_D.split("\n") if " → " in l)
INSTR_E = (
    "You judge Turkish word pairs for word association. A link from word A to word B counts only when "
    "B belongs directly to A's own world: someone hearing A would naturally think of B.\n"
    "Grade the link 0-3:\n"
    "3 = very strong: first things that come to mind; part-whole (an animal's own body part, an object's own part), "
    "synonym or near-synonym, fixed two-word expression (bozuk para, çizgi film), A's main purpose or what A is mainly "
    "used for, the main person of a place.\n"
    "2 = clear and direct: same narrow topic, things typically found together, a kind of A, a well-known property of A.\n"
    "1 = indirect or forced: only linked through a made-up scenario (\"backgammon is played with fingers\", "
    "\"everything is held by hand\") or through a very generic relation (\"animals can be hunted\").\n"
    "0 = unrelated; words that only look or sound alike (çivi-ceviz, kayak-kazak); words that only meet inside an idiom "
    "(para-beş from \"beş para etmez\").\n"
    "The grade is symmetric: A-B and B-A get the same grade. Judge the most common everyday meaning of each word.\n"
    "Answer with a single digit.\n\nExamples:\n" + EXAMPLES.replace(" → ", " -> ")
)


def msgs_e(a, b):
    return [{'role': 'system', 'content': INSTR_E},
            {'role': 'user', 'content': f"A: {a}\nB: {b}\nGrade (0-3):"}]


def score_e(t, pairs, chunk=20000):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20,
                        structured_outputs=StructuredOutputsParams(choice=['0', '1', '2', '3']))
    dig = {d: t.digits[str(d)] for d in range(4)}
    out = np.zeros(len(pairs), np.float32)
    miss = 0
    for s in range(0, len(pairs), chunk):
        res = t.llm.generate([t.prompt(msgs_e, a, b) for a, b in pairs[s:s + chunk]], sp, use_tqdm=False)
        for i, r in enumerate(res):
            lp = r.outputs[0].logprobs[0]
            num = den = 0.0
            for d, tok in dig.items():
                if tok in lp:
                    p = math.exp(lp[tok].logprob)
                    num += d * p
                    den += p
            if den == 0:
                miss += 1
            out[s + i] = num / den if den > 0 else 0.0
    print(f"no digit in top logprobs: {miss}", file=sys.stderr)
    return out


def main():
    here = REL
    rows = []
    for l in open(os.path.join(GOLD, 'strength.tsv'), encoding='utf-8'):
        if l.startswith('#') or not l.strip():
            continue
        f = l.rstrip('\n').split('\t')
        if f[2].isdigit() and (f[0], f[1]) not in RD.SHOTS and (f[1], f[0]) not in RD.SHOTS:
            rows.append((f[0], f[1], int(f[2])))
    extra = [('parmak', 'tavla'), ('parmak', 'zar'), ('tırnak', 'berberlik'), ('gümüş', 'yüzük'), ('yüzük', 'parmak'),
             ('tavla', 'eğlence'), ('parmak', 'satranç'), ('parmak', 'kalem'), ('el', 'piyano'), ('kol', 'saat'),
             ('fil', 'hortum'), ('kedi', 'fare'), ('kulak', 'müzik'), ('burun', 'parfüm'), ('göz', 'kitap'),
             ('ayak', 'top'), ('parmak', 'el'), ('tavla', 'kahvehane'), ('alüminyum', 'boksit'), ('düğün', 'horon')]
    pairs = [(a, b) for a, b, _ in rows]
    allp = pairs + [(b, a) for a, b in pairs] + extra + [(b, a) for a, b in extra]
    t = T.Teacher(gpu=float(os.environ.get('GPU', '0.87')))
    e = score_e(t, allp)
    d = RD.score_d(t, allp)
    n, m = len(pairs), len(extra)
    g = np.array([x for _, _, x in rows])
    lines = [f"pairs {n} (few-shot pairs excluded)"]
    for name, x in [('tr direct', d), ('en constrained', e)]:
        for how, s in [('mean', (x[:n] + x[n:2 * n]) / 2), ('min', np.minimum(x[:n], x[n:2 * n]))]:
            weak = s[g <= 1]
            strong = np.sort(s[g >= 2])
            thr = strong[int(len(strong) * 0.10)]
            lines.append(f"{name} {how}: " + ' '.join(f"g{k}={s[g == k].mean():.2f}" for k in range(4)) +
                         f"  AUC strong/weak {RD.auc(s[g >= 2], weak):.4f}  g1/g0 {RD.auc(s[g == 1], s[g == 0]):.4f}"
                         f"  @90%strong: g1 acc {(s[g == 1] >= thr).mean():.2f} g0 acc {(s[g == 0] >= thr).mean():.2f}")
    lines.append("extra: a b  tr(a>b,b>a)  en(a>b,b>a)")
    for i, (a, b) in enumerate(extra):
        j, k = 2 * n + i, 2 * n + m + i
        lines.append(f"  {a} {b}  {d[j]:.2f},{d[k]:.2f}  {e[j]:.2f},{e[k]:.2f}")
    print('\n'.join(lines))
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, 'direct_en_pilot.tsv')
    with open(out, 'w', encoding='utf-8') as f:
        for i, (a, b, k) in enumerate(rows):
            f.write(f"{a}\t{b}\t{k}\t{d[i]:.3f}\t{d[n + i]:.3f}\t{e[i]:.3f}\t{e[n + i]:.3f}\n")


if __name__ == '__main__':
    main()
