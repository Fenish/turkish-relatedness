"""Build forms.tsv / ascii.tsv from Zemberek output. Driven by morph.sh (stages: surfaces, forms, akeys, ascii)."""
import collections
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import RAW, WORK  # noqa: E402
OUT = os.path.join(WORK, 'morph')
TMP = os.path.join(OUT, 'tmp')
WIKI_TOP = 300_000
SUB_TOP = 50_000
WORD_RE = re.compile(r'^[a-zçğıöşüâîû]{2,40}$')

# derivations that keep the meaning of the base lemma (inflection-like): only used to fall back to the base
# when the derived form is not a vocab word itself
SOFT = {
    'Zero', 'Inf1', 'Inf2', 'PastPart', 'FutPart', 'PresPart', 'AorPart', 'NarrPart',
    'AfterDoingSo', 'WithoutHavingDoneSo', 'WithoutBeingAbleToHaveDoneSo', 'ByDoingSo', 'While',
    'When', 'SinceDoingSo', 'AsLongAs', 'Adamantly', 'EverSince', 'UntilDoingSo', 'AsIf',
    'Able', 'Pass', 'Hastily', 'Almost', 'Start', 'Stay', 'Repeat', 'Rel',
}
ASCII_MAP = str.maketrans('çğıöşüâîû', 'cgiosuaiu')
DIACRITIC = str.maketrans('âîû', 'aiu')


def tr_lower(s):
    return s.replace('İ', 'i').replace('I', 'ı').lower()


def norm(s):
    return tr_lower(s).translate(DIACRITIC)


def fold(s):
    return s.translate(ASCII_MAP)


def lines(path):
    return open(path, encoding='utf8') if os.path.exists(path) else []


def load_vocab():
    core = set()
    for path in [os.path.join(WORK, 'vocab.txt'), os.path.join(WORK, 'vocab-extra.txt')]:
        for line in lines(path):
            w = norm(line.strip())
            if w and not w.startswith('#'):
                core.add(w)
    for line in lines(os.path.join(WORK, 'accept-candidates.txt')):  # optional wider word list, first column
        if line.startswith('#'):
            continue
        w = norm(line.split('\t', 1)[0].strip())
        if w:
            core.add(w)
    dict_any, dict_strong = set(), set()
    for line in open(os.path.join(WORK, 'dict', 'lemmas.txt'), encoding='utf8'):
        if line.startswith('#'):
            continue
        f = line.rstrip('\n').split('\t')
        w = norm(f[0])
        dict_any.add(w)
        if 'K' in f[1] or 'T' in f[1]:
            dict_strong.add(w)
    return core, dict_any, dict_strong


def load_freq():
    freq = collections.Counter()
    sub = []
    for i, line in enumerate(open(os.path.join(RAW, 'tr_full.txt'), encoding='utf8')):
        if i >= SUB_TOP:
            break
        f = line.split()
        if len(f) == 2:
            w = tr_lower(f[0])
            freq[w] += int(f[1])
            sub.append(w)
    wiki = []
    for line in lines(os.path.join(WORK, 'wikifreq.tsv')):  # optional: word<TAB>Wikipedia count
        f = line.rstrip('\n').split('\t')
        w = tr_lower(f[0])
        freq[w] += int(f[1])
        wiki.append((int(f[1]), w))
    wiki.sort(reverse=True)
    return freq, sub, [w for _, w in wiki[:WIKI_TOP]]


def stage_surfaces():
    core, _, _ = load_vocab()
    freq, sub, wiki = load_freq()
    with open(os.path.join(TMP, 'lemmas.txt'), 'w', encoding='utf8') as f:
        for w in sorted(core):
            if WORD_RE.match(w):
                f.write(w + '\n')
    surf = set(w for w in sub + wiki if WORD_RE.match(w))
    surf |= set(w for w in core if WORD_RE.match(w))
    with open(os.path.join(TMP, 'surfaces.txt'), 'w', encoding='utf8') as f:
        for w in sorted(surf):
            f.write(w + '\n')
    print(f'core={len(core)} corpus_surfaces={len(surf)}', file=sys.stderr)


def stage_all_surfaces():
    surf = set(l.strip() for l in open(os.path.join(TMP, 'surfaces.txt'), encoding='utf8'))
    gen = set()
    for line in open(os.path.join(TMP, 'gen.tsv'), encoding='utf8'):
        f = line.rstrip('\n').split('\t')
        if len(f) >= 2 and WORD_RE.match(f[1]):
            gen.add(f[1])
    new = sorted(gen - surf)
    with open(os.path.join(TMP, 'surfaces-gen.txt'), 'w', encoding='utf8') as f:
        for w in new:
            f.write(w + '\n')
    print(f'generated={len(gen)} new={len(new)}', file=sys.stderr)


def parse_analysis(a):
    f = a.split('|', 5)
    if len(f) < 6:
        return None
    item, pos, flags, chain, derivs, long = f
    return (item, pos, flags, [norm(c) for c in chain.split(',')], [d.split('>')[0] for d in derivs.split(',') if d],
            long)


class Lexicon:
    def __init__(self):
        self.core, self.dict_any, self.dict_strong = load_vocab()
        self.union = self.core | self.dict_any

    def ok(self, lemma, derived):
        if lemma in self.core:
            return True
        return lemma in (self.dict_strong if derived else self.union)

    def prior(self, lemma):
        return 1.0 if lemma in self.core else 0.3


BARE_BOOST = 10.0     # surface read as an uninflected dictionary item (kalem, gözyaşı)
P12_PENALTY = 0.2     # 1st/2nd person possessive readings (kale+m+i) are rarer than 3sg/case readings
SOFT_PENALTY = 0.5    # each inflection-like derivation (copula, participle, -ebil, passive ...)
DERIV_PENALTY = 0.7   # lemma reached through a lexical derivation (göz+lük)
CIRCUMFLEX_PENALTY = 0.1  # learned â/î/û items (kalbî) that collide with common inflected forms
MIN_SHARE = 0.15     # a second lemma with at least this share makes the row ambiguous
CLOSED = {'Pron', 'Postp', 'Conj', 'Ques', 'Det', 'Interj'}  # function words: not in the vocabulary but real lemmas
NUM_PENALTY = 0.3    # onu/ona: pronoun o, not the number on
P12 = re.compile(r':P[12](sg|pl)\b')


def candidates(surface, analyses, lex):
    """lemma -> [prior, root, deriv_root, bare]."""
    out = {}
    for a in analyses:
        pa = parse_analysis(a)
        if not pa:
            continue
        item, pos, flags, chain, derivs, long = pa
        if set(flags) & set('PAIR') or pos in ('Punc',):
            continue
        n = len(chain)
        for j in range(n - 1, -1, -1):
            after = derivs[j:]
            if any(d not in SOFT for d in after):
                continue
            hard_before = any(d not in SOFT for d in derivs[:j])
            soft_before = any(d != 'Zero' for d in derivs[:j])
            lemma = chain[j]
            bare = surface == lemma
            # a derived lemma must be a real headword; participles, -ebil etc. only count when read bare
            # (gelecek, dolar), passives also when they are vocabulary words (bulunmak)
            if not lex.ok(lemma, soft_before):
                continue
            if soft_before and not hard_before and not bare and not (
                    lemma in lex.core and set(derivs[:j]) <= {'Zero', 'Pass'}):
                continue
            pr = 1.0 if pos in CLOSED else lex.prior(lemma)
            if pos == 'Num' and not bare:
                pr *= NUM_PENALTY
            for d in after:
                if not (d == 'Zero' and bare):
                    pr *= SOFT_PENALTY
            if hard_before:
                pr *= DERIV_PENALTY
            if P12.search(long):
                pr *= P12_PENALTY
            if j == 0 and re.search('[âîû]', item):
                pr *= CIRCUMFLEX_PENALTY
            if bare and n == 1:
                pr *= BARE_BOOST
            c = out.setdefault(lemma, [0.0, chain[0], None, False])
            if pr > c[0]:
                c[0], c[1] = pr, chain[0]
            if hard_before and c[2] is None:
                c[2] = chain[0]
            c[3] = c[3] or bare
            break
    return out


def read_analyses(paths):
    for path in paths:
        for line in open(path, encoding='utf8'):
            s, _, rest = line.rstrip('\n').partition('\t')
            yield s, (rest.split(' ;; ') if rest else [])


def stage_forms():
    lex = Lexicon()
    freq, _, _ = load_freq()
    gen_of = collections.defaultdict(set)
    for line in open(os.path.join(TMP, 'gen.tsv'), encoding='utf8'):
        f = line.rstrip('\n').split('\t')
        if len(f) >= 2:
            gen_of[f[1]].add(f[0])
    cands = {}
    for s, analyses in read_analyses([os.path.join(TMP, 'ana.tsv'), os.path.join(TMP, 'ana-gen.tsv')]):
        c = candidates(s, analyses, lex)
        if c:
            cands[s] = c
    # EM over lemma mass: each surface's corpus count is split over its lemma readings by prior * lemma mass
    mass = collections.Counter({l: 1.0 + freq.get(l, 0) for c in cands.values() for l in c})
    for _ in range(10):
        new = collections.Counter()
        for s, c in cands.items():
            w = freq.get(s, 0) + 1.0
            z = sum(v[0] * mass[l] for l, v in c.items())
            for l, v in c.items():
                new[l] += w * v[0] * mass[l] / z
        mass = collections.Counter({l: m + 1.0 for l, m in new.items()})
    rows = []
    stats = collections.Counter()
    for s in sorted(cands):
        c = cands[s]
        z = sum(v[0] * mass[l] for l, v in c.items())
        ranked = sorted(((v[0] * mass[l] / z, l) for l, v in c.items()), reverse=True)
        top_share, top = ranked[0]
        keep = [l for sh, l in ranked if sh >= MIN_SHARE]
        root = c[top][2] or c[top][1]
        if len(keep) > 1:
            kind = 'ambiguous'
            lemma = ','.join(keep)
        elif top == s and c[top][2]:
            kind, lemma = 'deriv', top
        else:
            kind, lemma = 'infl', top
        stats[kind + ('/identity' if lemma == s else '')] += 1
        rows.append((s, lemma, kind, top_share, root))
    with open(os.path.join(OUT, 'forms.tsv'), 'w', encoding='utf8') as f:
        f.write('# surface\tlemma\tkind\tscore\troot\n')
        for s, l, k, sc, r in rows:
            f.write(f'{s}\t{l}\t{k}\t{sc:.3f}\t{r}\n')
    with open(os.path.join(TMP, 'lemma-mass.tsv'), 'w', encoding='utf8') as f:
        for l, m in mass.most_common():
            f.write(f'{l}\t{m:.1f}\n')
    print('forms', dict(stats), 'total', len(rows), file=sys.stderr)


def core_surfaces():
    """Turkish spellings to cover in ascii.tsv: core words + every surface whose lemma(s) are core."""
    lex = Lexicon()
    out = set(w for w in lex.core if WORD_RE.match(w))
    for line in open(os.path.join(OUT, 'forms.tsv'), encoding='utf8'):
        if line.startswith('#'):
            continue
        s, l, _, _, _ = line.rstrip('\n').split('\t')
        if any(x in lex.core for x in l.split(',')):
            out.add(s)
    for line in open(os.path.join(TMP, 'gen.tsv'), encoding='utf8'):
        f = line.rstrip('\n').split('\t')
        if len(f) >= 2 and WORD_RE.match(f[1]):
            out.add(f[1])
    return lex, out


def stage_akeys():
    _, surf = core_surfaces()
    keys = sorted(set(fold(s) for s in surf))
    with open(os.path.join(TMP, 'akeys.txt'), 'w', encoding='utf8') as f:
        for k in keys:
            f.write(k + '\n')
    print(f'ascii keys={len(keys)}', file=sys.stderr)


def stage_ascii():
    lex, surf = core_surfaces()
    freq, _, _ = load_freq()
    mass = {}
    for line in open(os.path.join(TMP, 'lemma-mass.tsv'), encoding='utf8'):
        l, m = line.rstrip('\n').split('\t')
        mass[l] = float(m)
    lemma_of = {}
    for line in open(os.path.join(OUT, 'forms.tsv'), encoding='utf8'):
        if not line.startswith('#'):
            f = line.rstrip('\n').split('\t')
            lemma_of[f[0]] = f[1].split(',')[0]
    by_key = collections.defaultdict(set)
    for s in surf:
        by_key[fold(s)].add(s)
    deasc = {}
    extra = 0
    for line in open(os.path.join(TMP, 'ascii.raw'), encoding='utf8'):
        f = line.rstrip('\n').split('\t')
        k = f[0]
        deasc[k] = tr_lower(f[1]) if len(f) > 1 else k
        for a in (f[2].split(' ;; ') if len(f) > 2 and f[2] else []):
            pa = parse_analysis(a)
            if not pa:
                continue
            sform, pos, flags, chain, _, _ = pa
            sform = tr_lower(sform)
            if set(flags) & set('PAIR') or fold(sform) != k or sform in by_key[k]:
                continue
            # accept Zemberek's diacritic-restored reading when it is attested and rooted in our vocab
            if chain[0] in lex.core and freq.get(sform, 0) >= 3:
                by_key[k].add(sform)
                extra += 1
    rows = 0
    with open(os.path.join(OUT, 'ascii.tsv'), 'w', encoding='utf8') as f:
        f.write('# asciiform\tword(s)\n')
        for k in sorted(by_key):
            c = by_key[k]
            if c == {k}:
                continue

            def score(s):
                lem = lemma_of.get(s, s)
                return (freq.get(s, 0), s == deasc.get(k), mass.get(lem, 0.0), s in lex.core)

            ranked = sorted(c, key=score, reverse=True)
            f.write(k + '\t' + ','.join(ranked) + '\n')
            rows += 1
    print(f'ascii rows={rows} zemberek_extra={extra}', file=sys.stderr)


if __name__ == '__main__':
    {'surfaces': stage_surfaces, 'all-surfaces': stage_all_surfaces, 'forms': stage_forms,
     'akeys': stage_akeys, 'ascii': stage_ascii}[sys.argv[1]]()
