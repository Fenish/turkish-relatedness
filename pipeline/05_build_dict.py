#!/usr/bin/env python3
"""Dictionary-based word associations for Turkish words.

Sources (raw files in data/raw/): KeNet (kenet.xml), Turkish Wiktionary dump (trwiktionary.xml.bz2),
optionally TDK Guncel Turkce Sozluk json (gts.json; no open licence, never shipped: obtain it yourself
or run with --no-tdk).  Outputs go to data/work/dict/:
edges.tsv, derived.tsv, dict.npz, lemmas.txt, lemmas_mwe.txt, sample.txt, stats.json
Run: python 05_build_dict.py [--no-tdk]   (needs numpy only; stdlib otherwise)
"""
import bz2, collections, json, math, os, re, sys, time, unicodedata
import xml.etree.ElementTree as ET
import numpy as np

from common import RAW, WORK

HERE = os.path.join(WORK, 'dict')                  # outputs
os.makedirs(HERE, exist_ok=True)
SRC = WORK
VOCAB_A = os.path.join(WORK, 'vocab.txt')
VOCAB_B = os.path.join(WORK, 'vocab-extra.txt')
USE_TDK = '--no-tdk' not in sys.argv
K = 100
T0 = time.time()


def log(*a):
    print('[%6.1fs]' % (time.time() - T0), *a, flush=True)


# ---------------------------------------------------------------- normalisation
def tr_lower(s):
    s = unicodedata.normalize('NFC', s)
    s = s.replace('İ', 'i').replace('I', 'ı').lower()
    return unicodedata.normalize('NFC', s.replace('i̇', 'i'))


_FOLD = str.maketrans('âîûÂÎÛ', 'aiuaiu')


def key(s):
    return tr_lower(s).translate(_FOLD).strip()


TOK = re.compile(r"[a-zçğıöşüâîû]+")


def tokens(s):
    return TOK.findall(tr_lower(s))


# ---------------------------------------------------------------- vocab
def load_vocab():
    words = [w for w in open(VOCAB_A, encoding='utf8').read().split('\n') if w != '']
    words += [w for w in open(VOCAB_B, encoding='utf8').read().split('\n') if w != '']
    wk = [w for w in open(os.path.join(SRC, 'wiki-words.txt'), encoding='utf8').read().split('\n') if w != '']
    assert words == wk, 'vocab order differs from wiki-words.txt'
    kid = {}
    for i, w in enumerate(words):
        kid.setdefault(key(w), i)
    return words, kid


WORDS, KID = load_vocab()
N = len(WORDS)

# ---------------------------------------------------------------- stop / light words
STOP = set(tokens("""
ve veya ya da de ki mi mı mu mü ile için gibi kadar göre ise ama fakat ancak yalnız hem ne
bu şu o bunlar şunlar onlar bunu şunu onu ben sen biz siz kendi kendisi her hiç bazı bütün tüm başka diğer öbür
çok daha en az pek fazla biraz oldukça hep hemen şimdi sonra önce zaman kez kere defa
bir iki üç dört beş altı yedi sekiz dokuz on yirmi otuz kırk elli yüz bin
olmak olan olarak oluşan olup olduğu olması olarak etmek yapmak yapan yapılan yapılır yapılması eylemek kılmak
durum şey nitelik iş kimse kişi biri birisi yer biçim biçimde türlü tür çeşit herhangi belli belirli
olan veren alan eden gelen giden bulunan yer bulunmak bulunan ait ilgili özellik özelliği özellikte
genellikle özellikle bazen sık sıkça yani örneğin vb vs bkz gibi denir denilen dendi söylenir
nasıl neden niçin nerede kim hangi kaç nasıl ise iken ken ise değil var yok
sözü sözcük söz anlamında anlamı anlam kullanılan kullanılır kullanılan kullanma kullanılması
içinde üzerinde üzerine üstüne üzeri üstü altına altında yanına içine elde karşı yerine üzere bakımından birlikte yoluyla
çabucak ansızın birden hâli hali diye önceden çoğunlukla sürekli özgü ilişkin birçok birkaç hiçbir aynı benzer çeşitli genel
muş yeniden olma bağlı konu kalan çıkan gösteren geçen açan doğan getirmek yapılmak yaptırmak sağlamak edilmek getirilmek
şahıs bildirme çokluk teklik olumlu olumsuz şimdiki geçmiş gelecek ayrı sadece yalnızca özel
"""))
GENERIC_HYPER = {key(w) for w in tokens("şey nesne varlık kavram oluşum olay durum eylem hareket madde nitelik özellik nicelik yer kimse kişi konsept meal nokta ögesi öğe etkinlik aktiflik etkililik")}
LIGHT = set(tokens("olmak etmek yapmak kılmak eylemek bulunmak"))
STOP_KEYS = {key(w) for w in STOP}

# ---------------------------------------------------------------- light stemmer
_SUFFIXES = sorted(set("""
lar ler ı i u ü ım im um üm m ın in un ün n sı si su sü ya ye na ne a e yı yi yu yü nı ni nu nü
da de ta te dan den tan ten ndan nden nda nde nın nin nun nün la le yla yle ca ce ça çe
dır dir dur dür tır tir tur tür ymış ymiş ydı ydi dı di du dü tı ti tu tü mış miş muş müş
ları leri ımız imiz umuz ümüz ınız iniz unuz ünüz larımız lerimiz ki ndaki ndeki daki deki
ıcı ici ucu ücü an en yan yen ıp ip up üp arak erek yarak yerek ar er ır ir ur ür mak mek ma me
ış iş uş üş dığı diği duğu düğü tığı tiği tuğu tüğü acak ecek yacak yecek ası esi ması mesi
mak mek malı meli ıl il ul ül ın in ıt it ut üt lı li lu lü sız siz suz süz lık lik luk lük
""".split()), key=len, reverse=True)
_SUF_SET = set(_SUFFIXES)
_SHORT_OK = {'el', 'su', 'ev', 'ot', 'ip', 'ok'}
_SOFT = {'ğ': 'k', 'c': 'ç', 'b': 'p', 'd': 't', 'g': 'k'}
_VOW = 'aeıioöuü'
_HARM = {'a': 'ı', 'ı': 'ı', 'e': 'i', 'i': 'i', 'o': 'u', 'u': 'u', 'ö': 'ü', 'ü': 'ü'}


def _variants(r):
    out = [r]
    if r and r[-1] in _SOFT:
        out.append(r[:-1] + _SOFT[r[-1]])
    if len(r) >= 3 and r[-1] not in _VOW and r[-2] not in _VOW:
        for ch in reversed(r[:-2]):
            if ch in _VOW:
                out.append(r[:-1] + _HARM[ch] + r[-1])
                break
    return out


def _inf(stem):
    for ch in reversed(stem):
        if ch in _VOW:
            return stem + ('mak' if ch in 'aıou' else 'mek')
    return None


_RES_CACHE = {}


def resolve_exact(tok):
    return KID.get(key(tok))


def resolve(tok):
    """token -> vocab id, trying exact match then suffix stripping."""
    if tok in _RES_CACHE:
        return _RES_CACHE[tok]
    t = key(tok)
    r = KID.get(t)
    if r is None and len(t) >= 4:
        seen = {t}
        frontier = [t]
        for _ in range(3):
            nxt = []
            for c in frontier:
                for s in _SUFFIXES:
                    if c.endswith(s) and len(c) - len(s) >= 2:
                        st = c[:-len(s)]
                        for v in _variants(st):
                            if v in seen:
                                continue
                            seen.add(v)
                            nxt.append(v)
                            if len(v) < 3 and v not in _SHORT_OK:
                                continue
                            j = KID.get(v)
                            if j is None:
                                iv = _inf(v)
                                j = KID.get(iv) if iv else None
                            if j is not None:
                                r = j
                                break
                        if r is not None:
                            break
                if r is not None:
                    break
            if r is not None:
                break
            frontier = nxt
    _RES_CACHE[tok] = r
    return r


def usable(i):
    return i is not None and WORDS[i] not in STOP and key(WORDS[i]) not in STOP_KEYS


# ---------------------------------------------------------------- edge store
EDGES = collections.Counter()   # (a_idx, b_idx, type, source) -> number of distinct supporting expressions
DERIVED = set()    # (a_idx, b_idx, source)
LEMMAS = collections.defaultdict(lambda: {'flags': set(), 'pos': set(), 'n_def': 0})
MWE_LEMMAS = collections.defaultdict(set)
GLOSS_DF = collections.Counter()


def add(a, b, typ, src):
    if a is None or b is None or a == b:
        return
    if key(WORDS[a]) in STOP_KEYS or key(WORDS[b]) in STOP_KEYS:
        return
    if typ in ('hyper', 'hypo', 'domain') and (key(WORDS[a]) in GENERIC_HYPER or key(WORDS[b]) in GENERIC_HYPER):
        return
    EDGES[(a, b, typ, src)] += 1


def mwe_edges(toks, typ, src):
    """collocation edges between vocab words of a multiword expression.
    src suffixes: :3 = 3-token expression, :idiom = 4+ tokens, :inf = earlier word of the pair is inflected."""
    ids = []          # (vocab id, inflected?)
    for t in toks:
        if t in STOP or t in LIGHT or len(t) < 2:
            continue
        i = resolve(t)
        if usable(i) and WORDS[i] not in LIGHT and all(i != x[0] for x in ids):
            ids.append((i, key(t) != key(WORDS[i])))
    if len(ids) < 2 or len(ids) > 8:
        return
    nt = len([t for t in toks if t not in STOP])
    base = src if nt <= 2 else (src + ':3' if nt == 3 else src + ':idiom')
    for x in range(len(ids)):
        for y in range(x + 1, len(ids)):
            add(ids[x][0], ids[y][0], typ, base + (':inf' if ids[x][1] else ''))


# ================================================================ KeNet
def parse_kenet():
    path = os.path.join(RAW, 'kenet.xml')
    entries = {}      # entry id -> (lemma, pos)
    synsets = {}
    for ev, el in ET.iterparse(path, events=('end',)):
        if el.tag == 'LexicalEntry':
            lem = el.find('Lemma')
            entries[el.get('id')] = (lem.get('writtenForm'), lem.get('partOfSpeech'))
            el.clear()
        elif el.tag == 'Synset':
            d = el.find('Definition')
            synsets[el.get('id')] = {
                'pos': el.get('partOfSpeech'),
                'members': (el.get('members') or '').split(),
                'def': d.text if d is not None else '',
                'rels': [(r.get('relType'), r.get('target')) for r in el.findall('SynsetRelation')],
            }
            el.clear()
    log('kenet entries', len(entries), 'synsets', len(synsets))
    return entries, synsets


def kenet_edges():
    entries, synsets = parse_kenet()
    # lemma list
    for eid, (lem, pos) in entries.items():
        if lem.startswith('('):
            continue
        k = key(lem)
        if ' ' in k:
            MWE_LEMMAS[k].add('K')
        else:
            LEMMAS[k]['flags'].add('K')
            LEMMAS[k]['pos'].add(pos)

    def erank(m):
        mt = re.search(r'-(\d+)$', m)
        return int(mt.group(1)) if mt else 0

    def single_ids(sid):
        out = {}
        for m in synsets[sid]['members']:
            lem = entries[m][0]
            if lem.startswith('(') or ' ' in lem.strip():
                continue
            i = resolve_exact(lem)
            if i is not None:
                out[i] = min(out.get(i, 9), erank(m))
        return out

    def head_ids(sid):
        """single-word members + head (last token) of multiword members."""
        out = dict(SINGLE[sid])
        for m in synsets[sid]['members']:
            lem = entries[m][0].strip()
            if lem.startswith('(') or ' ' not in lem:
                continue
            i = resolve_exact(lem.split()[-1])
            if i is not None and i not in out:
                out[i] = 0
        return out

    def S(rank, depth=None):
        return 'kenet' + (':d%d' % depth if depth else '') + (':r%d' % rank if rank else '')

    SINGLE = {sid: single_ids(sid) for sid in synsets}
    HEAD = {sid: head_ids(sid) for sid in synsets}

    for sid, s in synsets.items():
        ids = SINGLE[sid]
        items = list(ids.items())
        for x in range(len(items)):
            for y in range(x + 1, len(items)):
                add(items[x][0], items[y][0], 'syn', S(max(items[x][1], items[y][1])))
        for m in s['members']:
            lem = entries[m][0].strip()
            if ' ' in lem and not lem.startswith('('):
                mwe_edges(tokens(lem), 'colloc', 'kenet')
        if s['def'] and ids and not s['def'].startswith('Bir '):
            toks = set(tokens(s['def']))
            for a, r in items:
                for t in toks:
                    if t in STOP:
                        continue
                    b = resolve(t)
                    if usable(b) and b != a:
                        add(a, b, 'gloss', S(r))
    hyper = collections.defaultdict(list)
    for sid, s in synsets.items():
        for rt, tg in s['rels']:
            if tg not in synsets:
                continue
            if rt in ('hypernym', 'instance_hypernym'):
                hyper[sid].append(tg)
            elif rt in ('mero_part', 'mero_member', 'mero_substance', 'holo_part', 'holo_member', 'holo_substance'):
                whole_first = rt.startswith('mero')
                for a, ra in SINGLE[sid].items():
                    for b, rb in SINGLE[tg].items():
                        r = max(ra, rb)
                        if whole_first:
                            add(a, b, 'mero', S(r)); add(b, a, 'holo', S(r))
                        else:
                            add(a, b, 'holo', S(r)); add(b, a, 'mero', S(r))
            elif rt == 'antonym':
                for a, ra in SINGLE[sid].items():
                    for b, rb in SINGLE[tg].items():
                        add(a, b, 'ant', S(max(ra, rb)))
            elif rt in ('also', 'attribute'):
                for a, ra in SINGLE[sid].items():
                    for b, rb in SINGLE[tg].items():
                        add(a, b, 'related', S(max(ra, rb)))
            elif rt == 'domain_topic':
                for a, ra in SINGLE[sid].items():
                    for b in HEAD[tg]:
                        add(a, b, 'domain', S(ra))
    for sid in synsets:
        cur = {sid}
        seen = {sid}
        for depth in (1, 2, 3):
            nxt = set()
            for c in cur:
                for p in hyper.get(c, ()):
                    if p not in seen:
                        nxt.add(p); seen.add(p)
            for a, ra in SINGLE[sid].items():
                for p in nxt:
                    for b in HEAD[p]:
                        add(a, b, 'hyper', S(ra, depth))
                        add(b, a, 'hypo', S(ra, depth))
            cur = nxt
            if not cur:
                break
    log('after kenet edges', len(EDGES))


# ================================================================ TDK
def tdk_edges():
    path = os.path.join(RAW, 'gts.json')
    data = json.load(open(path, encoding='utf8'))
    for e in data:
        madde = re.sub(r'\s*\(.*?\)\s*', ' ', e['madde']).strip()
        mk = key(madde)
        if not mk:
            continue
        multi = ' ' in mk
        h = None if multi else KID.get(mk)
        if multi:
            MWE_LEMMAS[mk].add('T')
            toks = tokens(madde)
            mwe_edges(toks, 'colloc', 'tdk')
            continue
        L = LEMMAS[mk]
        L['flags'].add('T')
        senses = e.get('anlamlarListe') or []
        for a in senses:
            for o in a.get('ozelliklerListe') or []:
                if o['tur'] == '3':
                    L['pos'].add(o['tam_adi'])
        for a in senses:
            for t in set(tokens(a.get('anlam') or '')):
                GLOSS_DF[t] += 1
        if h is None:
            continue
        for si, a in enumerate(senses):
            props0 = a.get('ozelliklerListe') or []
            pen = 2 if any(o['tur'] == '4' and o['tam_adi'] in ('argo', 'eskimiş', 'ağızlardan') for o in props0) else 0
            rk = min(3, si + max(int(e.get('kac') or 1) - 1, 0) + pen)
            SR = 'tdk' + (':r%d' % rk if rk else '')
            txt = (a.get('anlam') or '').strip()
            props = a.get('ozelliklerListe') or []
            if txt.startswith('►'):
                tgt = txt[1:].strip()
                for part in re.split(r'[,;]', tgt):
                    ts = tokens(part)
                    if len(ts) == 1:
                        j = resolve_exact(ts[0])
                        if usable(j):
                            add(h, j, 'syn', SR)
                continue
            for o in props:
                if o['tur'] == '1':     # field of science
                    for t in tokens(o['tam_adi']):
                        if t in ('bilimi', 'bilim', 'b'):
                            continue
                        j = resolve(t)
                        if usable(j):
                            add(h, j, 'domain', SR)
            # synonym list after ';'
            body = re.sub(r'\([^)]*\)', ' ', txt)
            if ';' in body:
                tail = body.rsplit(';', 1)[1]
                main = body.rsplit(';', 1)[0]
                parts = [p.strip() for p in tail.split(',') if p.strip()]
                if parts and all(len(p.split()) <= 2 for p in parts):
                    for p in parts:
                        ts = tokens(p)
                        if len(ts) == 1:
                            j = resolve_exact(ts[0])
                            if usable(j):
                                add(h, j, 'syn', SR)
                        elif len(ts) == 2:
                            j = resolve_exact(ts[-1])
                            if usable(j):
                                add(h, j, 'related', SR)
                else:
                    main = body
            else:
                main = body
                parts = [p.strip() for p in body.split(',') if p.strip()]
                if parts and len(parts) <= 3 and all(len(p.split()) == 1 for p in parts):
                    for p in parts:
                        j = resolve_exact(p)
                        if usable(j):
                            add(h, j, 'syn', SR)
                    continue
            if si < 4:
                for t in set(tokens(main)):
                    if t in STOP:
                        continue
                    j = resolve(t)
                    if usable(j) and j != h:
                        add(h, j, 'gloss', SR)
        # compounds / phrases
        bl = e.get('birlesikler') or ''
        for item in [x.strip() for x in bl.split(',') if x.strip()]:
            item = re.sub(r'\([^)]*\)', ' ', item)
            ts = tokens(item)
            ik = key(item)
            if len(ts) >= 2:
                mwe_edges(ts, 'colloc', 'tdk')
            elif len(ts) == 1:
                j = KID.get(ik)
                if usable(j) and j != h and ik.startswith(mk[:max(3, len(mk) - 1)]):
                    DERIVED.add((h, j, 'tdk'))
    log('after tdk edges', len(EDGES), 'derived', len(DERIVED))


# ================================================================ Wiktionary
WIKT_SEC = os.path.join(RAW, 'wikt_tr_sections.jsonl')


def extract_wikt_sections():
    if os.path.exists(WIKT_SEC):
        return
    log('extracting wiktionary Turkish sections (one-off)')
    out = open(WIKT_SEC, 'w', encoding='utf8')
    ns = None; buf = []; intext = False; title = None
    with bz2.open(os.path.join(RAW, 'trwiktionary.xml.bz2'), 'rt', encoding='utf8') as f:
        for line in f:
            if '<page>' in line:
                title = None; ns = None; buf = []; intext = False
            elif intext:
                if '</text>' in line:
                    buf.append(line.split('</text>')[0]); intext = False
                else:
                    buf.append(line)
            elif '<title>' in line:
                title = re.search(r'<title>(.*?)</title>', line).group(1)
            elif '<ns>' in line:
                ns = re.search(r'<ns>(.*?)</ns>', line).group(1)
            elif '<text' in line and 'xml:space' in line:
                t = line.split('>', 1)[1]
                if '</text>' in t:
                    buf = [t.split('</text>')[0]]
                else:
                    buf = [t]; intext = True
            if '</page>' in line and ns == '0' and buf:
                txt = ''.join(buf)
                m = re.search(r'(?m)^==\s*Türkçe\s*==\s*$', txt)
                if m:
                    rest = txt[m.end():]
                    m2 = re.search(r'(?m)^==[^=].*$', rest)
                    sec = rest[:m2.start()] if m2 else rest
                    out.write(json.dumps({'t': title, 's': sec}, ensure_ascii=False) + '\n')
    out.close()


FORM_WORDS = set(tokens('şahıs çokluk teklik bildirme'))
PLACE_WORDS = set(tokens('köy mahalle belde ilçe ilçesine ilinin ilçesinin'))
W_POS = {'ad', 'eylem', 'ön ad', 'belirteç', 'ünlem', 'adıl', 'edat', 'bağlaç', 'sayı adı', 'sıral sayı',
         'yardımcı eylem', 'özel ad', 'deyim', 'atasözü', 'ifade'}
W_LIST = {
    'eş anlamlılar': 'syn', 'eş anlamlı': 'syn',
    'karşıt anlamlılar': 'ant', 'zıt anlamlılar': 'ant', 'zıt kavramlar': 'ant',
    'üst kavramlar': 'hyper', 'alt kavramlar': 'hypo',
    'i̇lgili sözcükler': 'related', 'ilgili sözcükler': 'related', 'i̇lgili kavramlar': 'related',
    'ilgili kavramlar': 'related', 'i̇lgili kelimeler': 'related', 'ilgili kelimeler': 'related',
    'yan kavramlar': 'related', 'benzer sözcükler': 'related', 'benzer kelimeler': 'related',
    'ayrıca bakınız': 'related',
    'türetilmiş kavramlar': 'derived', 'türetilmiş sözcükler': 'derived',
    'birleşik eylemler': 'colloc', 'sözcük birliktelikleri': 'colloc', 'kelime birliktelikleri': 'colloc',
    'deyimler': 'colloc', 'atasözleri': 'colloc',
}
RE_HEAD = re.compile(r'(?m)^(={3,5})\s*(.*?)\s*\1\s*$')
RE_LINK = re.compile(r'\[\[([^\]\|#]+)(?:#[^\]\|]*)?(?:\|([^\]]*))?\]\]')
RE_TPL = re.compile(r'\{\{[^{}]*\}\}')
RE_T = re.compile(r'\{\{\s*t\s*\|([^{}]*)\}\}')


def strip_templates(s):
    for _ in range(4):
        s2 = RE_TPL.sub(' ', s)
        if s2 == s:
            break
        s = s2
    return s


def wikt_edges():
    extract_wikt_sections()
    n = 0
    for line in open(WIKT_SEC, encoding='utf8'):
        rec = json.loads(line)
        title, sec = rec['t'], rec['s']
        tk = key(title)
        if not tk or ':' in tk:
            continue
        multi = ' ' in tk
        heads = list(RE_HEAD.finditer(sec))
        blocks = []
        for i, m in enumerate(heads):
            end = heads[i + 1].start() if i + 1 < len(heads) else len(sec)
            blocks.append((tr_lower(m.group(2)).replace('i̇', 'i'), sec[m.end():end]))
        has_pos = False
        poses = set()
        for name, body in blocks:
            if name in W_POS:
                has_pos = True; poses.add(name)
        if not has_pos:
            continue
        n += 1
        if multi:
            MWE_LEMMAS[tk].add('W')
            toks = tokens(title)
            mwe_edges(toks, 'colloc', 'wikt')
            continue
        L = LEMMAS[tk]
        L['flags'].add('W'); L['pos'].update(poses)
        h = KID.get(tk)
        for name, body in blocks:
            if name in W_POS:
                for di, dl in enumerate(re.findall(r'(?m)^#(?![#*:;])\s*(.*)$', body)):
                    SR = 'wikt' + (':r%d' % min(di, 3) if di else '')
                    dl2 = dl
                    for tm in RE_T.finditer(dl2):
                        if h is not None:
                            for p in tm.group(1).split('|'):
                                if '=' in p:
                                    continue
                                for t in tokens(p):
                                    j = resolve(t)
                                    if usable(j) and j != h:
                                        add(h, j, 'domain', SR)
                    dl2 = strip_templates(dl2)
                    links = [m.group(1) for m in RE_LINK.finditer(dl2)]
                    text = RE_LINK.sub(lambda m: (m.group(2) or m.group(1)), dl2)
                    tset = set(tokens(text))
                    if tset & FORM_WORDS or (tset & PLACE_WORDS and 'bağlı' in tset):
                        continue
                    for t in tset:
                        GLOSS_DF[t] += 1
                    if h is None:
                        continue
                    toks = set(tokens(text))
                    for lk in links:
                        toks.update(tokens(lk))
                    # trailing synonym list "...; a, b" or ", [[x]]" is handled as gloss only
                    for t in toks:
                        if t in STOP:
                            continue
                        j = resolve(t)
                        if usable(j) and j != h:
                            add(h, j, 'gloss', SR)
            elif name in W_LIST and h is not None:
                typ = W_LIST[name]
                targets = [m.group(1) for m in RE_LINK.finditer(body)]
                if not targets:
                    for ln in body.split('\n'):
                        ln = ln.strip()
                        if ln.startswith('*'):
                            targets += [x.strip() for x in re.sub(r'\{\{.*?\}\}', '', ln.lstrip('*')).split(',') if x.strip()]
                for tg in targets:
                    ts = tokens(tg)
                    if not ts:
                        continue
                    if len(ts) == 1:
                        j = resolve(ts[0]) if typ != 'derived' else KID.get(key(tg))
                        if usable(j) and j != h:
                            if typ == 'derived':
                                DERIVED.add((h, j, 'wikt'))
                            elif typ in ('colloc',) and name in ('deyimler', 'atasözleri'):
                                add(h, j, 'colloc', 'wikt:idiom')
                            else:
                                add(h, j, typ, 'wikt')
                    else:
                        if typ in ('hyper', 'hypo'):
                            j = resolve(ts[-1])
                            if usable(j) and j != h:
                                add(h, j, typ, 'wikt')
                        else:
                            mwe_edges(ts, 'colloc', 'wikt')
    log('wikt entries with POS', n, 'edges now', len(EDGES))


# ================================================================ rule-based derivation
_S1 = ['lık', 'lik', 'luk', 'lük', 'cı', 'ci', 'cu', 'cü', 'çı', 'çi', 'çu', 'çü', 'lı', 'li', 'lu', 'lü', 'sız', 'siz', 'suz',
       'süz', 'cık', 'cik', 'cuk', 'cük', 'çık', 'çik', 'çuk', 'çük', 'la', 'le', 'laş', 'leş', 'lan', 'len', 'sal', 'sel',
       'msı', 'msi', 'ca', 'ce', 'ça', 'çe', 'cığ', 'ciğ']
_S2 = ['', 'mak', 'mek', 'ma', 'me', 'lık', 'lik', 'luk', 'lük', 'sız', 'siz', 'suz', 'süz', 'cı', 'ci', 'cu', 'cü', 'lı', 'li',
       'lu', 'lü', 'ış', 'iş', 'uş', 'üş', 'tır', 'tir', 'tur', 'tür', 'ıcı', 'ici', 'ucu', 'ücü']
_SOFT_BACK = {'k': 'ğ', 'ç': 'c', 'p': 'b', 't': 'd'}


def derived_rules():
    cands = {}
    for k, i in KID.items():
        if len(k) < 3 or not re.fullmatch(r"[a-zçğıöşü]+", k):
            continue
        cands.setdefault(k, i)
    n0 = len(DERIVED)
    for a, ia in cands.items():
        if key(WORDS[ia]) in STOP_KEYS or len(a) > 9:
            continue
        stems = [a]
        if a[-1] in _SOFT_BACK:
            stems.append(a[:-1] + _SOFT_BACK[a[-1]])
        for si, st in enumerate(stems):
            for s1 in _S1:
                for s2 in _S2:
                    suf = s1 + s2
                    if si == 1 and suf[0] not in _VOW and False:
                        continue
                    b = st + suf
                    ib = cands.get(b)
                    if ib is not None and ib != ia and key(WORDS[ib]) not in STOP_KEYS:
                        DERIVED.add((ia, ib, 'rule'))
    log('derived by rule', len(DERIVED) - n0)


# ================================================================ aggregation
BASE = {'syn': 0.85, 'colloc': 0.50, 'related': 0.55, 'hyper': 0.55, 'hypo': 0.55, 'mero': 0.55,
        'holo': 0.55, 'ant': 0.45, 'domain': 0.25, 'gloss2': 0.33, 'gloss1': 0.14}
BITS = ['syn', 'colloc', 'related', 'hyper', 'hypo', 'mero', 'holo', 'ant', 'domain', 'gloss2', 'gloss1']
TYPE_BIT = {t: 1 << i for i, t in enumerate(BITS)}
DIRECTIONAL = ('hyper', 'hypo', 'mero', 'holo')
RANK_MULT = [1.0, 0.8, 0.6, 0.5]
DEPTH_MULT = {1: 1.0, 2: 0.75, 3: 0.5}


def edge_weight(typ, src):
    w = BASE[typ]
    for part in src.split(':')[1:]:
        if part == 'idiom':
            w *= 0.35
        elif part == '3':
            w *= 0.7
        elif part == 'inf':
            w *= 0.6
        elif part[0] == 'r':
            w *= RANK_MULT[min(int(part[1:]), 3)]
        elif part[0] == 'd':
            w *= DEPTH_MULT[int(part[1:])]
    if src.startswith('wikt') and typ in ('gloss1', 'gloss2'):
        w *= 1.1
    return w


def aggregate():
    gl = set((a, b) for (a, b, t, s) in EDGES if t == 'gloss')
    hub = collections.defaultdict(set)
    for (a, b, t, s) in EDGES:
        hub[(t, b)].add(a)
    ndocs = 250000.0
    grp = {}          # (lo, hi, tt, srcbase) -> [max_w, N]
    dmask = collections.defaultdict(int)
    cpart = collections.defaultdict(set)
    for (a, b, t, s), cnt in EDGES.items():
        lo, hi = (a, b) if a < b else (b, a)
        base = s.split(':')[0]
        if t == 'gloss':
            tt = 'gloss2' if (b, a) in gl else 'gloss1'
            w = edge_weight(tt, s)
            df = GLOSS_DF.get(key(WORDS[b]), 1) + 1
            w *= max(0.3, min(1.1, math.log(ndocs / df) / math.log(ndocs / 8)))
            dmask[(a, b)] |= TYPE_BIT[tt]; dmask[(b, a)] |= TYPE_BIT[tt]
        else:
            tt = t
            dmask[(a, b)] |= TYPE_BIT[t]
            if t not in DIRECTIONAL:
                dmask[(b, a)] |= TYPE_BIT[t]
            if t in ('hypo', 'holo'):
                continue             # mirror of hyper / mero records; weight counted once
            w = edge_weight(t, s)
            if t in ('hyper', 'mero', 'domain'):
                w *= 1.0 / (1.0 + 0.3 * math.log2(1 + len(hub[(t, b)]) / 8.0))
            if t == 'colloc':
                cpart[a].add(b); cpart[b].add(a)
        g = grp.setdefault((lo, hi, tt, base), [0.0, 0])
        g[0] = max(g[0], w); g[1] += cnt
    agg = {}
    for (lo, hi, tt, base), (w, n) in grp.items():
        w = 1.0 - (1.0 - w) ** (1.0 + 0.35 * (min(n, 8) - 1))
        if tt == 'colloc':
            w *= 1.0 / (1.0 + 0.3 * math.log2(1 + max(len(cpart[lo]), len(cpart[hi])) / 4.0))
        prod, _ = agg.get((lo, hi), (1.0, 0))
        agg[(lo, hi)] = (prod * (1.0 - w), 0)
    out = {}
    for (lo, hi), (prod, _) in agg.items():
        out[(lo, hi)] = 1.0 - prod
    return out, dmask


def write_outputs(agg, dmask):
    # edges.tsv
    rows = sorted((WORDS[a], WORDS[b], t, s) for a, b, t, s in EDGES)
    with open(os.path.join(HERE, 'edges.tsv'), 'w', encoding='utf8') as f:
        for r in rows:
            f.write('\t'.join(r) + '\n')
    with open(os.path.join(HERE, 'derived.tsv'), 'w', encoding='utf8') as f:
        for a, b, s in sorted((WORDS[a], WORDS[b], s) for a, b, s in DERIVED):
            f.write('%s\t%s\tderived\t%s\n' % (a, b, s))
    # npz
    nb = [[] for _ in range(N)]
    for (lo, hi), sc in agg.items():
        nb[lo].append((sc, hi, dmask.get((lo, hi), 0))); nb[hi].append((sc, lo, dmask.get((hi, lo), 0)))
    ids = np.full((N, K), -1, np.int32)
    score = np.zeros((N, K), np.float32)
    tmask = np.zeros((N, K), np.uint16)
    for i in range(N):
        lst = sorted(nb[i], key=lambda x: (-x[0], x[1]))[:K]
        for j, (sc, o, m) in enumerate(lst):
            ids[i, j] = o; score[i, j] = sc; tmask[i, j] = m
    np.savez_compressed(os.path.join(HERE, 'dict.npz'), ids=ids, score=score, typemask=tmask,
                        type_bits=np.array(list(TYPE_BIT.keys())), type_bit_values=np.array(list(TYPE_BIT.values())))
    return ids, score, tmask, nb


def write_lemmas():
    vocab_keys = set(KID)
    rows = []
    for k, L in LEMMAS.items():
        if not re.fullmatch(r"[a-zçğıöşüâîû]+", k):
            continue
        fl = ''.join(c for c in 'KWT' if c in L['flags'])
        rows.append((k, fl, 1 if k in vocab_keys else 0, GLOSS_DF.get(k, 0), ','.join(sorted(L['pos']))[:60]))
    rows.sort(key=lambda r: (-len(r[1]), -r[3], r[0]))
    with open(os.path.join(HERE, 'lemmas.txt'), 'w', encoding='utf8') as f:
        f.write('# lemma\tsources(K=KeNet W=Wiktionary T=TDK)\tin_vocab\tgloss_df\tpos\n')
        for r in rows:
            f.write('%s\t%s\t%d\t%d\t%s\n' % r)
    with open(os.path.join(HERE, 'missing_common.txt'), 'w', encoding='utf8') as f:
        f.write('# single-word lemmas NOT in vocab, in >=2 dictionaries, by definition frequency (gloss_df)\n# lemma\tsources\tgloss_df\tpos\n')
        for r in sorted((r for r in rows if r[2] == 0 and len(r[1]) >= 2), key=lambda r: -r[3])[:6000]:
            f.write('%s\t%s\t%d\t%s\n' % (r[0], r[1], r[3], r[4]))
    with open(os.path.join(HERE, 'lemmas_mwe.txt'), 'w', encoding='utf8') as f:
        for k in sorted(MWE_LEMMAS):
            f.write('%s\t%s\n' % (k, ''.join(sorted(MWE_LEMMAS[k]))))
    return len(rows), len(MWE_LEMMAS)


TYPE_LETTER = [('syn', 'S'), ('colloc', 'C'), ('related', 'R'), ('hyper', 'U'), ('hypo', 'D'), ('mero', 'M'),
               ('holo', 'H'), ('ant', 'A'), ('domain', 'T'), ('gloss2', 'G'), ('gloss1', 'g')]
SAMPLE = 'kalp köpek plaj belgesel ağaç güneş kayak bozuk çivi ceviz okul gül diş el su anne demir oyun tatil dondurma'.split()


def write_sample(ids, score, tmask):
    with open(os.path.join(HERE, 'sample.txt'), 'w', encoding='utf8') as f:
        f.write('# word: neighbor(score,types) ; types S=syn C=colloc R=related U=hypernym D=hyponym M=mero H=holo A=ant T=domain G=gloss two-way g=gloss one-way\n\n')
        for w in SAMPLE:
            i = KID.get(key(w))
            if i is None:
                f.write('%s: NOT IN VOCAB\n\n' % w); continue
            parts = []
            for j in range(K):
                if ids[i, j] < 0:
                    break
                tl = ''.join(l for t, l in TYPE_LETTER if tmask[i, j] & TYPE_BIT[t])
                parts.append('%s(%.2f,%s)' % (WORDS[ids[i, j]], score[i, j], tl))
            f.write('%s [%d]: %s\n\n' % (w, len(parts), ' '.join(parts)))


def main():
    kenet_edges()
    if USE_TDK and os.path.exists(os.path.join(RAW, 'gts.json')):
        tdk_edges()
    else:
        log('TDK step skipped (--no-tdk or data/raw/gts.json missing)')
    wikt_edges()
    derived_rules()
    log('total raw edge records', len(EDGES))
    agg, dmask = aggregate()
    log('aggregated pairs', len(agg))
    ids, score, tmask, nb = write_outputs(agg, dmask)
    nl, nm = write_lemmas()
    write_sample(ids, score, tmask)
    deg = np.array([len(x) for x in nb])
    bysrc = collections.Counter()
    bytype = collections.Counter()
    for a, b, t, s in EDGES:
        bysrc[s.split(':')[0]] += 1; bytype[t] += 1
    cov_src = {}
    for src in ('kenet', 'tdk', 'wikt'):
        c = set()
        for a, b, t, s in EDGES:
            if s.split(':')[0] == src:
                c.add(a); c.add(b)
        cov_src[src] = len(c)
    stats = {
        'vocab_rows': N, 'edge_records': len(EDGES), 'pairs': len(agg), 'derived': len(DERIVED),
        'rows_with_edge': int((deg > 0).sum()), 'rows_ge5': int((deg >= 5).sum()), 'rows_full_K': int((deg >= K).sum()),
        'median_deg': float(np.median(deg)), 'by_source': dict(bysrc), 'by_type': dict(bytype),
        'vocab_rows_touched_per_source': cov_src, 'lemmas': nl, 'mwe_lemmas': nm,
    }
    json.dump(stats, open(os.path.join(HERE, 'stats.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
