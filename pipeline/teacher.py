"""Teacher: Qwen3.5-9B-AWQ (vLLM) scores P(related) for Turkish word pairs from next-token logprobs.
Library; CLI in 08_label.py / 08a_teacher_eval.py"""
import math
import os

import numpy as np

from common import CFG

MODEL = os.environ.get('TEACHER_MODEL', CFG['models']['llm'])

INSTR1 = (
    "İki Türkçe kelime verilecek. Bu iki kelime arasında anlamlı bir bağlantı veya çağrışım var mı? "
    "Bağlantı türleri: eş/yakın anlam, üst-alt kavram veya aynı kategori, parça-bütün, birlikte kullanım "
    "veya sık birlikte geçme (kelime grupları, deyimler), aynı ortam/yer/etkinlik, işlev/amaç, "
    "neden-sonuç, sahip/yapan/kullanan ilişkisi. Sadece harfleri veya yazılışı benzeyen kelimeler "
    "(çivi-ceviz, kayak-kazak) bağlantılı sayılmaz; rastgele ya da çok zorlama bağlantılar da sayılmaz. "
    "Sadece 'evet' veya 'hayır' yaz."
)
INSTR3 = (
    "İki Türkçe kelime verilecek. Aralarındaki anlamsal ilişkinin gücünü 0-9 arası tek bir rakamla puanla.\n"
    "0 = hiçbir ilişki yok; 1-2 = çok zayıf/zorlama; 3-4 = dolaylı ama makul bir bağlantı (aynı ortam, "
    "birlikte kullanım, işlev); 5-6 = belirgin ilişki; 7-9 = çok güçlü (eş anlam, parça-bütün, "
    "kelime grubu, akla ilk gelen eşleşme).\n"
    "Yazılışı veya sesi benzeyen ama anlamca ilgisiz kelimeler (çivi-ceviz, kayak-kazak) 0 alır. "
    "Sadece rakamı yaz."
)
FEW = [('balık', 'olta', 'evet'), ('kitap', 'kitaplık', 'evet'), ('masa', 'kasa', 'hayır'),
       ('okul', 'öğretmen', 'evet'), ('zeytin', 'telefon', 'hayır'), ('kamp', 'çadır', 'evet'),
       ('kaplan', 'kaptan', 'hayır'), ('sinema', 'film', 'evet'), ('sandalye', 'bulut', 'hayır'),
       ('ev', 'kira', 'evet')]

YES = ['ev', 'Ev', 'E', 'EV', 'evet', 'Evet']
NO = ['hay', 'Hay', 'H', 'HAY', 'hayır', 'Hayır']


def msgs_v1(a, b):
    return [{'role': 'system', 'content': INSTR1},
            {'role': 'user', 'content': f"Kelimeler: '{a}' ve '{b}'\nCevap (evet/hayır):"}]


def msgs_v2(a, b):  # few-shot multi-turn
    m = [{'role': 'system', 'content': INSTR1}]
    for x, y, r in FEW:
        m.append({'role': 'user', 'content': f"Kelimeler: '{x}' ve '{y}'\nCevap (evet/hayır):"})
        m.append({'role': 'assistant', 'content': r})
    m.append({'role': 'user', 'content': f"Kelimeler: '{a}' ve '{b}'\nCevap (evet/hayır):"})
    return m


def msgs_v3(a, b):  # 0-9 rating
    return [{'role': 'system', 'content': INSTR3},
            {'role': 'user', 'content': f"Kelimeler: '{a}' ve '{b}'\nPuan (0-9):"}]


def msgs_v4(a, b):  # plain question in the user's wording
    return [{'role': 'user', 'content':
             f"'{a}' ve '{b}' kelimeleri arasında anlamlı bir bağlantı/çağrışım var mı? (eş anlam, parça-bütün, "
             f"birlikte kullanım, aynı ortam, işlev, neden-sonuç...) Sadece benzer yazılış bağlantı sayılmaz. "
             f"Cevap: evet/hayır"}]


def msgs_s1(a, b):
    return [{'role': 'user', 'content': f"'{a}' ve '{b}' kelimeleri arasında anlamlı bir bağlantı/çağrışım var mı? Benzer yazılış sayılmaz. evet/hayır"}]


def msgs_s2(a, b):
    return [{'role': 'user', 'content': f"{a} — {b}\nİlişkili mi? (aynı konu/ortam, birlikte kullanım, parça-bütün, eş anlam, işlev; sadece benzer yazılış sayılmaz) evet/hayır"}]


def msgs_s3(a, b):
    return [{'role': 'user', 'content': f"{a} — {b}\nAnlamsal ilişki puanı 0-9 (benzer yazılış = 0). Sadece rakam:"}]


def msgs_s4(a, b):
    return [{'role': 'user', 'content': f"{a} — {b}\nBu iki kelime arasında çağrışım var mı? evet/hayır"}]


def _few5():
    import json
    ex = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fewshot.json'), encoding='utf-8'))
    n = int(os.environ.get('REL_NEX', '45'))
    return '\n'.join(f"{a} – {b} → {r}" for a, b, r in ex[:n])


def msgs_v5(a, b):  # long few-shot system prompt (shared prefix, designed to span >=1 cache block of 576 tokens)
    return [{'role': 'system', 'content': INSTR1 + "\n\nÖrnekler:\n" + _few5()},
            {'role': 'user', 'content': f"Kelimeler: '{a}' ve '{b}'\nCevap (evet/hayır):"}]


VARIANTS = {'v5': (msgs_v5, 'yn'), 's1': (msgs_s1, 'yn'), 's2': (msgs_s2, 'yn'), 's3': (msgs_s3, 'digit'), 's4': (msgs_s4, 'yn'), 'v1': (msgs_v1, 'yn'), 'v2': (msgs_v2, 'yn'), 'v3': (msgs_v3, 'digit'), 'v4': (msgs_v4, 'yn')}


class Teacher:
    def __init__(self, gpu=0.87, max_len=1536, seqs=64):
        from vllm import LLM
        self.llm = LLM(model=MODEL, max_model_len=max_len, gpu_memory_utilization=gpu, enforce_eager=os.environ.get('EAGER', '1') == '1', enable_prefix_caching=os.environ.get('PREFIX', '1') == '1', **({'mamba_block_size': int(os.environ['MAMBA_BLOCK'])} if os.environ.get('MAMBA_BLOCK') else {}),
                       max_num_seqs=seqs, max_num_batched_tokens=int(os.environ.get('MAX_BATCHED', '2048')), language_model_only=True, seed=0, tensor_parallel_size=int(os.environ.get('TP', '1')),
                       **({'dtype': os.environ['DTYPE']} if os.environ.get('DTYPE') else {}))
        self.tok = self.llm.get_tokenizer()
        self.yes = {self.tok.encode(s, add_special_tokens=False)[0] for s in YES}
        self.no = {self.tok.encode(s, add_special_tokens=False)[0] for s in NO}
        self.digits = {str(d): self.tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)}

    def prompt(self, fn, a, b):
        return self.tok.apply_chat_template(fn(a, b), tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)

    def score(self, pairs, variant='v1', chunk=20000):
        """-> float32 array: P(related) in [0,1] (digit variant: expected rating / 9)"""
        from vllm import SamplingParams
        fn, kind = VARIANTS[variant]
        sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
        out = np.zeros(len(pairs), np.float32)
        for s in range(0, len(pairs), chunk):
            ps = [self.prompt(fn, a, b) for a, b in pairs[s:s + chunk]]
            res = self.llm.generate(ps, sp, use_tqdm=False)
            for i, r in enumerate(res):
                lp = r.outputs[0].logprobs[0]
                if kind == 'yn':
                    y = sum(math.exp(v.logprob) for t, v in lp.items() if t in self.yes)
                    n = sum(math.exp(v.logprob) for t, v in lp.items() if t in self.no)
                    out[s + i] = y / (y + n) if y + n > 0 else 0.5
                else:
                    num = den = 0.0
                    for d, t in self.digits.items():
                        if t in lp:
                            p = math.exp(lp[t].logprob)
                            num += int(d) * p
                            den += p
                    out[s + i] = num / den / 9 if den > 0 else 0.0
        return out
