<div align="center">

# turkish-relatedness

**Türkçe kelimeler arasındaki bağın gücünü yüzde olarak veren hazır tablo**

![license](https://img.shields.io/badge/kod-Apache--2.0-blue)
![python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![node](https://img.shields.io/badge/node-18%2B-339933)
![words](https://img.shields.io/badge/kelime-16.7k-orange)
![accuracy](https://img.shields.io/badge/test%20accuracy-95.7%25-brightgreen)

</div>

İki kelime ne kadar bağlantılı? `çay – fincan` %96, `kalem – defter` %87. `kayak – kazak` ise yazımı benzediği
için yakın görünse de anlamca ilgisiz olduğundan %0.

Tablo bir LLM teacher'ın 850 bin kelime çiftine verdiği 0–3 arası notlardan, Wikipedia, sözlük ve embedding
sinyalleriyle birleştirilerek üretildi. Çalışma anında model yok, GPU yok: her kelime için en güçlü 300 bağ önceden
hesaplanmış, bir sorgu mikrosaniyeler sürer.

<table>
<tr><th>çift</th><th>%</th><th></th></tr>
<tr><td>hayvan – veteriner</td><td><b>97</b></td><td>🟢 güçlü bağ</td></tr>
<tr><td>çay – fincan</td><td><b>96</b></td><td>🟢 güçlü bağ</td></tr>
<tr><td>bozuk – para</td><td><b>96</b></td><td>🟢 kalıplaşmış ifade</td></tr>
<tr><td>kalem – defter</td><td><b>87</b></td><td>🟢 aynı alan</td></tr>
<tr><td>lastik – kaleci</td><td><b>23</b></td><td>🟡 zorlama, reddedildi</td></tr>
<tr><td>parmak – tavla</td><td><b>0</b></td><td>🔴 senaryo bağı, reddedildi</td></tr>
<tr><td>çivi – ceviz</td><td><b>0</b></td><td>🔴 look-alike, reddedildi</td></tr>
<tr><td>para – beş</td><td><b>0</b></td><td>🔴 sadece deyimde yan yana</td></tr>
</table>

Kabul eşiği **%40**.

---

## İçindekiler

- [Hızlı başlangıç](#hızlı-başlangıç)
- [Nasıl çalışıyor](#nasıl-çalışıyor)
- [Sonuçlar](#sonuçlar)
- [Sıfırdan eğitim](#sıfırdan-eğitim)
- [Veri kaynakları](#veri-kaynakları)
- [Sınırlar](#sınırlar)
- [Lisans](#lisans)

## Hızlı başlangıç

Tablo repoda değil, [Releases](../../releases) altında: `turkish-relatedness-v2.tar.gz` (~30 MB).

```bash
pip install git+https://github.com/Fenish/turkish-relatedness   # sadece numpy gerekir
tar xzf turkish-relatedness-v2.tar.gz
```

### Python

```python
from turkish_relatedness import load

t = load("turkish-relatedness-v2")

t.relatedness("çay", "fincan")    # 96
t.relatedness("kayak", "kazak")   # 0
t.neighbors("parmak", 5)          # [('el', 99), ('başparmak', 97), ('tırnak', 97), ...]
t.relatedness("çay", "xyz")       # None, kelime listede yok
```

| metot | döner |
|---|---|
| `relatedness(a, b)` | 0–99 arası yüzde. Çift birbirinin ilk 300'ünde yoksa 0, kelime bilinmiyorsa `None` |
| `neighbors(word, k=10)` | `[(kelime, yüzde), ...]`, güçlüden zayıfa |
| `score(a, b)` | ham model skoru |
| `threshold` | kabul eşiği, yüzde (40) |

Büyük/küçük harf Türkçe kurallarıyla normalize edilir (`İ → i`, `I → ı`).

### CLI

```bash
python -m turkish_relatedness turkish-relatedness-v2 çay fincan    # 96  related
python -m turkish_relatedness turkish-relatedness-v2 deniz -k 20   # en yakın 20 kelime
```

### Node

Bağımlılık yok, Node 18+.

```js
import { loadTable } from "./examples/node/relatedness.mjs";

const t = loadTable("turkish-relatedness-v2");
t.relatedness("çay", "fincan");   // 96
t.neighbors("deniz", 5);
```

<details>
<summary><b>Tablo formatı</b></summary>

Little-endian, satır `i` = `words.txt` içindeki `i`. kelime, sütunlar güçlüden zayıfa.

| dosya | içerik |
|---|---|
| `words.txt` | satır başına bir kelime |
| `ids.i32` | int32 `[n, 300]`, komşu kelime id'leri (`-1` = boş) |
| `score.f32` | float32 `[n, 300]`, ham skor |
| `meta.json` | threshold ve calibration knot'ları (skor → yüzde) |

</details>

## Nasıl çalışıyor

```mermaid
flowchart LR
  subgraph Kaynaklar
    W[Wikipedia<br/>PPMI]
    D[KeNet · Vikisözlük<br/>sözlük ilişkileri]
    E[Qwen3-Embedding-8B<br/>fastText]
    L[LLM çağrışım<br/>listeleri]
  end
  Kaynaklar --> C[Aday çiftler]
  C --> S[Student<br/>distillation]
  S --> V[Teacher doğrulaması<br/>1.5M çift]
  V --> G[Teacher notları<br/>0–3, iki yönlü<br/>850k çift]
  Z[Zemberek kökleri<br/>+ lemma fastText] --> F
  G --> F[Final model<br/>logistic]
  F --> CAL[Calibration<br/>skor → %]
  CAL --> T[(Tablo<br/>ilk 300 bağ)]
```

1. **Kelime listesi.** ~16.7k yaygın kelime: kelime listesi ile fastText'in kesişimi, altyazı frekansıyla
   filtrelenmiş.
2. **Aday çiftler.** Wikipedia co-occurrence (PPMI), LLM çağrışım listeleri, sözlük ilişkileri ve embedding
   komşuları. Hard negative olarak look-alike çiftler (kayak/kazak) ve rastgele çiftler eklenir.
3. **Student.** [Qwen3.5-9B](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit) teacher'ın "ilişkili mi?" etiketlerinden distillation ile eğitilen küçük bir two-tower
   model. Tüm kelime çiftlerini skorlayıp her kelime için aday komşuları çıkarır.
4. **Teacher doğrulaması.** Student'ın her kelime için ilk 120 komşusu (1.5M çift) teacher'a tekrar sorulur.
5. **Dereceli notlar.** Teacher her çifti iki yönde 0–3 arası notlar: "B, A'nın kendi dünyasına doğrudan ait mi?"
   Böylece `parmak – tırnak` (3) ile `parmak – tavla` (0) ayrılır; evet/hayır sorusunda ikisi de "evet" alıyordu.
   Yazımı benzeyen çiftler ayrıca gerekçe isteyen bir prompt ile yeniden notlanır.
6. **Final model.** Teacher notları, sözlük, Wikipedia, LLM listesi ve lemma fastText sinyallerini birleştiren bir
   logistic model. Teacher'ın hiç notlamadığı çiftler de bu modelle skorlanır.
7. **Calibration.** Skor, elle 0–3 notlanmış 1.3k çiftle yüzdeye çevrilir: güçlü bağ ~%95, net bağ ~%80, zayıf bağ
   eşiğin altında.

**Zemberek ve lemma fastText.** Wikipedia metni [Zemberek](https://github.com/ahmetaa/zemberek-nlp) ile köklerine indirilir (`gecesi → gece`,
`ağaçların → ağaç`), ardından subword'süz bir [fastText](https://github.com/facebookresearch/fastText) eğitilir. Bu sayede çekimler aynı kelime sayılır ve yazımı
benzeyen kelimeler (`kayak / kazak`) birbirine yaklaşmaz. Aynı Zemberek tablosu kullanıcı girdisini de çözer:
`dişleri → diş`, `agac → ağaç`.

Ayrıntılar: [docs/PIPELINE.md](docs/PIPELINE.md) · [docs/MODEL.md](docs/MODEL.md)

## Sonuçlar

Test set: elle etiketlenmiş gold set'in %70'i (1815 çift; 480'i look-alike). Bu çiftler eğitimde de ayarlamada da
kullanılmadı.

| tablo | AUC | accuracy | look-alike reddi |
|---|---|---|---|
| Student | 0.971 | 0.947 | 0.950 |
| + teacher doğrulaması | 0.975 | 0.955 | 0.967 |
| **+ dereceli notlar ve final model (v2)** | **0.995** | **0.957** | **0.994** |

Tek tek kaynaklar (aynı test set, tam skorlarla):

| kaynak | AUC | look-alike reddi |
|---|---|---|
| Teacher (Qwen3.5-9B) | 0.998 | 0.979 |
| LLM çağrışım listeleri | 0.949 | 0.969 |
| Wikipedia PPMI | 0.942 | 0.960 |
| Qwen3-Embedding-8B cosine | 0.909 | 0.867 |
| Sözlük (KeNet + Vikisözlük) | 0.793 | 0.971 |

Tüm ölçümler ve örnekler: [docs/EVAL.md](docs/EVAL.md).

## Sıfırdan eğitim

Teacher adımları için CUDA GPU gerekir (12 GB yeter; 2×T4 ile de çalışır, bkz. `DTYPE`/`TP` ayarları).
Diğer adımlar CPU'da çalışır.

```bash
cd pipeline
pip install -r requirements-train.txt -r requirements-llm.txt

./00_download_sources.sh                          # Wikipedia, Vikisözlük, KeNet, fastText, kelime listeleri
python 01_build_vocab.py && python 02_embed.py qw8
python 03_wiki_assoc.py count && python 03_wiki_assoc.py score
python 04_llm_assoc.py gen cyankiwi/Qwen3.5-9B-AWQ-4bit && python 04_llm_assoc.py map
python 05_build_dict.py --no-tdk
python 06_neighbors.py && python 07_pairs.py round1
python 08_label.py ...                            # teacher etiketleri
python 09_student.py train ... && python 12a_platt.py ...   # student
python 11a_verify_prep.py && python 11b_verify_run.py && python 11c_verify_merge.py
morph/morph.sh && python 16_lemma_fasttext.py     # Zemberek kökleri, lemma fastText
python 13p_direct_pilot.py && python 13_direct_run.py && python 14_reason_run.py
python 15_direct_npz.py && python 17_final.py     # final model -> rel-final.npz
python 12b_calibrate.py data/work/rel/rel-final.npz $(cat data/work/rel/final_thr.txt)
python 12c_export_table.py                        # -> data/export/turkish-relatedness-v2
```

Değerlendirme CPU'da saniyeler sürer:

```bash
python eval/evaluate.py turkish-relatedness-v2
```

Her adımın girdisi, çıktısı ve süresi: [docs/PIPELINE.md](docs/PIPELINE.md).

## Veri kaynakları

Pipeline kaynakları kendisi indirir, hiçbiri bu repoda dağıtılmaz. Sadece `eval/gold/` altındaki setler bu
projeye aittir.

| kaynak | kullanım | lisans |
|---|---|---|
| [Türkçe Wikipedia](https://dumps.wikimedia.org/trwiki/) | co-occurrence, frekans, lemma fastText | CC BY-SA 4.0 |
| [Türkçe Vikisözlük](https://tr.wiktionary.org) | anlamlar, eş anlamlılar, collocation | CC BY-SA 4.0 |
| [KeNet](https://github.com/StarlangSoftware/TurkishWordNet) | synonym ve hypernym ilişkileri | belirsiz: README CC BY-SA 4.0, `LICENSE` GPL-3.0 |
| [Zemberek NLP](https://github.com/ahmetaa/zemberek-nlp) | kök bulma, ASCII yazım çözümü | Apache-2.0 |
| [fastText `cc.tr.300`](https://fasttext.cc/docs/en/crawl-vectors.html) | kelime listesi, feature'lar | CC BY-SA 3.0 |
| [OpenSubtitles frekans listesi](https://github.com/hermitdave/FrequencyWords) | frekans filtresi | CC BY-SA 4.0 |
| [mertemin/turkish-word-list](https://github.com/mertemin/turkish-word-list) | kelime listesi tabanı | belirtilmemiş, sadece indirilir |
| [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B), [Qwen3.5-9B](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit) | embedding, teacher | Apache-2.0 |
| [emrecan/bert-base-turkish-cased-mean-nli-stsb-tr](https://huggingface.co/emrecan/bert-base-turkish-cased-mean-nli-stsb-tr) | student feature'ları | model kartına bakın |

TDK Güncel Türkçe Sözlük açık lisanslı değil: bu repo onu indirmez ve dağıtmaz. `data/raw/gts.json` dosyasını
kendiniz edinirseniz kullanılır, yoksa `05_build_dict.py --no-tdk` ile atlanır. Yayınlanan tabloda TDK metni
yoktur.

## Sınırlar

- **Kapalı kelime listesi.** ~16.7k kelime. Listede olmayan kelimeler `None` döner. Çekimli biçimleri
  (`kediler`, `çayı`) önce Zemberek tablosuyla köke çevirin.
- **İlk 300 sınırı.** İki kelime birbirinin ilk 300'ünde yoksa yüzde 0'dır; çok zayıf ilişkiler kaybolur.
- **Teacher bias.** Notlar bir LLM'den gelir; nadir kelimelerde ve senaryo bağlarında teacher yanılabilir.
- **Kelime başına tek anlam.** Çok anlamlı kelimelerde (`yüz`, `ocak`) anlamlar karışır.
- **Yüzde bir ölçektir, olasılık değil.** Orta güçteki bağlarda sıralama, mutlak yüzdeden daha güvenilirdir.

## Lisans

Kod [Apache-2.0](LICENSE). Tablo ve ağırlıklar CC BY-SA kaynaklardan türetildiği için CC BY-SA 4.0 ile
paylaşılmalıdır. Katkı için [CONTRIBUTING.md](CONTRIBUTING.md).
