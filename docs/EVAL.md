# Değerlendirme

Gold set: `eval/gold/pairs.tsv`, elle etiketlenmiş 2572 çift (1455 related, 1117 unrelated; unrelated'ların 671'i
look-alike). %30'u dev, %70'i test. Threshold, prompt ve calibration dev ile seçildi; test çiftleri eğitimde hiç
kullanılmadı.

## Tablo (test)

`eval/evaluate.py` ile, yayınlanan tablo formatında ölçüldü: bir çift iki kelimenin de ilk 300'ünde yoksa skoru 0.

| tablo | AUC | accuracy | pozitif recall | look-alike reddi |
|---|---|---|---|---|
| Student | 0.971 | 0.947 | 0.940 | 0.950 |
| + teacher doğrulaması (ilk 120) | 0.975 | 0.955 | 0.946 | 0.967 |
| **+ dereceli notlar ve final model (v2)** | **0.995** | **0.957** | **0.926** | **0.994** |

v2, recall'dan biraz verip zorlama bağları eliyor: look-alike'ların 480'de 477'si reddediliyor.

## Kaynaklar (test, tam skorlar)

| yöntem | accuracy | AUC | look-alike reddi |
|---|---|---|---|
| Teacher (Qwen3.5-9B, few-shot) | 0.976 | 0.998 | 0.979 |
| Student (tam model) | 0.946 | 0.986 | 0.940 |
| LLM association lists | 0.936 | 0.949 | 0.969 |
| Wikipedia PPMI | 0.923 | 0.942 | 0.960 |
| Qwen3-Embedding-8B cosine | 0.846 | 0.909 | 0.867 |
| Turkish BERT cosine | 0.837 | 0.906 | 0.783 |
| fastText cosine | 0.802 | 0.876 | 0.823 |
| Dictionary (KeNet + Wiktionary) | 0.769 | 0.793 | 0.971 |

Sözlük ve association list'leri isabetli ama eksik; embedding'ler geniş ama look-alike'ları karıştırıyor. Teacher
ikisini birleştiriyor, student teacher'a yaklaşıyor.

Eğitimde hiç görülmemiş kelimeleri içeren çiftlerde student AUC 0.984. Yani model ezberlemiyor, yeni kelimelere
genelleşiyor.

## Sıralama (`eval/gold/ranking.txt`)

517 hedef kelime; her biri için yakın ve uzak kelimelerin tüm vocabulary içindeki sırası.

| yöntem | yakınların medyan sırası | tüm yakınlar uzaklardan önde |
|---|---|---|
| Qwen3-Embedding-8B | 37 | 30% |
| Student tablosu | 20 | 42% |
| **v2 tablosu** | **13** | **69%** |

Tablo sadece ilk 300'ü tutar; dışında kalan kelimeler en sona sayılır. Tablonun altı embedding ve lemma fastText
benzerliğiyle sıralandığında bu oran %85'e çıkıyor.

## Örnekler

| çift | beklenen | % |
|---|---|---|
| hayvan – veteriner | ilgili | 97 |
| çay – fincan | ilgili | 96 |
| bozuk – para | kalıplaşmış ifade | 96 |
| kalem – defter | ilgili | 87 |
| hayvan – avlanmak | zayıf | 22 |
| lastik – kaleci | zorlama | 23 |
| parmak – tavla | senaryo bağı | 0 |
| kayak – kazak | look-alike | 0 |
| çivi – ceviz | look-alike | 0 |
| para – beş | sadece deyim | 0 |

Kabul eşiği %40. Yüzdeler `eval/gold/strength.tsv`'deki 0–3 dereceli çiftlerle kalibre edildi: zayıf bağ ~%50,
net bağ ~%80, çok güçlü bağ ~%95. Orta güçteki ilişkilerde sıralama, mutlak yüzdeden daha güvenilir.

## İşe yaramayanlar

- Gloss (sözlük tanımı) embedding'i eklemek
- Çok kelimeli ifadeleri (bozuk para) pozitif örnek olarak eklemek: bozuk–para yükseliyor ama look-alike'lar da
  yükseliyor
- Qwen3-Embedding-0.6B'yi doğrudan fine-tune etmek: base model Türkçede zayıf

## Prompt denemeleri

- Evet/hayır yerine 0–3 derece: güçlü (≥2) ile zayıf (≤1) bağları ayırma AUC'si 0.910 → 0.936.
- İngilizce ve Türkçe sistem prompt'u aynı AUC'yi verdi; Türkçe prompt look-alike'larda ve güçlü bağlarda daha iyi.
- Çıktıyı constrained decoding ile tek rakama zorlamak fark yaratmadı.
- Gerekçe isteyen prompt sadece aynı önekli çiftlerde işe yarıyor (göz – gözleme).
- 27–35B teacher'lar T4'te çalışmadı (bellek, süre ve kernel sınırları).

## Çalıştırma

```bash
python eval/evaluate.py TABLE_DIR            # orijinal gold set
python eval/evaluate.py TABLE_DIR --fixed    # gözden geçirilmiş gold set (eval/gold/AUDIT.md)
```
