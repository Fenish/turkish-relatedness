# Model kartı: turkish-relatedness v2

## Özet

| | |
|---|---|
| Task | Türkçe kelime çiftleri için relatedness (binary + calibrated strength percent) |
| Vocabulary | ~16.7k yaygın kelime |
| Output | Her kelime için en güçlü 300 bağ + skor; calibration ile 0–99 yüzde |
| Architecture | Aday üretimi: two-tower student (distillation). Skor: teacher derecelerini ve kaynakları birleştiren logistic model |
| Teacher | Qwen3.5-9B (4-bit AWQ): student etiketleri için P(evet), final için iki yönlü 0–3 derece |
| Training data | ~320k etiketli çift (student), 1.5M doğrulanmış çift, 850k dereceli çift |
| Hardware | 1× 12 GB GPU veya 2× T4 |
| Code license | Apache-2.0 |
| Weights/table license | CC BY-SA 4.0 |

## Kullanım amacı

"Bu iki Türkçe kelime arasında bağ var mı, ne kadar güçlü?" ve "bu kelimeye en yakın kelimeler hangileri?"
sorularına GPU olmadan, tutarlı ve hızlı cevap vermek. Çağrışım, semantic search, kelime önerisi ve dil
modellerini değerlendirme gibi işler için.

"Related" geniş tanımlıdır: synonym, aynı kategori, part-whole, birlikte kullanım (bozuk–para), güçlü association
(çay–fincan). Yazımı/sesi benzeyen ama anlamca ilgisiz çiftler (kayak–kazak) ve yalnızca bir deyimde yan yana geçen
çiftler (para–beş) **unrelated** sayılır.

Uygun olmayan kullanımlar: cümle/metin similarity, çekimli biçimler, uzman terimleri, gerçek olasılık gerektiren
kararlar. Yüzdeler bir güç ölçeğidir, istatistiksel olasılık değildir.

## Mimari

```
word ─► [qw8 (4096) ‖ trbert (768) ‖ fastText (300) ‖ has-embedding flag]   (frozen)
     ─► Dropout 0.1 → Linear 2048 → GELU → Linear 512   (+ linear skip connection)
     ─► L2 normalize ─► e(w)
P(related | a, b) = σ(A · cos(e(a), e(b)) + B)      (A, B: Platt scaling on dev)
```

- Loss: BCE(σ(s·cos + b), teacher soft label) + 0.3 · BCE(in-batch shifted negative, 0)
- AdamW, lr 1e-3, batch 2048, 12 epochs, cosine schedule
- Test gold çiftleri ve sıralama setinin yakın/uzak çiftleri eğitimden çıkarıldı.

Student'ın tablosu (cosine'e göre top-300, Platt ile P(related)) final tablonun aday kümesidir. Final skor:

- **Teacher doğrulaması:** student'ın ilk 120 komşusu (1.5M çift) teacher'a tekrar sorulur.
- **Dereceli notlar:** 850k çift iki yönde 0–3 notlanır; aynı önekli çiftler gerekçeli prompt ile yeniden notlanır.
- **Final model:** notlar, sözlük, Wikipedia PPMI, LLM listesi ve lemma fastText (Zemberek kökleriyle eğitilmiş)
  sinyallerinden logistic regresyon. Notlanmamış adaylar ikinci bir modelle skorlanır.

## Calibration (skor → yüzde)

Olasılık, elle derecelendirilmiş çiftlerle (`eval/gold/strength.tsv`) monotonic bir eşlemeyle yüzdeye çevrilir:
dev threshold %40, zayıf bağ ~%50, net bağ ~%80, çok güçlü bağ ~%95. Çift ikisinin de top-300'ünde yoksa %0.

## Sonuçlar

Tablo, test set: AUC 0.995, accuracy 0.957, look-alike reddi 0.994. Student tek başına: AUC 0.971, accuracy 0.947. Ayrıntı: [EVAL.md](EVAL.md).

## Bilinen sınırlar ve bias

- Teacher bir LLM'dir; kültürel/dilsel bias'ları ve hataları label'lara geçer. Nadir kelimelerde cömerttir.
- Gold set tek bir kişinin yargısıdır; "related" sınırı (özellikle zayıf association'lar) tartışmalıdır.
- Kelime başına tek vektör: çok anlamlı kelimelerde baskın anlam öne çıkar.
- Orta güçteki ilişkilerde (grade 1–2) yüzdeler gürültülüdür; sıralama mutlak yüzdeden daha güvenilirdir.
- Vocabulary Wikipedia ve subtitle frekansından gelir; argo, yeni kelimeler ve bölgesel kullanımlar az temsil edilir.

## Veri ve lisans notları

- Candidate pair'ler Wikipedia, Wiktionary, KeNet, (lokalde) TDK ve embedding komşularından önerildi; **notlar
  teacher'dan gelir**, sözlük ilişkileri final modelde feature olarak kullanılır. Yayınlanan tabloda bu kaynakların metni yoktur, yalnızca kelime id'leri ve skorlar vardır.
- TDK verisi lisanssızdır; yalnızca lokalde candidate önermek için kullanıldı ve dağıtılmaz.
- Student feature'ları fastText (CC BY-SA 3.0), Qwen3-Embedding-8B (Apache-2.0) ve Turkish BERT'ten gelir.
- Bu yüzden tablo ve ağırlıklar **CC BY-SA 4.0** ile paylaşılır.

## Yeniden üretim

[PIPELINE.md](PIPELINE.md).
