# Gold sets (elle hazırlanmış)

Bu klasördeki dosyalar projenin kendi el emeğidir; bir dış kaynaktan kopyalanmamıştır. Hepsi UTF-8, TAB ayraçlı.

| Dosya | Biçim | İçerik |
|---|---|---|
| `pairs.tsv` | `prev  next  label  type` (başlık satırlı) | 2572 çift: 1455 related, 1117 unrelated |
| `ranking.txt` | `hedef: yakın... \| uzak...` | 518 hedef kelime; her biri için elle seçilmiş yakın (4–12) ve uzak (8) kelimeler |
| `strength.tsv` | `a  b  grade  gold  type` | ~1300 çift, 0–3 arası güç notu; kalibrasyonda (%'ye çevirme) kullanılır |
| `pairs.fixed.tsv`, `ranking.fixed.txt` | aynı | Denetimden sonra düzeltilmiş sürümler (bkz. `AUDIT.md`) |
| `AUDIT.md` | — | Teacher model ile anlaşmazlıkların elle denetimi |

## pairs.tsv

| label | type | sayı | açıklama |
|---|---|---|---|
| 1 | colloc | 908 | sık birlikte geçen / güçlü çağrışım (bozuk–para, çay–bardak) |
| 1 | field | 343 | aynı alan / kategori |
| 1 | part | 116 | parça–bütün |
| 1 | assoc | 70 | diğer çağrışımlar |
| 1 | syn | 18 | eş / yakın anlam |
| 0 | lookalike | 671 | yazımı/sesi benzer ama ilgisiz (kayak–kazak, çivi–ceviz, masa–kasa) |
| 0 | unrelated | 260 | rastgele, bağlantısız çiftler |
| 0 | loose | 186 | elle yazılmış, "zorlanırsa bağ kurulabilir" türü ilgisiz çiftler (kedi–yayınevi) |

- İlgili çiftler elle yazıldı. Look-alike negatifler Levenshtein ≤ 2 / uzun ortak önek ile aday olarak çıkarıldı,
  her aday elle kontrol edildi; gerçek aile/ilişkili olanlar (göz–gözlük, su–sulamak, otel–motel) çıkarıldı.
- Kararsız kalınan çiftler hiç alınmadı (ör. doğum–pasta, tuvalet–kağıt, şans–kumar).
- `colloc` geniş kullanıldı; gerekirse `colloc` + `assoc` tek "çağrışım" sınıfı sayılabilir.

## dev / test split

Çiftlerin %30'u dev, %70'i test; ayrım sabittir, her çalıştırmada aynı çıkar. Test çiftleri ve `ranking.txt`'teki
yakın/uzak çiftlerle hiçbir model eğitilmedi ya da ayarlanmadı.

## strength.tsv notları

- **3** çok güçlü / ilk akla gelen (çay–bardak, kedi–miyav, doktor–hastane)
- **2** açıkça ilişkili (hayvan–veteriner, kahve–fincan, bozuk–para)
- **1** zayıf ama gerçek (hayvan–avlanmak, belgesel–hayvan)
- **0** unrelated. `type = look-alike`: yazım/ses benzer; `type = idiom-trap`: yalnızca bir deyimde yan yana geçen
  (para–beş "beş para etmez", göz–kara)

`gold` sütunu: çift `pairs.tsv` içindeyse `gold:<label>`.
