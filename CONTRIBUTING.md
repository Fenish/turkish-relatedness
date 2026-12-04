# Katkı

Issue ve pull request'ler Türkçe ya da İngilizce olabilir.

## Nereden başlamalı

- **Gold set:** yeni elle etiketlenmiş çiftler (özellikle zor look-alike çiftleri, idiom trap'leri, orta güçte
  ilişkiler) veya mevcut label'lara itiraz. `eval/gold/` formatına uyun; hangi çiftlerin neden değiştiğini PR'da
  açıklayın. Test çiftlerini değiştirmek sonuçları etkiler: değişikliği ayrı bir dosyada (`*.fixed.*` gibi) önerin.
- **Teacher prompt:** `pipeline/teacher.py` içindeki prompt varyantları; `08a_teacher_eval.py` ile yalnızca
  dev'de karşılaştırın.
- **Çekimli biçimler:** `kediler → kedi` gibi biçimleri vocabulary'ye eşleyen bir preprocessing (ör. Zemberek ile).
- **Daha büyük kelime listesi:** daha fazla kelime, multi-word expression'lar.
- **Gloss feature'ları:** bkz. docs/EVAL.md; deney yeniden yapılmalı.
- **Başka diller için okuyucular** (Go, Rust, tarayıcı).

## Kurallar

- **Veri ve ağırlık commit etmeyin.** `data/`, `*.npy`, `*.npz`, `*.f32`, model dosyaları `.gitignore`'dadır.
- **TDK verisi** (gts.json ve ondan türeyen her şey, ör. tanım metinleri) repoya girmez.
- Yeni bir kaynak eklerseniz README'deki "Veri kaynakları" tablosuna adresini ve lisansını yazın.
- Test split'i threshold, prompt veya hyperparameter seçmek için kullanmayın; yalnızca dev.
- Sonuç iddia eden PR'lar `eval/evaluate.py` (veya `pipeline/eval_sources.py`) çıktısını içersin.
- Kişisel path'ler, key'ler, token'lar commit etmeyin.

## Geliştirme

```bash
python -m venv .venv && .venv/bin/pip install -e '.[test]'
.venv/bin/pytest
```

Kod ve comment'ler İngilizce, kısa ve mevcut kodla tutarlı.
