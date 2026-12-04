# Pipeline

Scriptler `pipeline/` içinde, **o klasörden** çalıştırılır (`cd pipeline && export REL=../data/work/rel`). Yollar
`pipeline/config.toml`'dan gelir; her değer `TRREL_<SECTION>_<KEY>` environment variable ile override edilebilir
(ör. `TRREL_PATHS_DATA=/mnt/disk/data`).

```
data/raw/        indirilen kaynaklar (00)
data/work/       vocabulary, embedding'ler, ilişki tabloları (01–05)
data/work/rel/   candidate pairs, teacher labels, student, final table (06–12)
data/export/     yayınlanan tablo (12c)
eval/gold/       elle hazırlanmış gold set'ler (repoda)
```

`data/` git'e girmez. Süreler 12 GB'lık tek bir GPU içindir.

## Ortam

İki ayrı virtualenv önerilir (vLLM ile sentence-transformers sürümleri çakışabilir):

```bash
python -m venv .venv-llm   && .venv-llm/bin/pip install -r pipeline/requirements-llm.txt     # 04, 08, 11b
python -m venv .venv-train && .venv-train/bin/pip install -r pipeline/requirements-train.txt # diğerleri
```

Aynı anda yalnızca **bir** vLLM process çalıştırın (12 GB'a bir 9B model sığar).

## Adımlar

### 00 — Kaynakları indirme
```bash
./00_download_sources.sh
```
- Çıktı: `data/raw/{trwiki-latest-pages-articles.xml.bz2, trwiktionary.xml.bz2, kenet.xml, words.txt, tr_full.txt, cc.tr.300.vec.gz}`
- ~1.5 GB (Vikipedi ~1 GB, fastText ~1.2 GB sıkıştırılmış). Bağlantıya göre 10–30 dk.
- TDK (`gts.json`) indirilmez; lisans yok. Elinizde varsa `data/raw/gts.json` olarak koyun, yoksa 05'te `--no-tdk`.

### 01 — Kelime listesi
```bash
python 01_build_vocab.py [--blocklist küfür.txt] [--extra çok-kelimeli.txt]
```
- Girdi: `words.txt`, `tr_full.txt`, `cc.tr.300.vec.gz`
- Çıktı: `data/work/vocab.txt` (embedding'i olan kelimeler), `data/work/vocab-extra.txt` (sona eklenen ek satırlar)
- Yayınlanan tablonun vocabulary'si ayrıca elle temizlendi; aynı listeyle başlamak için tablonun `words.txt`
  dosyasını `data/work/vocab.txt` olarak koyun.

### 02 — Embedding
```bash
python 02_embed.py qw8      # Qwen3-Embedding-8B, 4-bit, talimat şablonlu
python 02_embed.py trbert   # emrecan/bert-base-turkish-cased-mean-nli-stsb-tr
python 02_embed.py ft       # fastText cc.tr.300
```
- Çıktı: `data/work/{qw8,trbert,ft}.f32` (birim satırlar, float32; boyut 4096 / 768 / 300)
- qw8 ~10–20 dk (GPU), trbert 1–2 dk, ft ~5 dk (CPU).

### 03 — Wikipedia co-occurrence (PPMI)
```bash
python 03_wiki_assoc.py count    # dump -> cooc_{adj,near,far}.npy + unigram.npy (çok çekirdekli)
python 03_wiki_assoc.py score    # -> wiki.npz (ids/score [N,150]) + wiki-words.txt + wiki-sample.txt
```
- Window 8, near window 4, kelime başına top 150. ~770k makale; count ~3 dk (+ bz2 açma), PPMI birkaç dk.
- RAM: üç adet N×N float32 count matrisi (~3.4 GB) + çalışma alanı.

### 04 — LLM çağrışım listeleri
```bash
python 04_llm_assoc.py probe cyankiwi/Qwen3.5-9B-AWQ-4bit   # birkaç kelimede deneme
python 04_llm_assoc.py gen   cyankiwi/Qwen3.5-9B-AWQ-4bit   # bütün kelimeler -> llm-raw.jsonl (resume destekler)
python 04_llm_assoc.py map                                  # -> llm.npz + llm-sample.txt
```
- Her kelime için 40 association üretilir ve vocabulary'ye eşlenir. 16.6k kelime ~1 saat.

### 05 — Sözlük ilişkileri
```bash
python 05_build_dict.py            # KeNet + Wiktionary (+ TDK, data/raw/gts.json varsa)
python 05_build_dict.py --no-tdk   # TDK olmadan
```
- Çıktı: `data/work/dict/{dict.npz, edges.tsv, derived.tsv, lemmas.txt, lemmas_mwe.txt, sample.txt, stats.json}`
- Synonym, hypernym/hyponym, tanımda geçme, multi-word expression (MWE) ve türetme ilişkileri. Birkaç dk, sadece numpy.
- TDK çıktıları (gts.json'dan türeyen her şey) **paylaşılmamalı**.

### 06 — Embedding komşuları
```bash
python 06_neighbors.py     # -> $REL/nbrs.npz (qw8 ilk 3000, trbert/ft ilk 300)
```
- GPU, ~1 dk.

### 07 — Aday çiftler
```bash
python 07_pairs.py round1   # -> $REL/pairs_r1.npy [n,2] + $REL/pairs_r1_src.npy (source bitmask)
```
- Kaynakların top-300 listeleri, look-alike hard negatives (Levenshtein / ortak önek), rastgele çiftler, qw8
  rank 300–3000 arası "zor" çiftler. Test gold çiftleri ve sıralama setinin yakın/uzak çiftleri havuzdan çıkarılır.
- ~240k çift (round 1). Birkaç dk.

### 08 — Teacher etiketleri
```bash
python 08a_teacher_eval.py                                   # prompt varyantlarını dev'de karşılaştır (opsiyonel)
# havuzun (~840k, karışık sırada) ilk 360k'sı = pairs_r1a; 11a bu adı bekler
python -c "import numpy as np; d='$REL/'; [np.save(d+f'pairs_r1a{s}.npy', np.load(d+f'pairs_r1{s}.npy')[:360000]) for s in ('', '_src')]"
python 08_label.py $REL/pairs_r1a.npy $REL/teacher_r1.jsonl v5 one $REL/pairs_r1a_src.npy
```
- Qwen3.5-9B AWQ, vLLM, prompt `v5` (uzun few-shot system prompt, `fewshot.json`); ilk token log-probability'lerinden
  P(yes). `one` = tek sıra, `both` = iki sıranın ortalaması. Prefix caching açık, resume destekler.

### 09 — Student
```bash
python 09_student.py train $REL/student $REL/teacher_r1.jsonl,$REL/teacher_disc1.jsonl epochs=12 holdout=0
python 09_student.py train $REL/student_heldout $REL/teacher_r1.jsonl,$REL/teacher_disc1.jsonl epochs=12 holdout=1
```
- Two-tower MLP (hidden 2048, output 512), frozen qw8+trbert+ft feature'ları üstünde; cosine → BCE (teacher soft
  label) + in-batch negatives. `holdout=1` kelimelerin %10'unu tamamen dışarıda tutar (genelleme ölçümü).
- Çıktı: `rel/student/{model.pt, emb.npy, head.json}`. Birkaç dk.

### 10 — Keşif turu
```bash
python 10_discover.py $REL/student $REL/pairs_disc1 80000 $REL/teacher_r1.jsonl
python 08_label.py $REL/pairs_disc1.npy $REL/teacher_disc1.jsonl v5 one $REL/pairs_disc1_src.npy
# sonra 09'u her iki label dosyasıyla tekrar çalıştırın
```
- Student'ın top-300'ünde olup hiçbir kaynağın önermediği çiftler. 80k çift ~15 dk.

### 11 — Teacher doğrulaması (ilk 120)
```bash
python 11a_verify_prep.py                                         # -> $REL/verify_pairs.npy, $REL/verify_known.npy
nohup setsid python 11b_verify_run.py >> ../data/work/rel/verify.log 2>&1 &   # resume destekler
python 11c_verify_merge.py                                        # -> $REL/rel-verified.npz + verified.json
python 11c_verify_merge.py --partial-test                         # kısmi sonuçla değerlendirir, dosya yazmaz
```
- Student'ın her kelime için top-120 komşusu (1.48M unique çift); bilinen çiftler tekrar sorulmaz.
- ~24 çift/sn, toplam ~17 saat. Doğrulanan çiftlerde skor `w·teacher(Platt) + (1−w)·student`; w dev'de seçilir.

### 13–17 — Dereceli notlar ve final model

Evet/hayır sorusu senaryo bağlarına da "evet" diyor (`parmak – tavla`: parmakla tavla oynanır). Bu adımlar her
çifte 0–3 arası bir derece verir ve final tabloyu bunlardan kurar. Calibration (12b) ve dışa aktarma (12c) bu
adımlardan sonra çalıştırılır.

```bash
morph/morph.sh                      # Zemberek: $WORK/morph/forms.tsv (yüzey → kök), ascii.tsv (agac → ağaç)
python 16_lemma_fasttext.py         # köklere indirilmiş Wikipedia → fastText → $WORK/ft-lemma/mat.npy
python 13p_direct_pilot.py          # strength.tsv çiftlerine iki prompt ile not → $REL/direct_en_pilot.tsv
python 13_direct_run.py 40          # her kelimenin ilk 40 komşusu, iki yönde 0–3 → $REL/direct_scores.txt
python 14_reason_run.py 1.7 3       # aynı önekli çiftler gerekçeli prompt ile yeniden → $REL/reason_scores.txt
python 15_direct_npz.py             # notlar → $REL/rel-direct.npz
python 17_final.py                  # final logistic model → $REL/rel-final.npz, final_thr.txt, final.md
```

- **Zemberek** (`morph/`): JDK 17+ ve Zemberek 0.20 jar'ları gerekir (`ZEMBEREK=/path/to/zemberek`). CPU, ~1 dk.
  `forms.tsv` hem lemma fastText'in korpusunu hem de kullanıcı girdisini (`dişleri → diş`) köke çevirir.
- **Lemma fastText:** skipgram, 300 boyut, subword yok (`-minn 0 -maxn 0`). CPU, 8 çekirdekte birkaç saat.
- **Prompt:** "B, A'nın kendi dünyasına doğrudan ait mi?" Türkçe sistem prompt'u, few-shot örnekler
  (`parmak – tırnak` 3, `parmak – yüzük` 2, `parmak – tavla` 1, `parmak – zar` 0). Skor = rakam token'larının
  beklenen değeri.
- **Hız:** RTX 4070S ~35 çift/sn, T4 ~8 çift/sn kart başına. 850k çift iki yönde ~7 saat (4070S) veya iki T4'e
  bölünmüş halde ~15 saat. Resume desteklenir (`PAIRS=`, `OUT=` ile parçalara bölünebilir).
- **T4 / Kaggle:** `DTYPE=float16 EAGER=1 MAX_BATCHED=2048 VLLM_USE_FLASHINFER_SAMPLER=0`. Daha büyük teacher'lar
  (27–35B) T4'e sığmadı.
- **Final model:** iki logistic regresyon. A, teacher'ın notladığı çiftler (her iki yön notu + kaynaklar); B, hiç
  notlanmamış adaylar (sözlük, Wikipedia, LLM listesi, lemma fastText cosine). Eşik, grade-0 çiftlerin en fazla
  %1.5'ini geçirecek şekilde seçilir. Cross-validation (strength.tsv, 5 fold) geçme oranları: grade 3 %95,
  grade 2 %90, grade 1 %30, grade 0 %1.

### 12 — Calibration ve dışa aktarma
```bash
python 12a_platt.py $REL/student          # Platt (dev) -> $REL/rel.npz + $REL/rel-words.txt (top 300)
python 12b_calibrate.py $REL/rel-final.npz $(cat $REL/final_thr.txt)   # -> calib.json + calib.md
python 12c_export_table.py               # -> data/export/turkish-relatedness-v2/
python eval_sources.py $REL/student $REL/student_heldout   # tüm kaynaklar + teacher + student -> $REL/eval.md
```
- Calibration: score → percent, logit uzayında piecewise linear. Knots: en düşük skor → %1, dev threshold → %40,
  strength grade 1/2/3 çiftlerinin medyanı → %52 / %78 / %95, 0.9999 → %99 (`eval/gold/strength.tsv`).

Son kontrol:
```bash
python ../eval/evaluate.py ../data/export/turkish-relatedness-v2
```

## Notlar

- Vocabulary boyutu (`N`) `vocab.txt` + `vocab-extra.txt`'ten okunur; sabit değildir.
- Denenip bırakılanlar (bkz. docs/EVAL.md): gloss embedding'leri feature olarak, multi-word expression'ları pozitif
  eklemek, Qwen3-Embedding-0.6B fine-tune.
