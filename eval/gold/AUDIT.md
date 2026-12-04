# Gold audit (teacher + student vs hand labels)

Files (originals untouched): `pairs.tsv`, `ranking.txt` -> fixed copies `pairs.fixed.tsv`, `ranking.fixed.txt`. Full candidate list with
verdicts and reasons: `../rel/gold-audit.tsv` (script `../rel/rel_audit.py`; metrics `../rel/rel_audit_eval.py`).

## Method
Teacher = Qwen3.5-9B v5 (both orders), student = rel student (Platt). A pair is a candidate if
- **both**: label 1 and teacher<0.3 and student<0.3, or label 0 and teacher>0.7 and student>0.7;
- **teacher-only**: teacher alone strongly disagrees (label 1 and P<0.2, or label 0 and P>0.8).
Verdicts were made by hand from Turkish meaning, conservatively: `flip` only for an obvious label error, `drop` for a plausible/ambiguous link
(a negative that has a natural link, or a ranking word whose side is debatable), `keep` when the label is right and the models miss
(rare word such as yele, verb/attribute such as sokmak/leke, pure model error).
Ranking has no `flip`: a far word with a real link is `drop`ped from that target's list (not moved into the ranked close list).
The 70/30 DEV/TEST pair split is the md5 hash of the pair, so every remaining pair keeps its split.

## Counts
Candidates: pairs 14, ranking 119.

| set | disagreement | keep | flip | drop |
|---|---|---|---|---|
| pairs | both | 2 | 1 | 6 |
| pairs | teacher-only | 2 | 0 | 3 |
| ranking | both | 52 | 0 | 29 |
| ranking | teacher-only | 23 | 0 | 15 |

Applied: pairs.fixed.tsv = 2572 - 9 dropped = 2563 pairs, 1 label flipped
(mont–ayakkabı 0 -> 1, type field); ranking.fixed.txt: 44 (target, word) entries removed
(close 4, far 40).

## TEST metrics, original vs fixed gold (same split; threshold chosen on DEV)
Note: the fixed gold was audited with the same teacher/student, so the gain is partly circular; only unambiguous errors were flipped, the rest
dropped. Use the original numbers as the headline and the fixed ones as a sanity check.

**original gold**: 2572 pairs (dev 757, test 1815), ranking pairs 7810

| scorer | TEST acc @DEV-thr | TEST AUC | look-alike reject | pos recall | thr |
|---|---|---|---|---|---|
| teacher | 0.9763 | 0.9978 | 0.979 | 0.984 | 0.532 |
| student | 0.9455 | 0.9857 | 0.940 | 0.947 | 0.588 |

ranking: student close mean rank 172 / far 5657 (close>far pair acc 0.982, all-close-before-far 0.65); teacher close>far pair acc 0.993

**fixed gold**: 2563 pairs (dev 753, test 1810), ranking pairs 7766

| scorer | TEST acc @DEV-thr | TEST AUC | look-alike reject | pos recall | thr |
|---|---|---|---|---|---|
| teacher | 0.9796 | 0.9985 | 0.985 | 0.984 | 0.532 |
| student | 0.9475 | 0.9867 | 0.943 | 0.947 | 0.588 |

ranking: student close mean rank 169 / far 5707 (close>far pair acc 0.983, all-close-before-far 0.68); teacher close>far pair acc 0.994


## Strength note (teacher vs student on requested pairs)
Teacher P is v5, both orders (ab, ba, mean). `n/a` entries are filled when the verification run reaches the pair (rerun `rel_audit_md.py`).

| pair | teacher P (ab, ba, mean) | student P |
|---|---|---|
| hayvan–avlanmak | 0.817, 0.834, **0.826** | 0.957 |
| hayvan–veteriner | 0.932, 0.987, **0.960** | 0.996 |
| hayvan–et | n/a (verify not reached yet) | 0.978 |
| belgesel–hayvan | 0.622, 0.851, **0.736** | 0.235 |
| çivi–ceviz | 0.148, 0.000, **0.074** | 0.433 |
| bozuk–para | 0.851, 0.932, **0.892** | 0.739 |
| kayak–kazak | 0.000, 0.000, **0.000** | 0.181 |
| kedi–yayınevi | 0.003, 0.007, **0.005** | 0.261 |
| su–yağmur | 0.962, 0.958, **0.960** | 0.997 |
| çay–fincan | 0.989, 0.992, **0.991** | 0.999 |

