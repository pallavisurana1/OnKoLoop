# Validation pairs (step 2)

Five pairs, each a **flawed** paper (retracted or later critiqued) and a **comparator**. Main text only; supplements are not used.

```
source/<pair>/flawed.pdf, comparator.pdf   renamed originals (never edited)
source/SOURCES.tsv                         original filename, pages, sha256, "retract" mentions per PDF
P01A.pdf ... P05B.pdf                      the copies OnKoLoop reads (neutral names; A/B order is a fixed coin flip per pair)
pairs.tsv                                  code, pair_id, pdf          (no label; what the cluster jobs read)
pairs_key.tsv                              code, pair_id, arm, source_pdf, sha256   (the label; collectors only)
```
Rebuild the staged copies: `python3 steps/step0_setup/stage_pairs.py --src manuscript/validation_pairs/source --out-dir manuscript/validation_pairs`

Known label leaks: the flawed PDFs of pair1 (8 mentions), pair3 (4) and pair4 (2) contain the word "retract"
(pair4 starts with a "This article has been retracted" banner). See `source/SOURCES.tsv`.
