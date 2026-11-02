# Validation pairs

`pairs.json` lists 5 flawed-paper / comparator pairs plus critique sources.
Downloads use [fulltext-article-downloader](https://github.com/computron/fulltext-article-downloader)
(publisher APIs, Unpaywall, Europe PMC, OSTI, arXiv; verifies the PDF title; fetches supplements),
with a PMC-cloud (AWS) XML/text fallback.

```bash
pip install fulltext-article-downloader requests     # optional extra: "fulltext-article-downloader[tls]"
export UNPAYWALL_EMAIL=<your email>                  # or run fulltext-config; keys optional (ELSEVIER_API_KEY, WILEY_API_KEY, SPRINGER_API_KEY)

cd OnKoLoop/validation
python fetch_papers.py --diagnose         # engine, credentials, two test downloads
python fetch_papers.py --dry-run          # directory layout only
python fetch_papers.py                    # fetch everything (reruns skip existing files)
python fetch_papers.py --only pair4       # one pair
python fetch_papers.py --status           # what each folder holds; which still need a manual PDF
python blind_papers.py                    # blinded text copies (paper_blinded/L1, L2) + blinding_report.json per paper
LEVEL=L1 bash run_pairs.sh qwen2.5-32b-ollama   # run on blinded text; LEVEL=L2 stronger, LEVEL=raw original PDF
                                          # results go in <side>/results/<level>/<model>/
```

Paywalled papers download only where your key or network is entitled (UChicago VPN or campus network);
run the fetch there, not on the cluster. Failures write `MANUAL_DOWNLOAD.txt`; drop the PDF into `paper/`
and re-run. `provenance.json` in each folder records source, SHA-256 and time. Sci-Hub is not used.

## Blinding
`blind_papers.py` never edits the originals. Level 1 removes retraction / erratum / expression-of-concern markers
(banners, watermarks, appended notice pages). Level 2 also drops running headers and footers, journal and DOI lines,
the front matter before the abstract, the reference list, and the title and any `redact_terms` you add per paper in
`pairs.json`. Apply it to both sides of every pair. Check each `paper_blinded/blinding_report.json`: removal is
regex-based. Author and affiliation names are not auto-detected when there is no Abstract/Summary/Background heading.

## Supplements
`blind_papers.py` also converts each side's `supplement/` files (PDF, xlsx/xls, csv/tsv, txt) into one text file per level:
`supplement_blinded/{raw,L1,L2}/supplement_<level>.txt`, with neutral item names, the same marker stripping as the paper,
and size caps (tables: first 40 rows x 30 columns per sheet; 120,000 characters total, change with `--max-supp-chars`).
`run_pairs.sh` passes it to the pipeline as the supplement input (`WITH_SUPP=0` to skip). Skipped or truncated items are
listed in `supplement_blinded/supplement_report.json`. Needs `openpyxl` and `xlrd` (in `environment.yml`).

## Repository corpus

The downloaded papers, supplements, provenance records, and blinded text inputs used by the
current benchmark are included under `validation/pairs/`. Generated `results/` directories,
large staged datasets, model caches, logs, and temporary files are deliberately excluded.
Running the fetch or blinding scripts again is idempotent and can refresh a local copy if a
source changes.
