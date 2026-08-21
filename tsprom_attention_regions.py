#!/usr/bin/env python3
"""
High-attention regions from a fine-tuned TSProm (DNABERT2-AttentionExtracted) model
for a set of transcripts, using a -2000/+1000 window around the TSS (3 kb total).

For each transcript:
  1. Look up TSS (strand-aware) via Ensembl REST (GRCm39 for mouse IDs).
  2. Fetch the 3 kb promoter window (2000 bp upstream + TSS + 999 bp downstream),
     reverse-complemented for minus-strand transcripts (Ensembl does this).
  3. Run the fine-tuned model with output_attentions=True.
  4. Score each BPE token: per layer, mean over heads, column-sum (how much the
     token is attended to), max-normalize per sequence, then mean across layers.
  5. Mask high-attention tokens (score > mean AND score > 2*min AND token >= 4 bp
     -- same criteria as src/3_attention/1_raw_attention_extract-gpu.py) and merge
     adjacent masked tokens into regions.

Outputs (in --outdir):
  token_attention.csv   per-token scores + mask, positions relative to TSS and genomic
  attention_regions.csv merged high-attention regions per transcript
  windows.fa            the fetched 3 kb sequences (cached; delete to re-fetch)

Usage (on the GPU box, inside your dnabert conda env):
  python tsprom_attention_regions.py \
      --model /path/to/TSProm_Models/ModelA/GlobalTSp/checkpoint-6400 \
      --outdir tsprom_attention_out

Notes vs. the repo script:
  - max_length raised from 256 to 1024 so the WHOLE 3 kb window gets attention
    (256 tokens only covered ~the first 1.1 kb).
  - token->bp mapping uses tokenizer offsets, not sequence.find() (which grabs
    the first occurrence of a repeated token).
Requires: torch, transformers, requests, pandas, einops (for DNABERT2 remote code).
"""

import argparse, os, time
import requests
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

TRANSCRIPTS = [
    "ENSMUST00000163783",
    "ENSMUST00000211889",
    "ENSMUST00000212045",
    "ENSMUST00000212748",
    "ENSMUST00000212882",
    "ENSMUST00000213033",
]
UP, DOWN = 2000, 1000          # window: TSS-2000 .. TSS+999  (3000 bp, TSS at rel pos 0)
ENSEMBL = "https://rest.ensembl.org"


def ens_get(path, params=None):
    for attempt in range(4):
        r = requests.get(ENSEMBL + path, params=params,
                         headers={"Content-Type": "application/json"}, timeout=30)
        if r.ok:
            return r.json()
        time.sleep(2 * (attempt + 1))  # ponytail: dumb retry, Ensembl rate-limits
    r.raise_for_status()


def fetch_windows(transcripts, fasta_path):
    """Return {tx: (meta, seq)} of 3 kb TSS windows; cache to fasta_path."""
    meta = {}
    for tx in transcripts:
        j = ens_get(f"/lookup/id/{tx}")
        chrom, strand = j["seq_region_name"], j["strand"]
        tss = j["start"] if strand == 1 else j["end"]
        if strand == 1:
            gstart, gend = tss - UP, tss + DOWN - 1
        else:
            gstart, gend = tss - DOWN + 1, tss + UP
        meta[tx] = dict(gene=j.get("display_name", ""), chrom=chrom, strand=strand,
                        tss=tss, gstart=gstart, gend=gend,
                        assembly=j.get("assembly_name", ""))

    seqs = {}
    if os.path.exists(fasta_path):
        with open(fasta_path) as f:
            name = None
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    name = line[1:].split()[0]
                    seqs[name] = ""
                elif name:
                    seqs[name] += line

    with open(fasta_path, "a") as f:
        for tx, m in meta.items():
            if tx in seqs:
                continue
            j = ens_get(f"/sequence/region/mouse/{m['chrom']}:{m['gstart']}..{m['gend']}:{m['strand']}")
            seq = j["seq"].upper()
            assert len(seq) == UP + DOWN, f"{tx}: got {len(seq)} bp, expected {UP + DOWN}"
            seqs[tx] = seq
            f.write(f">{tx} {m['gene']} {m['chrom']}:{m['gstart']}-{m['gend']}({m['strand']}) TSS={m['tss']}\n{seq}\n")
            print(f"[seq] {tx} {m['gene']} {m['chrom']}:{m['gstart']}-{m['gend']} strand={m['strand']} TSS={m['tss']}")
    return meta, seqs


def token_scores(model, tokenizer, seq, device, max_length):
    """Per-token attention score (mean over heads+layers of column-summed,
    max-normalized attention) with bp offsets. Special tokens dropped."""
    enc = tokenizer(seq, return_tensors="pt", truncation=True,
                    max_length=max_length, return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc, output_attentions=True)
    # (layers, heads, seq, seq) -> per layer: mean heads, column-sum, /max -> mean layers
    attn = torch.stack(out.attentions, dim=0)[:, 0].float().cpu()
    per_layer = attn.mean(dim=1).sum(dim=1)              # (layers, seq) attention received
    per_layer = per_layer / per_layer.max(dim=1, keepdim=True).values.clamp(min=1e-9)
    score = per_layer.mean(dim=0)                        # (seq,)

    toks = tokenizer.convert_ids_to_tokens(enc["input_ids"][0].cpu())
    rows = []
    for tok, (s, e), sc in zip(toks, offsets, score.tolist()):
        if e - s <= 0 or tok.startswith("["):            # [CLS]/[SEP]/pad
            continue
        rows.append(dict(token=tok, start=s, end=e, score=sc))  # 0-based bp in window
    return rows


def mask_and_merge(rows):
    """Repo cutoff: score > mean AND > 2*min AND token >= 4 bp; merge adjacent."""
    sc = [r["score"] for r in rows]
    mean_s, min_s = sum(sc) / len(sc), min(sc)
    for r in rows:
        r["mask"] = int(r["score"] > mean_s and r["score"] > 2 * min_s
                        and (r["end"] - r["start"]) >= 4)
    regions, cur = [], None
    for r in rows:
        if not r["mask"]:
            if cur:
                regions.append(cur); cur = None
            continue
        if cur and r["start"] <= cur["end"]:             # BPE tokens are contiguous
            cur["end"] = r["end"]
            cur["scores"].append(r["score"])
        else:
            if cur:
                regions.append(cur)
            cur = dict(start=r["start"], end=r["end"], scores=[r["score"]])
    if cur:
        regions.append(cur)
    return regions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="fine-tuned checkpoint dir (e.g. .../ModelA/GlobalTSp/checkpoint-6400)")
    ap.add_argument("--tokenizer", default="jaandoui/DNABERT2-AttentionExtracted")
    ap.add_argument("--outdir", default="tsprom_attention_out")
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--transcripts", nargs="*", default=TRANSCRIPTS)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    meta, seqs = fetch_windows(args.transcripts, os.path.join(args.outdir, "windows.fa"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[model] loading {args.model} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, output_attentions=True, trust_remote_code=True,
        torch_dtype=torch.float32).to(device).eval()

    tok_rows, reg_rows = [], []
    for tx in args.transcripts:
        m, seq = meta[tx], seqs[tx]
        rows = token_scores(model, tokenizer, seq, device, args.max_length)
        covered = max(r["end"] for r in rows)
        if covered < len(seq):
            print(f"[warn] {tx}: only first {covered}/{len(seq)} bp tokenized -- raise --max-length")
        regions = mask_and_merge(rows)

        def genomic(pos0):  # 0-based window pos -> 1-based genomic coord
            return m["gstart"] + pos0 if m["strand"] == 1 else m["gend"] - pos0

        for r in rows:
            tok_rows.append(dict(transcript=tx, gene=m["gene"], **{k: r[k] for k in ("token", "score", "mask")},
                                 rel_start=r["start"] - UP, rel_end=r["end"] - 1 - UP))
        for g in regions:
            gs, ge = genomic(g["start"]), genomic(g["end"] - 1)
            reg_rows.append(dict(
                transcript=tx, gene=m["gene"], chrom=m["chrom"], strand=m["strand"],
                rel_start=g["start"] - UP, rel_end=g["end"] - 1 - UP,   # 0 = TSS
                width=g["end"] - g["start"],
                genomic_start=min(gs, ge), genomic_end=max(gs, ge),
                mean_score=round(sum(g["scores"]) / len(g["scores"]), 4),
                max_score=round(max(g["scores"]), 4),
                seq=seq[g["start"]:g["end"]]))
        print(f"[done] {tx}: {len(regions)} high-attention regions")

    pd.DataFrame(tok_rows).to_csv(os.path.join(args.outdir, "token_attention.csv"), index=False)
    regs = pd.DataFrame(reg_rows).sort_values(["transcript", "rel_start"])
    regs.to_csv(os.path.join(args.outdir, "attention_regions.csv"), index=False)
    print(f"\nTop regions by mean_score:\n{regs.sort_values('mean_score', ascending=False).head(15).drop(columns='seq').to_string(index=False)}")
    print(f"\nWrote {args.outdir}/token_attention.csv and {args.outdir}/attention_regions.csv")


if __name__ == "__main__":
    main()
