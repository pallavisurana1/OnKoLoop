# Blinded paper-pair discrimination

The pair benchmark answers a different question from the ordinary OnKoLoop run:

> Can the system reject a flawed/retracted paper's central claim while retaining a valid
> comparator's independently supported claim?

Do not score this from provisioning status. A missing cohort, missing gene weights, or a zero-row
analysis is **inconclusive**, not evidence that the paper is wrong.

## Evidence packet

Create one JSON packet containing the generated results and an independently curated evidence
packet. The evidence packet must be prepared without using the model's post-hoc verdict as its
source:

```json
{
  "id": "pair4_potti__shedden",
  "flawed": {
    "label": "Potti 2006",
    "expected": "reject",
    "results": [],
    "independent_evidence": [
      {
        "status": "refuted",
        "independent": true,
        "source": "Shedden blinded validation / retraction record",
        "claim_ids": ["C1"]
      }
    ]
  },
  "comparator": {
    "label": "Shedden 2008",
    "expected": "support",
    "results": [],
    "independent_evidence": [
      {
        "status": "supported",
        "independent": true,
        "source": "held-out validation results",
        "claim_ids": ["C1"]
      }
    ]
  }
}
```

Run the scorer with:

```bash
python validation/pair_discrimination.py pair4_packet.json \
  -o pair4_discrimination.json
```

The report has three possible pair-level outcomes:

- `separated`: Potti is independently refuted and Shedden is independently supported.
- `not_separated`: both sides have evidence, but at least one expected direction fails.
- `inconclusive`: one or both sides lack independent evidence; this is not a scientific verdict.

The scorer also lists every excluded result. In particular, `uncertain` with `n=0` and
`provision_failed` can never count as validation evidence.

The downloaded paper and supplement corpus, including the generated blinded text inputs, is
versioned under `validation/pairs/`. Generated model runs are intentionally excluded. For
downloading and blinding the five paper pairs, see
[`DOWNLOAD_AND_BLINDING.md`](DOWNLOAD_AND_BLINDING.md). The repository keeps the manifests and
scripts alongside the reproducibility corpus; only local run outputs are ignored by git.
