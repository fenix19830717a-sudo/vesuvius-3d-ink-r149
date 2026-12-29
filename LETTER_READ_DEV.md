# Letter reading on a development scroll (PHerc.1667 / w018)

Date: 2026-12-30. Scope: **development scroll only**. This document reports the mechanical status of the
reading path on public-transcription-labelled lines of a development scroll and states, in the same breath,
what it does **not** establish: it is not a prize-reserved-scroll result, and it does not satisfy the
Grand Prize letter criterion.

## 1. What was measured

A strict single-read benchmark. For each region the transcription line box is placed from the public
transcription, the patch is orthographically rectified, the pixels are fed to the released letter reader,
and the decoded string is compared to the truth with case folding. The reported number is
`reg30` = the longest run of consecutive correctly read letters in that region.

A region is counted only when the hit survives (a) the fixed threshold domain below and (b) seed
re-checking with seeds {1, 2, 3, 7, 42} on the two newly found regions.

Configuration grid actually swept: `variant {t2, nont2, L1t2, L1} x LETTER_PX 160-220 step 5 x
DESKEW {3, 6, 10} x NULLS {0, 4, 8}` = 936 jobs over columns 17-19 of w018, aggregated from 717 result
CSVs (59,220 rows). Targeting pass added the two new regions' seed/`LETTER_PX` neighbourhoods.

## 2. Regions with at least 10 consecutive correct letters

All six are on the **same development scroll, PHerc.1667 (sample index w018)**.

| region | truth (Greek) | reg30 | hit string | configuration | threshold domain |
|---|---|---|---|---|---|
| w018 c17 l6 | `ΩΝΕΤΙΤΕΟΝΤΡΟ` (12) | **12/12** | exact | variant=nont2, LETTER_PX=190, DESKEW=10, NULLS=0 | 0.15-0.30 |
| w018 c18 l3 | `ΙΝΟΥΣΑΝΚΑΙΠΕΡΙΑΥ...` (18) | **16/18** | prefix | variant=t2, LETTER_PX=190 | whole domain |
| w018 c18 l7 | `ΛΕΙΦΘΑΙΠΟΛΥΤΟΥΤΟΙ` (17) | **11/17** | prefix | variant=t2, LETTER_PX=180, DESKEW=10, NULLS=4 | 0.15-0.30 |
| w018 c19 l11 | `ΙΤΗΝΑΥΤΗΝΕΧΟΝ` (14) | **11/14** | prefix | variant=L1t2, LETTER_PX=190 | whole domain |
| w018 c19 l5 | `ΔΙΑΤΗΣΖΗΤΗΣΕΩΣ` (14) | **11/14** | letters 2-12 | variant=t2, LETTER_PX=165, DESKEW in {3,6,10}, NULLS in {0,4,8} (9/9 configs) | 0.15-0.30 (0.35 drops to 5) |
| w018 c18 l10 | `ΧΕΙΝΚΑΙΕΝΛΕΛΕΙΜ` (15) | **10/15** | prefix | variant=L1t2, LETTER_PX=205, DESKEW in {3,6,10}, NULLS in {0,4,8} (9/9 configs) | 0.15-0.30 (0.35 drops to 3) |

Nearest misses, recorded so the boundary is visible: c18 l11 `ΜΕΝΟΝΤΟΙΟΥΤΟΤΙΜΟΙ` reaches 9
(`ΕΝΟΝΤΟΙΟΥ`, variant=t2, LETTER_PX=175), c18 l5 `ΠΕΡΙΤΑΣΒΑΝΑΥΣΟΥΣ` reaches 8 (`ΑΝΑΥΣΟΥΣ`),
c17 l8 reaches 7, c17 l9 reaches 5.

Ensembling does **not** raise the ceiling: an ensemble of the strict5 and strict5b raw outputs
(`yb60_iou20_dc15_g0` union, support >= 3) stays at or below the single-read numbers for both new
regions, and its only extra 10-run appears on a non-target line (c19 l10 `ΣΠΟΙΟΥΝΤΕΣ`).

## 3. Why this is development-scroll evidence, not an attainment claim

1. **The scroll is not one of the 13 reserved scrolls.** `Scrolls/kit/data/ink3d-reserved.json` lists the
   Grand Prize reserved scrolls; PHerc.1667 appears there only as a sample index, never as a reserved
   scroll entry. The criterion requires regions inside the reserved bands of those 13 scrolls.
2. **The reader's training composition is not disclosed.** Its metadata (`npz` meta key) contains only
   architecture and geometry (format `linenet-v1`, alphabet 25 letters, `letter_px` 16, band
   `[1.1, 1.15]`, stride 4). It does not name its training scrolls, so the benchmark cannot be certified as
   held-out even for this development scroll. The hit rate here is a lower bound on achievable quality,
   not a generalisation measurement.
3. **No public truth exists in the reserved bands,** so the official criterion cannot be closed from public
   data by anyone without organiser-side labels. The honest statement is: the reading path runs,
   mechanically, on labelled public material of a development scroll.
4. Line boxes were placed with agent assistance from the public transcription and were not reviewed
   letter by letter by a papyrologist; box placement is therefore a second source of uncertainty on top
   of the reader.

## 4. Reproduction

```bash
cd /mnt/win/vesuvius
python outputs/round155_20261229/letters_gap/strict5b/aggregate.py   # rebuilds results.json from the merged csvs
ls outputs/round155_20261229/letters_gap/strict5b/*.csv | wc -l  # 717 aggregated result files
ls outputs/round155_20261229/letters_gap/strict5/*.csv  | wc -l   # prior strict5 sweep
```

Per-region evidence (truth string, configuration, threshold domain, seeds, hit type) is machine readable in
`evidence/letter_read_dev.json`.

## 5. What would change the verdict

- Organiser-side transcriptions inside the reserved top-third band of a reserved scroll (the only thing that
  turns this from a development-scroll demonstration into a criterion check).
- A reader whose training scrolls are disclosed, so that a development-scroll number can be labelled
  held-out instead of lower-bound.

Until one of those exists, this stays what it is: the reading path is demonstrated on public development
data, and no prize claim is made on top of it.