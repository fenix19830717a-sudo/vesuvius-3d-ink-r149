# Package vs public repository consistency (2027-01-02)

Scope: frozen submission package `outputs/jan2027/submission_freeze_20270102` versus public repository `main` plus releases (docs release `jan2027-package-docs-v4` is current; v1/v2/v3 kept as history).
All comparisons were read-only except the WRITEUP.md alignment listed below.

## Six deliverables

| Deliverable | Package | Public | Verdict |
|---|---|---|---|
| Inference code | `candidate_infer.py` 25,500 B sha256 `4d07b871d6dd...5e4c` | identical bytes | byte-identical |
| Weights | `weights/candidate_model.pth` 407,914,179 B sha256 `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833` | release `jan2027-candidate-v1` asset `candidate_model_model_only.pt`, same size, GitHub digest `sha256:4c3b3074...a833` | consistent (three-way: package SHA256SUMS, local recompute, GitHub digest) |
| Write-up | `WRITEUP.md` 23,209 B sha256 `48cd1eeb921f6dc6f3089021971b6732a3fb13eafccc6dcc7c773c655d65f000` | aligned 2027-01-02 T13, now byte-identical | aligned 2027-01-02 T13 |
| Run instructions | `RUN_INSTRUCTIONS.md` 4,639 B sha256 `ec18ceeac963587fb4f9056a460242651dd196668369c8e298d5df2367303635` | aligned 2027-01-02 T13, now byte-identical | aligned 2027-01-02 T13 |
| Training data manifest | `TRAINING_DATA_MANIFEST.md` 6,538 B sha256 `122a8929...aed3` | repository copy 5,770 B differs (extended version; package copy is authoritative for GAP-9 14,298 extra patches) | byte-exact copy in release `jan2027-package-docs-v4` |
| Licence and notices | `LICENSE` 3,210 B, `LICENSE-SCOPE.md` 924 B, `THIRD_PARTY_NOTICES.md` 4,635 B | repository copies are extended versions; repository additionally carries `LICENSE-WEIGHTS.md` (CC BY-NC 4.0) | byte-exact copies in release `jan2027-package-docs-v4` |

## Notes

- Repository root documents (README.md, RUN_INSTRUCTIONS.md, TRAINING_DATA_MANIFEST.md, THIRD_PARTY_NOTICES.md, LICENSE, LICENSE-SCOPE.md, deploy_model_config.json, SUBMISSION_STAGE_STATUS.md) are extended versions of the package documents. Byte-exact package copies of the current freeze are published as release asset `submission_stage_docs.tar.gz` (23,022 B, sha256 `5b8ee8832de39194d744b2794650edf9e9b3a6597841542b57beda0096b1b3eb`, tag `jan2027-package-docs-v4`) together with `SHA256SUMS_DOCS.txt`; v1 (14ed3786...), v2 (a16d8224...) and v3 (ce05e03d...) are kept as history.
- Public-only files: `LICENSE-WEIGHTS.md`, `run_official_inference.sh`. The latter execs `candidate_infer_v2.py`, which is not part of the frozen package; the package entry point is `candidate_infer.py`.
- `deploy_model_config.json` differs only in `volume_cache_dir` (absolute path in the package, placeholder in the repository).
- Weight download verification: HEAD and range probe return 302 then 200, `content-length: 407914179`, `accept-ranges: bytes`. Full download completed on 2027-01-02 (Asia/Shanghai): asset `candidate_model_model_only.pt` 407,914,179 B, sha256 `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833`, identical to the package `weights/candidate_model.pth` sha256 and to the GitHub asset digest; verification record `SHA256_DOWNLOADED.txt`.

## T11 consistency update (2027-01-02)

- Docs v2 published as tag/release `jan2027-package-docs-v2` (v1 kept): `submission_stage_docs.tar.gz` 22,880 B, sha256 `a16d822469478aabe183329e2386ce9d2097870ebd7994cd69dcae2e6ada8acc`.
- Repository root `WRITEUP.md` and `RUN_INSTRUCTIONS.md` were aligned byte-identically to the frozen package (T11 wording fixes: INK-05 single-point 9.362 um scope and INK-07 whole-volume extrapolation; reserved-region audit v3 PASS_by_scroll_identity; tilt3 update).
- Repository `SUBMISSION_STAGE_STATUS.md` stale "real 8-9 um scroll" wording was aligned to the single-point/extrapolation wording.

## T12 consistency update (2027-01-02)

- Freeze-synced docs v3 published as tag/release `jan2027-package-docs-v3` (Latest): `submission_stage_docs.tar.gz` 22,985 B, sha256 `ce05e03d346725aa27c598317b72db2a3c4360be7f5399502012eecdeacfac5d`; all 9 docs are byte-identical to `outputs/jan2027/submission_freeze_20270102`.
- `TRAINING_DATA_MANIFEST.md` in the freeze was updated at the stale statement on the v4 extra patch scope: 867 (v3 subset) -> 14,298 (full public PHercParis4 set, GAP-9 CLOSED, list and bbox evidence present). New size 6,538 B, sha256 `122a8929e8ecc69af0bd9ddddca7d2464f8c5f2b09a95b9b6f53f1f3bd61aed3`.
- Freeze `SHA256SUMS` recomputed: 1,209 lines, sha256 `ae293b707a013d6fd44a0b0d072e2ff5cab6c332688f68ec685faa6fafcbc8af`; `sha256sum -c` reports all OK.

## T13 consistency update (2027-01-02)

- Docs v4 published as tag/release `jan2027-package-docs-v4` (Latest): `submission_stage_docs.tar.gz` 23,022 B, sha256 `5b8ee8832de39194d744b2794650edf9e9b3a6597841542b57beda0096b1b3eb`; all 9 docs are byte-identical to `outputs/jan2027/submission_freeze_20270102`.
- Strict 8-9 um wording aligned: RUN_INSTRUCTIONS.md rev T13 (single 9.362 um reference point OUT-OF-RANGE of the 8-9 um evaluation band and 9.6 um training nominal), WRITEUP.md 9.1 (outside the 8-9 um evaluation band; strict compliance BLOCKED), SUBMISSION_STAGE_STATUS.md (single OUT-OF-RANGE reference point; three identical runs).
- New hashes: RUN_INSTRUCTIONS.md 4,639 B `ec18ceeac963587fb4f9056a460242651dd196668369c8e298d5df2367303635`; WRITEUP.md 23,209 B `48cd1eeb921f6dc6f3089021971b6732a3fb13eafccc6dcc7c773c655d65f000`; SUBMISSION_STAGE_STATUS.md 7,617 B `ced0bd1d6fb5221b65bd79e49866a62e06167a75572428c75a119c293c9b547b`.
- Freeze `SHA256SUMS` recomputed: 1,209 lines, 173,594 B, sha256 `f4ad031064b08ab476205682e84f1b9630a875e136886796ee3f6f0f4bd68588`; `sha256sum -c` all OK.
