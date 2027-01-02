# Package vs public repository consistency (2027-01-02)

Scope: frozen submission package `outputs/round149-20261219/submission_stage_20261219` versus public repository `main` plus releases.
All comparisons were read-only except the WRITEUP.md alignment listed below.

## Six deliverables

| Deliverable | Package | Public | Verdict |
|---|---|---|---|
| Inference code | `candidate_infer.py` 25,500 B sha256 `4d07b871d6dd...5e4c` | identical bytes | byte-identical |
| Weights | `weights/candidate_model.pth` 407,914,179 B sha256 `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833` | release `jan2027-candidate-v1` asset `candidate_model_model_only.pt`, same size, GitHub digest `sha256:4c3b3074...a833` | consistent (three-way: package SHA256SUMS, local recompute, GitHub digest) |
| Write-up | `WRITEUP.md` 17,861 B sha256 `af2d9e800e6a069a9cc935b26fef807423c980802ea4a2cd55503e0bfbd3c57f` | aligned on 2027-01-02, now byte-identical | fixed |
| Run instructions | `RUN_INSTRUCTIONS.md` 4,098 B sha256 `5dae9a98...bb6d` | repository copy 5,829 B is an extended version | byte-exact copy in release `jan2027-package-docs-v1` |
| Training data manifest | `TRAINING_DATA_MANIFEST.md` 6,568 B sha256 `369e241a...74d8` | repository copy 5,770 B differs | byte-exact copy in release `jan2027-package-docs-v1` |
| Licence and notices | `LICENSE` 3,210 B, `LICENSE-SCOPE.md` 924 B, `THIRD_PARTY_NOTICES.md` 4,635 B | repository copies are extended versions; repository additionally carries `LICENSE-WEIGHTS.md` (CC BY-NC 4.0) | byte-exact copies in release `jan2027-package-docs-v1` |

## Notes

- Repository root documents (README.md, RUN_INSTRUCTIONS.md, TRAINING_DATA_MANIFEST.md, THIRD_PARTY_NOTICES.md, LICENSE, LICENSE-SCOPE.md, deploy_model_config.json, SUBMISSION_STAGE_STATUS.md) are extended versions of the package documents. Byte-exact package copies are published as release asset `submission_stage_docs.tar.gz` (21,059 B, sha256 `14ed3786fe30e3894e96d9372c5deb919bab31b1f385d8f018834e6d7c18b666`) together with `SHA256SUMS_DOCS.txt`.
- Public-only files: `LICENSE-WEIGHTS.md`, `run_official_inference.sh`. The latter execs `candidate_infer_v2.py`, which is not part of the frozen package; the package entry point is `candidate_infer.py`.
- `deploy_model_config.json` differs only in `volume_cache_dir` (absolute path in the package, placeholder in the repository).
- Weight download verification: HEAD and range probe return 302 then 200, `content-length: 407914179`, `accept-ranges: bytes`. Full download completed on 2027-01-02 (Asia/Shanghai): asset `candidate_model_model_only.pt` 407,914,179 B, sha256 `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833`, identical to the package `weights/candidate_model.pth` sha256 and to the GitHub asset digest; verification record `SHA256_DOWNLOADED.txt`.
