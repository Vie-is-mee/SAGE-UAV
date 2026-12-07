# TV2 — Final validation results (07/12/2026)

Status: training and planned TV2 validation comparisons closed; human preference audit complete. Test-dev TV2 not measured. E4 selected by validation APs, then mAP. No FINAL TV1+TV2 experiment. No claim of full UAVGen reproduction.

## Protocol

VisDrone2019-DET: TRAIN-FIT 5474, TRAIN-MONITOR 997, VAL 548. R1 Copy-Paste Mosaic: 750 images, 101956 positive labels. GFL–ResNet50–FPN, seed 2026, 9708 updates, global batch 8, SGD LR 0.005. Mixed runs use 23299 synthetic and 54365 real sample slots. R0 uses a different sampler and only real images; contrasts against R0 are descriptive.

## Measured validation results (%)

| Run | mAP | AP50 | AP75 | APs | APm | APl |
|---|---:|---:|---:|---:|---:|---:|
| R0 | 19.8 | 33.3 | 20.4 | 11.4 | 29.9 | 34.4 |
| Fixed | 19.0 | 32.8 | 19.3 | 11.4 | 28.7 | 30.1 |
| B2 original | 16.8 | 29.7 | 16.6 | 9.5 | 25.9 | 30.7 |
| E1 quality-only | 16.9 | 30.0 | 16.8 | 9.7 | 25.8 | 28.3 |
| E2 curriculum-only | 18.4 | 31.9 | 18.7 | 11.3 | 27.7 | 30.9 |
| E3 B1-v2 | 19.2 | 33.0 | 19.8 | 11.7 | 28.8 | 29.4 |
| E4 SN-SCS | 19.0 | 33.1 | 19.2 | 11.8 | 28.1 | 32.0 |
| COMB-B | 18.9 | 32.7 | 19.3 | 11.5 | 28.5 | 30.0 |

## Findings

- B1 original rejects 750/750 images under all-or-nothing rule. Teacher outputs at most 100 detections/image; 608 R1 images have more than 100 positive labels. B1-v2 preserves all 750 images, all labels and categories, and applies 6874 box adjustments. E3 uses exactly the Fixed schedule: +0.2 mAP, +0.5 AP75, +0.3 APs, -0.7 APl percentage points.
- Human preference audit, one submitted review of 50 stratified ADJUST cases: adjusted preferred 24, original preferred 19, tie 3, unsure 4; 24/43 decisive choices (55.81%). Weighted descriptive estimates 52.98/32.65/5.64/8.73%. Tiny 5/4/1/0, small 7/6/1/1, medium 12/5/1/2, large 0/4/0/1. Not ground-truth accuracy or F1; one TIE notes both boxes wrong.
- B2 original factorial: quality policy effect on APs -1.7 at fixed ratio and -1.8 with tent schedule; tent schedule effect -0.1 with full pool and -0.2 with selected pool. Policy bundles pruning and weighted sampling. Pearson quality vs small-object fraction -0.5424; top188 average tiny count 32.65 vs 60.71 in excluded562. These are associations, not separate causal estimates.
- E4: scale-stratified normalization, soft sampling with coverage, repeat cap47, decreasing 40% to 20% synthetic ratio. All750 images retained, original relative real-image order preserved (not exact iteration positions). +2.2 mAP/+2.3 APs vs old B2; unchanged mAP/+0.4 APs vs Fixed. R0 remains best overall mAP.
- COMB-B: exact E3 labels and exact E4 schedule; interaction contrast from rounded metrics -0.3 mAP/-0.6 APs. No positive synergy observed at seed2026. E4 remains APs-priority candidate.
- TV1 results are separately documented in [reports/tv1/RESULTS.md](../tv1/RESULTS.md). Different baseline protocols; no additive claim.

## Evidence locations

| Run | Kaggle dataset / output |
|---|---|
| R0 | https://www.kaggle.com/datasets/nguyenminhtric/tv2cv1 |
| R1 historical output | https://www.kaggle.com/code/nguyenminhtric/notebook29352dbed4/output (later output version unrelated; use exact recovery ZIP) |
| B1 | https://www.kaggle.com/code/nguyenminhtric/tv3ddd/output |
| Fixed | https://www.kaggle.com/datasets/nguyenminhtric/02cvaaa |
| B2 original | https://www.kaggle.com/datasets/nguyenminhtric/03cvttttt |
| E1 | https://www.kaggle.com/datasets/tricnm123nmtric231/e1netoe |
| E2 | https://www.kaggle.com/datasets/nguyenminhtric/e2netoe |
| E3 | https://www.kaggle.com/datasets/trichh/e3netoe |
| E4 | https://www.kaggle.com/datasets/tnmtric/e4netoe |
| COMB-B | User-supplied executed notebook, config, evidence and verified checkpoint; no confirmed dataset URL |

Source base: `7bb7d0193ed5a2c7306eb0de06987ba6d5056cc3`. SN-SCS module: `aff10e50183b6b30c38330d5a3bb4170cdb8efe5`. Validation closeout: `861b3a61f78ddbb1c27b4278740a9eeb0a2d068b`. COMB-B: `2a6ba8635bca1024a7880036f3207b4b5b39133b`. Checkpoint verification: `41124c3a8fa50ecbac95183093c3f6c08597e79f`. Human audit: `3d40257831c92dc01d49b37fb440f871c6cf5be3`.

COMB-B checkpoint SHA256 independently verified: `9566acb38169c16803f2b1c88324ec3d7fc72396138b65ec62c974e195cfbfec`. Other weight hashes recorded in logs, not independently byte-verified. Full training schedules independently reconstructed and matched recorded SHA256; details in [PROJECT_NOTES.txt](../../PROJECT_NOTES.txt).

## Submission status

Five-chapter Word report, 14-slide deck, and 15-page XeLaTeX PDF/source exported in conversation. These binary artifacts are not claimed to be uploaded to this repository. No additional training planned. Optional locked Test-dev inference only if available. Limitations: one seed, no independent 100-image ground truth, no component-level ablation within SN-SCS, no full diffusion generator reproduction, no FINAL integration. See append-only research journal for historical decisions.
