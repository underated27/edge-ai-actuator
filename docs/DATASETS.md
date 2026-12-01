# Data provenance and reproduction

## Included in this repository

- `data/raw/default`: 48 seeded synthetic runs, 100 cycles/run, seed42.
- `data/raw/smoke`: small synthetic inspection dataset.
- `data/processed/default` and `smoke`: corresponding features, manifests and quality metadata.
- `ml/artifacts/default` and `commissioned`: trusted saved-model snapshots and evaluation files.
- `data/motor5v/synthetic_v1`: explicitly synthetic 5 V motor examples with separate schemas.
- `research/kuka/artifacts`: derived features, frozen protocols, scores, model exports and
  positive/negative research results. These are not the original MAT recordings.
- `data/external/ur3/dataset_02052023.xlsx`: the supplied UR3 CobotOps workbook, credited below.

The included synthetic snapshots intentionally make the first dashboard run and
regression suite reproducible. Keep their archive/manifest hashes consistent.
Generate later experiments into new directories; never replace recorded evidence
silently. Measured logs under `data/motor5v/measured/` are ignored by default.

## UR3 CobotOps

Source: Tyrovolas, Aliev, Antonelli and Stylios (2024), UCI Machine Learning Repository,
DOI https://doi.org/10.24432/C5J891. License: CC BY4.0.

The workbook contains 7,409 operational records with joint current, temperature,
speed, gripper current and protective-stop/grip-loss labels. It has no vibration
channel or confirmed bearing/imbalance/misalignment labels. It is supplied for
separate analysis, not used to train the main four-class forest or validate RUL.

## KUKA KR16 recorded research

Moore and Sawyer, *High-Frequency Sensor Signals from a One-Year Long Accelerated
Wear Test of a KUKA KR16 Industrial Robotic Arm*, Sheffield ORDA/Figshare,
DOI https://doi.org/10.15131/shef.data.27368490.v1. License: CC BY4.0.
Publisher metadata and documentation are preserved under
`verification/dataset_review_20261025/`. Full source links, sizes and checksums are
in `source_metadata.json`; the selected November subset manifest is in
`docs/datasets/kuka_reference_download_manifest.json`.

The local working collection is about20 GB. Its raw MAT files and multi-GB ZIP
archives are deliberately outside Git history. Obtain recordings from the credited
publisher, retain filenames and place the selected files in this layout:

```text
../Datasets/
  October 2022/           healthy experimental phase
  November 2022 reference/ bounded healthy subset
  June 2023/              post-crash experimental phase
  October 2023/           later post-crash experimental phase
```

The paths are relative to the repository root. Another collection location can be
passed explicitly with `python -m research.kuka.features --dataset /path/to/Datasets`.
Do not assume event phase is a verified mechanical root cause or failure time.

The included bounded fetcher downloads only the predefined healthy November subset:

```sh
python -m research.kuka.fetch_reference --output '../Datasets/November 2022 reference'
```

It checks HTTP ranges, ZIP members, CRC and hashes and refuses a full-archive fallback.
It can still require up to2.2 GB and network access. The remaining months must be
obtained from the publisher. Run extraction/training into a separately versioned
artifact directory when changing the protocol; see the research README.

## Publication boundaries

No dataset license changes by inclusion in this private repository. Preserve attribution
and document transformations before redistribution. No real failure-life labels are
invented from archive order, calendar duration, simulator severity or display outputs.
