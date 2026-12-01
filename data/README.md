# Included data and external sources

The default and smoke folders under `raw/` and `processed/` are reproducible synthetic
snapshots used by the main saved model and tests. `motor5v/synthetic_v1/` is a separate
explicitly synthetic motor example; its current-magnitude feature is not current RMS.
`external/ur3/` contains the supplied, credited UR3 operational workbook.

Consult [the dataset guide](../docs/DATASETS.md) for shapes, source attribution,
external KUKA downloads and evaluation boundaries. The full external MAT collection
and operator-measured logs are excluded from version control. Keep manifests and
their archive/CSV bytes together, because checksums preserve provenance.
