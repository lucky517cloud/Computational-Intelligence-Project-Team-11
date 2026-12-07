# Data note: how the T42 subset was built (Member 1)

**Source.** ILSVRC-2012 (ImageNet-1k) through the Kaggle competition
"ImageNet Object Localization Challenge". Only our ten classes were read
(WordNet IDs and label numbers as on the assignment card).

**Resizing and cropping.** The shorter side of each image is scaled to 64 px
with Lanczos resampling (aspect ratio kept), then the central 64 x 64 square
is cut out.
*Approximation:* the centre crop trims the edges of wide or tall photos, so
part of the object can be lost.

**Colour conversion.** Every image is converted to RGB.
- Training folders (TRAIN + VAL source): 12,080 RGB and 176 grayscale files.
  The grayscale ones were converted to RGB by copying the single channel to
  R, G and B. No CMYK files were found.
- TEST (official validation images): `TODO: fill from results/tables/table_1_1_conversions.csv`
  after re-running the builder.

**Rejected files.** `TODO: number from results/splits/rejected.csv`
(an empty file means every image was readable). No image was removed for content.

**Splits.**
- VAL = 10 % of each class's training images, chosen at random with seed 0
  (stratified, so every class keeps the same proportion).
- TRAIN = the remaining training images.
- TEST = the 50 official ILSVRC-2012 validation images of each class
  (500 in total), labelled from the official ground-truth file.
- Counts per class and split: see `results/tables/table_1_1_dataset.csv`.
- The fixed 10 % labelled subset for the label-efficiency study is drawn once
  from TRAIN with seed 1 (`results/splits/labelled10pct_indices.csv`).

**Stored format.** `subset_64.npz` holds `x` (N, 64, 64, 3, NHWC, uint8 0..255)
and `y` (N,) labels 0..9. It is kept on Google Drive, not in Git. Pixels are
stored as uint8 so the file is far under the 200 MB limit of the brief
(float32 in [-1,1] would be about 630 MB). The ICD range [-1,1] is delivered
when loading: `load_split()` in `src/data/dataset.py` returns it by default.

**Reproducibility.** Files are processed in sorted order with fixed seeds.
Re-running `src/data/build_subset.py` on the raw data must print the same
SHA-256: `TODO: paste the hash printed by your Kaggle run`.
