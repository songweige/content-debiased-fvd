# UCF-101 motion blur reproduction

Use the paired clean seed 0 cache from `result/ucf101_clean/data/`.
Run from the repository root.

```bash
# Install PyTorch first as described in requirements.txt.
python -m pip install -r requirements.txt
python -m pip check
python scripts/test_corrupt_ucf.py && \
python project/corrupt_ucf.py --preview
```

Both commands use the CPU. Inspect `data/preview/` before continuing. Each of the first four clips has
two PNG grids (clean and severities 1–5 at frames 0, 5, 10, 15) and three
GIFs (levels 1, 3, 5, left to right clean, S, ST, 100 ms per frame).
Check for consistent directions within S clips and varying directions in ST.
The preview records all angles in preview.json and estimates runtime.

Only after visual approval, run

```bash
python project/corrupt_ucf.py --full
```

This writes ten `data/{S,ST}_sev{k}_seed0.npy` arrays and JSON sidecars
(15 GiB total array payload). Existing outputs are protected. Use a fresh
`--out` data directory to repeat. The seed controls blur. Use `--input`
to select another clean cache. Row i retains the source manifest's video
and start frame at row i.

Following the [NumPy implementation](https://github.com/bethgelab/imagecorruptions),
we call the private function `_motion_blur` directly. The program checks its
signature at runtime. Radius and sigma are (10,3), (15,5), (15,8), (15,12),
(20,15). Apply them unchanged at 128 × 128. Clip to [0,255] and round to
the nearest integer before uint8 conversion. Ge et al. did not specify the
exact implementation. Kernel discretization and boundary handling may
differ from ImageNet-C's ImageMagick implementation.

Angles are uniform from −45 to 45 degrees, one per clip for S and one per
frame for ST. Separate generators use [seed, mode index, severity], with S=0
and ST=1. Preview and full generation share the same initial draws.
The synthetic test checks mean squared error across levels on repeated
noise frames. Monotonicity is not guaranteed for every natural video.

## Measurement

Run from the repository root with the completed clean and blur caches and
clean I3D features. Select a visible GPU before extraction.

```bash
python -m pip install clean-fid==0.1.35 matplotlib
python scripts/test_run_reproduction.py
export CUDA_VISIBLE_DEVICES=3
for mode in S ST; do
  for k in 1 2 3 4 5; do
    name="${mode}_sev${k}_seed0"
    python -m project.extract_latents --input "result/reproduction/data/$name.npy" --out "result/reproduction/latent/i3d_$name" || break 2
  done
done
python -m project.make_frozen --seed 0
python -m project.extract_latents --input result/reproduction/data/frozen_seed0.npy --out result/reproduction/latent/i3d_frozen_seed0
python scripts/run_reproduction.py --seed 0
python scripts/run_checkA.py
```

Skip extraction for existing verified latents. The CPU test compares two
200-image PNG folders with direct RGB arrays in clean mode. It may download
Inception weights. The production path keeps all 16 frames in clip order,
including repetitions of frame zero in frozen clips. It caches 12 Inception
arrays under latent/ (3 GiB total). Allow another 1.5 GiB for frozen clips.

A complete run writes 22 measurements to stats/reproduction.csv, the two
metric rows to stats/summary.csv, provenance and skipped comparisons to
stats/summary.json, and severity curves to stats/reproduction.png.
Missing inputs skip only the affected metric. Means require all five
levels. Frozen scores are separate. A-2 ratios apply only to FVD.
Use --out with a new stats directory after an incomplete run.
Compatible caches are reused. Changed input timestamps invalidate a cache.
The final Check A command refreshes the existing Check A report.
