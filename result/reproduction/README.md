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
