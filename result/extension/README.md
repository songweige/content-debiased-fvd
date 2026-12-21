# Sensitivity to acceleration error

Run from the repository root in the cdfvd environment with Matplotlib.
The preflight prints the actual destination and available space and checks
the background cache and output collisions. Allow at least 17 GiB free
(15.75 GiB videos, 108 MiB features, plus metadata and a 1 GiB reserve).

```bash
python -m project.render --check
python scripts/test_render.py --seed 0
python -m project.render --preview
```

Stop and inspect data/preview/{simple,tennis,asphalt}_seed0. Each of the
four clips has a grid, a height plot and a GIF ordered left to right by
alpha 0, 0.25, 0.5, 1, 4. The last grid row applies spatial Gaussian blur
(sigma 1 pixel) to the normal composite. Verify background identities,
visibility and common endpoints. Only after approval run

```bash
CUDA_VISIBLE_DEVICES=3 python -u -m project.render --full
python scripts/run_extension.py
```

The default processes all datasets. Select a subset with --dataset and
--seed. Completed files are protected. For a seed-0 pilot, use --full
--seed 0 and then run the statistics script with --seed 0 --out
result/extension/pilot. Continue with the remaining dataset/seed pairs
individually. Use the default statistics command once all pairs are ready.

## Design and assumptions

Use the supplied [basketball](https://github.com/chanyoung4math/snu-fall-2026-signal-processing/blob/main/figures/basketball.png)
in all environments. Resample premultiplied RGBA at fractional positions
without rotation. Tennis and asphalt use frame zero of zero-based clips 13
and 47 in result/ucf101_clean/data/clips_seed1.npy. Simple uses uniform
integer grayscale 22–48. The same seed shares states across environments.
Sample x0, vx, y0, vy independently and uniformly on [0.10,0.30],
[0.40,0.80], [0.12,0.42], [0.55,0.95] and radius on [6,10] pixels before
rejection. Reserve four extra pixels for interpolation. Bound the entire
trajectory using the normal apex plus the maximum alpha-4 displacement.

Time spans [0,1] at 16 samples. One length unit is 128 pixels. With g=1.5,
x=x0+vx*t and y=y0+vy*t-g*t²/2+alpha*g*(1-cos(2*pi*t))/(4*pi²).
Convert upward-positive height to image coordinates at render time.
The independent reference uses RNG stream [seed,1] and paired clips use
[seed,0]. The CPU test accounts for the sinc-squared attenuation of a
second difference and also checks dense-time convergence.

## Storage and reporting

Seed 0 retains all seven sets in data/. All 69 sets retain I3D logits
in latent/ and JSON metadata with initial states and source paths.
Simple uses seeds 0–4 and the other environments use 0–2. Higher seeds
omit alpha 4 and stream video batches directly to I3D.
The statistics command prints seed-0 Check B for normal and alpha 4.
stats/extension.csv contains 58 FVD measurements. stats/summary.csv and
summary.json contain 18 means with sample SD omitted for singleton alpha 4.
stats/extension.png shows alpha 0 through 1, ±1 SD and mean blur FVD.
