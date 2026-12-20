# Stateless I3D features

Run commands from the repository root in the existing `cdfvd` environment
(`pip install -e .`; PyAV installed separately). `project.features` only imports
PyTorch when extracting features or loading upstream statistics. NumPy and SciPy
are sufficient for the numerical CPU checks.

```bash
python scripts/test_features.py --cpu-only --seed 42
python scripts/test_features.py --seed 42 --device cuda
```

The second command requires the pretrained I3D checkpoint (the upstream loader
downloads it on first use), the 16 videos in `example_videos/`, and
`cdfvd/fvd_stats_cache/i3d_ucf101_2048_res128_len16_skip1_seed0.pkl`.
If the examples or statistics are missing, prepare them first:

```bash
bash cdfvd/download_example_videos.sh
mkdir -p cdfvd/fvd_stats_cache
curl --fail --location \
  https://content-debiased-fvd.github.io/files/i3d_ucf101_2048_res128_len16_skip1_seed0.pkl \
  --output cdfvd/fvd_stats_cache/i3d_ucf101_2048_res128_len16_skip1_seed0.pkl
```

Use `--stats PATH`, `--examples DIR`, and `--out DIR` to override locations.
Only load trusted statistics pickles. See [storage rules](STORAGE.md). Default outputs are
`result/test_features/latent/{random_a,random_b,example16}.npy`, matching JSON
sidecars, and `stats/results.json`. Each feature sidecar records model, input
resolution, frames, clip count, seed and inputs. `results.json` records metrics,
thresholds, pass/fail and run settings. A failed assertion/threshold or missing
input returns a nonzero exit status. CPU-only success does **not** imply T1--T4
success; the report identifies its mode and contains no GPU test results.

| Test | Pass criterion |
| --- | --- |
| T1: self-distance, 64 random clips | absolute FVD < 1e-3 |
| T2: symmetry | relative difference < 1e-6 |
| T3: one call on a fresh upstream evaluator, full sets | relative difference < 1e-4 |
| T4: 16 examples versus public UCF-101 statistics | relative difference from 3460.69 < 1e-3 |

Relative difference is `abs(a-b)/max(abs(a),abs(b),float64_epsilon)`.
T4 defaults reproduce the original smoke test's **seed 42**, shuffled loader,
4 workers and loader batch size 16. The reference pickle's **seed 0** describes
its separate 2,048-clip set. `--seed` controls this run's random videos and example
clip sampling; other seeds or worker counts need not reproduce 3460.69. File
ordering/cached VideoClips metadata, decoding versions and video contents also
matter. Use the same example directory/cache and environment as the smoke test;
the report records the dataset's video path order. Do not relax a failing
threshold without investigating these differences.

`extract_i3d(videos, model, batch_size=16)` accepts `(B,T,H,W,3)` uint8 NumPy
arrays. It uses upstream bilinear preprocessing to 224x224 and emits `(B,400)`
float32 logits, including every final partial batch. Input experiment clips
remain 128x128. It uses evaluation mode and no gradients, and restores the
caller's previous training flag. There is no cumulative feature state or
2,048-item limit. An empty extraction returns `(0,400)`; statistical operations
reject empty inputs.

`save_features(path, feats, meta)` accepts a basename or `.npy` path.
`load_features(path)` returns **`(features, metadata)`**. Required metadata keys:
`model`, `resolution`, `frames`, `clips`, `seed`, `inputs`; `clips` must match the
number of rows. Serialization preserves the floating dtype.

`mean_cov` uses float64 population moments with normalization 1/N, matching
upstream FeatureStats. `fvd` and `fvd_vs_stats` use SciPy `sqrtm` and take the real
part as in upstream Eq. (1), without regularization or clipping negative
roundoff. A maximum absolute imaginary component above 1e-3 warns. N < D also
warns, as expected for the 64- and 16-clip tests. The `cdfvd` evaluator itself is
used only for the fresh T3 reference comparison.

For distinct UCF-101 clip sampling (default seed **0**), see [ucf_clips.md](ucf_clips.md).
