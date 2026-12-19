# test_features

Check I3D and FVD against the upstream implementation. The three arrays in `latent/` are random_a, random_b and example16 with JSON sidecars. See `stats/results.json` for T1–T4. Uses example_videos and cached public stats.

```bash
python scripts/test_features.py --seed 42
```
