# Check A

Run from the repository root after [clean extraction](../ucf101_clean/README.md).

```bash
python scripts/test_check_a.py
python scripts/run_checkA.py
```

- A-1 compares each clean set in `result/ucf101_clean/latent/` with the trusted
  public `cdfvd/fvd_stats_cache/i3d_ucf101_2048_res128_len16_skip1_seed0.pkl`.
  Compare both scores to A-2 to assess consistency with the published pipeline.
- A-2 compares disjoint clean seeds 0 and 1 to estimate sampling noise.
- A-3 compares clean seed 0 with S and ST severity 5 from
  `result/reproduction/latent/` to check sensitivity to strong blur.

Use 2,048 clips per set. Verify disjointness at sampling time. Ratios are
descriptive. A single baseline does not establish statistical significance.
Missing blur arrays are skipped individually. Rerun after the reproduction experiment to replace
`stats/checkA.csv` and `stats/checkA.json` with all available comparisons.
Use `--help` for path overrides. Each latent requires its matching JSON.
