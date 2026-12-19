# ucf101_clean

Shared inputs for Check A and Exp 1 from data_download/UCF-101. Each command produces `data/clips_seedN.{npy,json,png}`. Seed 1 excludes the seed 0 selection.

```bash
python -m project.ucf_clips --seed 0
python -m project.ucf_clips --seed 1 --exclude result/ucf101_clean/data/clips_seed0.json
```
