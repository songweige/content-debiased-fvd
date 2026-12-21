# ucf101_clean

Shared inputs for Check A and the reproduction experiment from data_download/UCF-101. Each command produces `data/clips_seedN.{npy,json,png}`. Seed 1 excludes the seed 0 selection.

```bash
python -m project.ucf_clips --seed 0
python -m project.ucf_clips --seed 1 --exclude result/ucf101_clean/data/clips_seed0.json
```

Extract the shared I3D logits once per set. Each basename gets NPY and JSON files.

```bash
python -m project.extract_latents --input result/ucf101_clean/data/clips_seed0.npy --out result/ucf101_clean/latent/i3d_clean_seed0
python -m project.extract_latents --input result/ucf101_clean/data/clips_seed1.npy --out result/ucf101_clean/latent/i3d_clean_seed1
```
