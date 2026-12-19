# UCF-101 clip cache

Run from the repository root in the existing `cdfvd` environment (PyTorch,
torchvision and PyAV are required). Sampling and decoding use the CPU; no I3D
model or GPU is needed. The default seed is **0**, independently of the seed 42
used by the earlier `features.py` T4 smoke test.

```bash
python -m project.ucf_clips --seed 0
```

Defaults: `--data_folder data_download/UCF-101 --n_clips 2048 --seq_len 16
--resolution 128`. Default output is `result/ucf101_clean/data/clips_seed{seed}`.
The command writes:

- `.npy`: uint8 `(2048,16,128,128,3)` via `np.lib.format.open_memmap`;
  1,610,612,736 payload bytes (1.50 GiB), plus the NPY header.
- `.json`: seed, settings, input root, selected video indices, relative paths,
  zero-based clip start frames, exclusions, skipped short videos and preview layout.
- `.png`: first four selected clips, four uniformly spaced frames per clip.
  Row numbers map directly to JSON array positions.

The `model` field is null because these outputs are raw clips. The same JSON
sidecar describes both the array and preview. `--preview_clips` and
`--preview_frames` change the preview size. `--out` accepts a basename or `.npy`
path. Existing outputs are refused. Outputs are staged in the destination
filesystem; the manifest is published last. Caught decoding/write failures
remove temporary and newly published files.

For Check A-2, create two disjoint sets:

```bash
python -m project.ucf_clips --seed 0 --out result/ucf101_clean/data/clips_seed0
python -m project.ucf_clips --seed 1 --exclude result/ucf101_clean/data/clips_seed0.json \
  --out result/ucf101_clean/data/clips_seed1
```

Exclusion uses dataset-relative paths, not indices, so it survives changed
filesystem enumeration and a relocated dataset root. Supply a completed manifest
from this sampler against the same video collection; malformed, duplicate or
unknown excluded paths fail explicitly. After exclusions and short-video
filtering, an insufficient population fails instead of sampling with replacement.

Eligible videos are sorted by relative path and sampled with
`numpy.random.default_rng(seed).choice(..., replace=False)`. One sequential
VideoDataset access is made per selected video index. Python `random` is seeded
before decoding to reproduce temporal starts. Upstream VideoClips uses stride one
and no frame-rate resampling, so its selected clip index is the zero-based start
frame. Spatial preprocessing and float-to-byte conversion match the upstream
pipeline. The selected dataset index is recorded alongside the path.

A project-local VideoDataset subclass prevents the upstream retry/next-video
fallback from silently changing the selection. Decode failures stop with the
video path. No source files in `cdfvd/` are modified. VideoDataset may create its
normal `metadata_<frames>.pkl` cache in the input folder. Use trusted caches;
if the video collection changes, rebuild stale metadata before retrying.

## Validation

```bash
# NumPy/Pillow checks, including failure handling (no decoder dependencies).
python scripts/test_ucf_clips.py --seed 0

# Actual VideoDataset/PyAV smoke test: at least 8 valid input videos.
python scripts/test_ucf_clips.py --seed 0 --data_folder example_videos \
  --out result/test_ucf_clips
```

The real test writes three small caches: A and its same-seed repeat (4 clips
each), plus B excluding A (4 clips). Use a new `--out` directory for repeat test
runs, since existing clip artifacts are protected. Test outcomes are saved to
`stats/results.json`. A synthetic-only pass is explicitly marked `real_decoding: not run`.

Pass criteria:

- Same-seed runs have identical selected paths, start frames and array bytes.
- Each set contains exactly the requested number of unique video paths.
- Excluded and selected path sets have empty intersection.
- Default production array is uint8 `(2048,16,128,128,3)`; JSON row counts agree.
- Preview shows usable, correctly ordered frames (inspect manually on real data).
- Short videos are skipped before selection; decoder failures are not substituted.

The implemented CPU checks cover seed default, repeatability, memmap shape/dtype,
path-order stability, disjointness, JSON/PNG validity, invalid exclusions,
insufficient population, overwrite refusal, cleanup and random-state restoration.
Real UCF decoding and the full 2,048-clip run must be checked on the data machine.
