# Experiment results

Run commands from the repository root. Each `result/{experiment}/README.md`
lists the purpose, commands, outputs and shared inputs. Use `data/` for videos,
configs, manifests and previews, `latent/` for evaluation features (currently
400-dimensional I3D logits), and `stats/` for measurements and test reports.
Create only the subfolders used. Generate figures from saved artifacts.
Keep work logs in `outputs/logs/`.

Every NPY has a matching JSON file with `command`, `config`, `seed`,
`git_commit` (HEAD, null outside a checkout), and `inputs`. Paths are relative
to the repository root except original video names, relative to `dataset_root`.
For generated random inputs the file list is empty. The example feature
dataset list describes source files in dataset order, before shuffling.
Use a committed checkout for report runs. Regenerate old caches in the new
locations. Choose a fresh experiment directory for repeat tests to preserve reports.

Use one CSV row per measurement with these columns.

```csv
condition,seed,metric,value,reference_input,evaluated_input,input_type
```

FVD uses `latent` and both feature paths (or the public reference PKL).
FID uses `data` and both video paths with frame selection and preprocessing
in the config. PIS-state uses `state` and rendering state paths.

Commit README files, JSON, CSV, PNG and preview GIFs. Keep NPY, NPZ,
pickle files, downloaded data and logs on the server.

Store paired UCF motion blur arrays and manifests under
`result/reproduction/data/`, previews under `data/preview/` within that
experiment, and I3D features under `result/reproduction/latent/`.
