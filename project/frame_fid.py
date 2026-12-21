"""Clean-FID on RGB arrays in clip-major, then temporal order."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from project.make_frozen import read_video
from project.storage import provenance, repo_path


def batches(frames, model, device, batch_size):
    import torch
    from cleanfid import fid
    from cleanfid.resize import build_resizer

    resize = build_resizer('clean')
    for i in range(0, len(frames), batch_size):
        images = np.stack([resize(frame) for frame in frames[i:i + batch_size]])
        batch = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().float()
        yield fid.get_batch_features(batch, model, device)


class FrameFeatures:
    def __init__(self, device, batch_size):
        self.device = device
        self.batch_size = batch_size
        self.model = None

    def get(self, source, target, seed):
        from importlib.metadata import version

        video = read_video(source, seed)
        if video.shape != (2048, 16, 128, 128, 3):
            raise ValueError(f'Unexpected reproduction input {video.shape}')
        frames = video.reshape(-1, *video.shape[2:])
        sidecar = target.with_suffix('.json')
        inputs = [source, source.with_suffix('.json')]
        identity = dict(seed=seed, inputs=list(map(repo_path, inputs)),
                        model='inception_v3', mode='clean', package=version('clean-fid'),
                        shape=[len(frames), 2048], dtype='float32',
                        input_mtime_ns=[p.stat().st_mtime_ns for p in inputs])
        if target.exists() or sidecar.exists():
            if not target.exists() or not sidecar.exists():
                raise ValueError(f'Incomplete cache {target}')
            meta = json.loads(sidecar.read_text())
            cached = np.load(target, mmap_mode='r')
            if (any(meta.get(k) != v for k, v in identity.items())
                    or list(cached.shape) != identity['shape'] or cached.dtype != np.float32
                    or not np.isfinite(cached).all()):
                raise ValueError(f'Incompatible cache {target}')
            return cached

        if self.model is None:
            from cleanfid.features import build_feature_extractor
            self.model = build_feature_extractor('clean', device=self.device, use_dataparallel=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            path = Path(tmp) / target.name
            out = np.lib.format.open_memmap(path, mode='w+', dtype='float32', shape=tuple(identity['shape']))
            offset = 0
            for feats in batches(frames, self.model, self.device, self.batch_size):
                if not np.isfinite(feats).all():
                    raise ValueError('Nonfinite Inception features')
                out[offset:offset + len(feats)] = feats
                offset += len(feats)
                if offset % 2048 == 0:
                    print(target.name, offset, '/', len(frames), flush=True)
            if offset != len(frames):
                raise ValueError('Incomplete frame extraction')
            out.flush()
            del out
            meta = dict(identity, **provenance(), clips=len(video), frames=video.shape[1],
                        resolution=video.shape[2], config=dict(batch_size=self.batch_size,
                        device=str(self.device), mode='clean', frame_order='clip then frame, all 16'))
            record = path.with_suffix('.json')
            record.write_text(json.dumps(meta, indent=2))
            target.hardlink_to(path)
            sidecar.hardlink_to(record)
        return np.load(target, mmap_mode='r')
