"""CPU checks using synthetic RGB frames and the installed blur implementation."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.corrupt_ucf import ANGLE, LEVELS, MODES, generate


def test(seed):
    rng = np.random.default_rng(seed)
    stills = rng.integers(0, 256, (4, 1, 48, 48, 3), dtype=np.uint8)
    clean = np.repeat(stills, 16, axis=1)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / 'clean.npy'
        np.save(source, clean)
        source.with_suffix('.json').write_text(json.dumps(dict(shape=clean.shape)))
        first, second = root / 'first', root / 'second'
        generate(source, first, seed, True)
        preview = first / 'preview'
        assert len(list(preview.glob('*.png'))) == 8
        assert len(list(preview.glob('*.gif'))) == 12
        with Image.open(preview / 'clip0_sev3.gif') as gif:
            assert gif.size == (144, 48) and gif.n_frames == 16
        assert not list(first.glob('*.npy'))
        records = json.loads((preview / 'preview.json').read_text())['variants']
        for folder in (first, second):
            generate(source, folder, seed, False)
        for mode in MODES:
            errors = []
            for k in LEVELS:
                name = f'{mode}_sev{k}_seed{seed}'
                path = first / (name + '.npy')
                x = np.load(path)
                assert x.shape == clean.shape and x.dtype == clean.dtype
                assert path.read_bytes() == (second / path.name).read_bytes()
                meta = json.loads(path.with_suffix('.json').read_text())
                other = json.loads((second / (name + '.json')).read_text())
                assert meta['angles'] == other['angles'] == records[name]['angles']
                angles = np.asarray(meta['angles'])
                assert angles.min() >= ANGLE[0] and angles.max() <= ANGLE[1]
                if mode == 'S':
                    assert angles.shape == (4,) and np.all(x == x[:, :1])
                else:
                    assert angles.shape == (4, 16)
                    assert all(len(set(row)) == 16 for row in angles)
                    assert np.any(x != x[:, :1])
                errors.append(float(np.mean((x.astype(float) - clean)**2)))
            print(mode, 'MSE', errors)
            assert np.all(np.diff(errors) > 0)
        for preview_only in (True, False):
            try:
                generate(source, first, seed, preview_only)
            except FileExistsError:
                continue
            raise AssertionError('Overwrite accepted')
    print('PASS')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    test(parser.parse_args().seed)
