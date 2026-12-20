"""CPU-only Check A tests with temporary synthetic inputs."""

import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.extract_latents import validate
from project.features import fvd, save_features
from project.storage import ROOT, repo_path
from scripts import run_checkA as check


class CheckA(unittest.TestCase):
    seed = 0

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_validation(self):
        source, out = self.root / 'in.npy', self.root / 'out'
        valid = np.zeros((2, 4, 8, 8, 3), dtype=np.uint8)
        np.save(source, valid)
        with self.assertRaises(FileNotFoundError):
            validate(source, out, 1)
        source.with_suffix('.json').write_text('{"seed": 7}')
        clips, seed = validate(source, out, 1)
        self.assertIsInstance(clips, np.memmap)
        self.assertEqual(seed, 7)
        for suffix in ('.json', '.npy'):
            target = out.with_suffix(suffix)
            target.touch()
            with self.assertRaises(FileExistsError):
                validate(source, out, 1)
            target.unlink()
        for invalid in (valid[0], valid[..., :1], valid.astype(float)):
            np.save(source, invalid)
            with self.assertRaises(ValueError):
                validate(source, out, 1)

    def test_measurements(self):
        rng = np.random.default_rng(self.seed)
        a = rng.normal(size=(64, 8)).astype(np.float32)
        self.assertLess(abs(fvd(a, a)), 1e-6)
        paths = {k: self.root / (k + '.npy') for k in ('clean0', 'clean1', 's', 'st')}
        public = self.root / 'public.pkl'
        args = ['--out', str(self.root), '--public', str(public)]
        for k, path in paths.items():
            args.extend(['--' + k, str(path)])
        meta = dict(model='i3d_logits_400', frames=16, resolution=128, clips=64, inputs=[], seed=0)
        save_features(paths['clean0'], a, meta)
        save_features(paths['clean1'], a + 1, dict(meta, seed=1))
        with patch.object(check, 'I3D_DIM', 8), patch.object(check, 'public_count', return_value=64), \
                patch.object(check, 'fvd_vs_stats', side_effect=lambda x, p: fvd(x, a)):
            for count, key in enumerate((None, 's', 'st'), 3):
                if key:
                    save_features(paths[key], a + count, meta)
                with self.assertWarns(UserWarning):
                    check.main(args)
                with (self.root / 'checkA.csv').open() as stream:
                    reader = csv.DictReader(stream)
                    rows = list(reader)
                    self.assertEqual(reader.fieldnames, 'condition seed metric value reference_input evaluated_input input_type'.split())
                self.assertEqual([row['condition'] for row in rows],
                                 ['A1_public_stats', 'A1_public_stats', 'A2_same_distribution',
                                  'A3_detect_S_sev5', 'A3_detect_ST_sev5'][:count])
                self.assertEqual([row['seed'] for row in rows], list('01000')[:count])
                self.assertAlmostEqual(float(rows[2]['value']), 8, places=5)
                self.assertEqual(rows[2]['reference_input'], repo_path(paths['clean0']))
                self.assertEqual(rows[2]['evaluated_input'], repo_path(paths['clean1']))
                report = json.loads((self.root / 'checkA.json').read_text())
                self.assertEqual(len(report['skipped']), 5 - count)
                self.assertNotIn(str(ROOT), json.dumps([rows, report]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    CheckA.seed = parser.parse_args().seed
    unittest.main(argv=[sys.argv[0]])
