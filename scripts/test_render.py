"""CPU checks of projectile dynamics, pairing, sampling and rasterization."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project.render import ALPHAS, G, SIZE, T, ball_image, render_clip, sample, trajectory


def test(seed):
    ball = ball_image()
    states = sample(seed)
    assert states[:4] == sample(seed, count=4)
    assert states != sample(seed, True)
    h = T[1] - T[0]
    for state in states:
        for a in ALPHAS.values():
            x, y = trajectory(state, a)
            margin = state[4] / SIZE
            assert np.min([x, 1-x, y, 1-y]) >= margin
            # Exact centered second difference of the sampled cosine.
            expected = -G + a*G*np.cos(2*np.pi*T[1:-1])*np.sinc(h)**2
            assert np.max(abs(np.diff(y, 2)/h**2 - expected)) < 1e-10
    dense = np.linspace(0, 1, 1001)
    for a in ALPHAS.values():
        _, y = trajectory(states[0], a, dense)
        np.testing.assert_allclose(np.diff(y, 2)*1e6,
                                   -G + a*G*np.cos(2*np.pi*dense[1:-1]), atol=2.1e-5)
    for bg in (None, np.zeros((SIZE, SIZE, 3), np.uint8)):
        for state in states[:4]:
            clean = render_clip(state, 'alpha0', bg, ball)
            for key in ALPHAS:
                clip = render_clip(state, key, bg, ball)
                assert clip.dtype == np.uint8 and clip.shape == (16, 128, 128, 3)
                np.testing.assert_array_equal(clean[[0, -1]], clip[[0, -1]])
                np.testing.assert_array_equal(clip, render_clip(state, key, bg, ball))
            assert not np.array_equal(clean, render_clip(state, 'blur', bg, ball))
    state = states[0].copy()
    state[0] = 20.1 / SIZE
    first = render_clip(state, 'alpha0', None, ball)[0]
    state[0] = 20.35 / SIZE
    assert not np.array_equal(first, render_clip(state, 'alpha0', None, ball)[0])
    print('PASS dynamics, bounds, pairing, repeatability and subpixel motion')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    test(parser.parse_args().seed)
