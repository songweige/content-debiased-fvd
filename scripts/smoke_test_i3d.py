# scripts/smoke_test_i3d.py
# I3D checkpoint 다운로드와 FVD 계산 경로를 확인한다.
import numpy as np
from cdfvd import fvd

ev = fvd.cdfvd('i3d', n_real='full', n_fake='full')

rng = np.random.default_rng(0)
a = rng.integers(0, 256, (64, 16, 128, 128, 3), dtype=np.uint8)
b = rng.integers(0, 256, (64, 16, 128, 128, 3), dtype=np.uint8)

# 1) 같은 세트끼리: 0에 가까워야 함
print('FVD(a, a) =', ev.compute_fvd(a, a.copy()))

# stats를 비우지 않으면 앞의 feature가 누적됨
ev.empty_real_stats(); ev.empty_fake_stats()

# 2) 같은 분포의 다른 세트: 작은 양수
print('FVD(a, b) =', ev.compute_fvd(a, b))