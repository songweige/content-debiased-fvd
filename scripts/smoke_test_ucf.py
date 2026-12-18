# scripts/smoke_test_ucf.py
from cdfvd import fvd

ev = fvd.cdfvd('i3d', n_real=2048, n_fake='full')
ev.load_videos('ucf101', data_type='stats_pkl', resolution=128, sequence_length=16)
loader = ev.load_videos('./example_videos/', data_type='video_folder',
                        resolution=128, sequence_length=16)
ev.compute_fake_stats(loader)
print('n_fake =', ev.fake_stats.num_items)
print('FVD(example16, UCF101 stats) =', ev.compute_fvd_from_stats())