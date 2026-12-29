"""Compare before/after ROS self filtering on matching published scan timestamps."""
import json
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
sys.path.insert(0,str(HERE.parent/'refinement'))
from refine import RawBandGeometry, classify_points, cube_union_volume, write_json

d=np.load(HERE/'holdout-pairs.npz')
old=RawBandGeometry(json.loads((ROOT/'guard/raw_band_geometry.json').read_text()))
cfg=json.loads((ROOT/'guard/self_band_geometry.json').read_text())
new=RawBandGeometry(cfg); no_yellow=RawBandGeometry(dict(cfg,boxes=[]))
self_box=json.loads((HERE/'ros-self-bounds.json').read_text())[0]
stats={}
for s in ['top','front','left','right']:
    kr='raw_'+s; ks='self_'+s
    common,ir,iself=np.intersect1d(d[kr+'_stamps'],d[ks+'_stamps'],return_indices=True)
    assert len(common)>=500
    def per_scan(k,selector,g):
        n=d[k+'_n']
        h=classify_points(g,d[k][:,:3])[0]
        frame=np.repeat(np.arange(len(n)),n)
        totals=np.bincount(frame[h],minlength=len(n))[selector]
        return dict(points=int(totals.sum()),hit_frames=int((totals>0).sum()), max=int(totals.max()),median=float(np.median(totals)))
    xyz=d[ks][:,:3].astype(float)
    inside=((xyz>=self_box['min'])&(xyz<=self_box['max'])).all(1)
    assert not inside.any()
    stats[s]=dict(matched=len(common),old_raw=per_scan(kr,ir,old),old_after_self=per_scan(ks,iself,old),
                  new_band_before_yellow=per_scan(ks,iself,no_yellow),new_after_yellow=per_scan(ks,iself,new),
                  after_self_inside_self=int(inside.sum()))
assert max(d['self_left_stamps'][0],d['raw_left_stamps'][0])>np.load(HERE/'training-repeat.npz')['left_stamps'][-1]
result=dict(sensors=stats,stationary_samples=len(d['motion']),max_abs_velocity=float(np.abs(d['motion'][:,1:]).max()),
    input_stage='self_cropped',excluded_volume_cm3={r.name:cube_union_volume(r.crops) for r in new.regions})
write_json(HERE/'holdout-results.json',result)
print(json.dumps(result))
