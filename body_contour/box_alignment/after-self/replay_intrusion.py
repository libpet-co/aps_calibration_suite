"""Replay candidate intrusion confirmation rules on the four post-self lidar streams."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
GUARD = HERE.parents[1] / 'guard'
sys.path.insert(0, str(GUARD))
from classify_points import classify_points
from raw_band import RawBandGeometry

RADIUS_M = 0.04
RULES = ('single', 'two_consecutive', 'three_consecutive')


def has_neighbor(points, previous):
    if not len(points) or not len(previous):
        return np.zeros(len(points), dtype=bool)
    delta = points[:, None] - previous[None, :]
    return np.any(np.sum(delta * delta, axis=2) <= RADIUS_M**2, axis=1)


def replay(points, sizes, stamps, geometry):
    xyz = points[:, :3].astype(float)
    hit, _, _ = classify_points(geometry, xyz)
    cuts = np.r_[0, np.cumsum(sizes)]
    statuses = {name: [] for name in RULES}
    spans = {name: [] for name in RULES}
    previous = linked = np.empty((0, 3))
    for i, stamp in enumerate(stamps):
        adjacent = i > 0 and 0.07 < stamp - stamps[i-1] < 0.14
        if not adjacent:
            previous = linked = np.empty((0, 3))
        frame = slice(cuts[i], cuts[i+1])
        valid = xyz[frame][hit[frame]]
        twice = valid[has_neighbor(valid, previous)]
        thrice = valid[has_neighbor(valid, linked)]
        for rule, evidence in zip(RULES, [valid, twice, thrice]):
            passed = len(evidence) > 0
            trace = statuses[rule]
            if passed and (not trace or not trace[-1] or not adjacent):
                spans[rule].append({'first_scan':i,'last_scan':i,'first_stamp':float(stamp),
                                    'xyz_on_confirmation_m':evidence[0].tolist()})
            elif passed:
                spans[rule][-1]['last_scan'] = i
            trace.append(passed)
        previous, linked = valid, twice
    return dict(frames=len(stamps),duration_s=float(stamps[-1]-stamps[0]),rules={
        k:dict(positive_frames=sum(statuses[k]),episodes=len(spans[k]),events=spans[k]) for k in RULES})


if __name__ == '__main__':
    config = GUARD / 'self_band_geometry.json'
    geometry = RawBandGeometry.from_json(config)
    samples = {}
    for sample in ('training', 'training-repeat', 'holdout-pairs'):
        prefix = 'self_' if sample == 'holdout-pairs' else ''
        with np.load(HERE / (sample+'.npz')) as data:
            samples[sample] = {}
            for side in ('top', 'front', 'left', 'right'):
                key = prefix + side
                samples[sample][side] = replay(data[key],data[key+'_n'],data[key+'_stamps'],geometry)
    out = dict(geometry_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
               input_stage='self_cropped',spatial_radius_m=RADIUS_M,
               adjacent_stamp_gap_s=[.07,.14],event='contiguous positive native scans per sensor',
               samples=samples)
    (HERE/'foot-detection-replay.json').write_text(json.dumps(out,indent=2)+'\n')
    for side in ('left','right','front','top'):
        a=samples['holdout-pairs'][side]
        print(side,a['frames'],round(a['duration_s'],3),[(k,v['episodes']) for k,v in a['rules'].items()])
