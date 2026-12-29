"""Fit left shadow-monitor crop boxes to cleared 021 scans and replay held-out frames."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'guard'))
from raw_band import BAND_EPS, RawBandGeometry


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def rows(points, region):
    return ((points >= region.low - BAND_EPS) & (points <= region.high + BAND_EPS)).all(axis=1)


def load_left(name):
    with np.load(ROOT / 'body-surface' / name) as data:
        return data['xyz_channel_intensity'], data['source_counts'][:, 1]


def fit_left(points, counts, region):
    frame_id = np.repeat(np.arange(len(counts)), counts)
    selected = rows(points[:, :3].astype(float), region)
    groups = []
    for channel in np.unique(points[selected, 3]):
        take = selected & (points[:, 3] == channel)
        xyz = points[take, :3]
        distinct, inverse = np.unique(xyz, axis=0, return_inverse=True)
        pairs = cKDTree(distinct).query_pairs(.015, output_type='ndarray')
        graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(distinct), len(distinct)))
        _, labels = connected_components(graph, directed=False)
        for label in np.unique(labels):
            members = labels[inverse] == label
            frames = len(np.unique(frame_id[take][members]))
            if frames < .75 * len(counts):
                continue
            cluster = xyz[members].astype(float)
            low = np.maximum(np.floor(cluster.min(axis=0) * 1000) / 1000, region.low)
            high = np.minimum((1 + np.floor(cluster.max(axis=0) * 1000)) / 1000, region.high)
            groups.append(dict(bounds=np.column_stack([low, high]).ravel().tolist(),
                               frames=frames, points=len(cluster), channel=int(channel)))
    return sorted(groups, key=lambda x: x['bounds'][0])


def replay(points, counts, config, side='left'):
    region = next(g for g in RawBandGeometry(config).regions if g.name == side)
    xyz = points[:, :3].astype(float)
    band = rows(xyz, region)
    remaining = band.copy()
    for low, high in region.crops:
        remaining &= ~((xyz >= low) & (xyz < high)).all(axis=1)
    frames = np.repeat(np.arange(len(counts)), counts)
    def stats(mask):
        n = np.bincount(frames[mask], minlength=len(counts))
        return dict(total=int(n.sum()), median=float(np.median(n)), minimum=int(n.min()),
                    maximum=int(n.max()), nonzero_frames=int((n > 0).sum()))
    return dict(frames=len(counts), band=stats(band), background=stats(band & ~remaining),
                remaining=stats(remaining))


if __name__ == '__main__':
    original = json.loads((ROOT/'guard'/'APS997-source-geometry.json').read_text())
    model = json.loads((ROOT/'guard'/'vehicle-model-check.json').read_text())['model_bounds_base_link']
    train, ntrain = load_left('empty-confirmed.npz')
    test, ntest = load_left('repeat.npz')
    config = copy.deepcopy(original)
    edge = model['y'][1]
    config['bands']['left'][2:4] = [edge, round(edge + .05, 5)]
    region = RawBandGeometry(config).regions[0]
    clusters = fit_left(train, ntrain, region)
    config['boxes'] = [c['bounds'] for c in clusters] + [b for b in original['boxes'] if b[3] < 0]
    config['box_labels'] = ['左侧近地', '左前上方', '右后', '右前']
    assert len(clusters) == 2
    config['provenance'] = dict(source_vehicle='021 left / APS997 right', target_vehicle='021',
        validation_status='LEFT_EMPTY_REPLAY_ONLY', validation_label='左侧按 021 空场定位，右侧沿用 APS997；仅旁路',
        control_enabled=False)
    write_json(HERE/'left-body-edge.json', config)
    regions = [dict(name=r.name, low=r.low.tolist(), high=r.high.tolist(),
                    crops=[[lo.tolist(), hi.tolist()] for lo, hi in r.crops])
               for r in RawBandGeometry(config).regions]
    write_json(HERE/'preview-regions.json', dict(epsilon=BAND_EPS, regions=regions, config=config))
    with np.load(HERE/'current-scans.npz') as fresh:
        samples = [('training', train, ntrain), ('holdout', test, ntest),
                   ('fresh', fresh['left'], fresh['left_n'])]
        result = {k: {kind: replay(a, n, cfg) for kind, cfg in [('before', original), ('after', config)]}
                  for k, a, n in samples}
        result['fresh_all_sources'] = {
            sensor: {side: replay(fresh[sensor], fresh[sensor+'_n'], config, side)
                     for side in ['left', 'right']} for sensor in ['top', 'front', 'left', 'right']}
    write_json(HERE/'left-replay.json', dict(model=model, clusters=clusters, samples=result))
