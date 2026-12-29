"""Freeze small background boxes from repeated stationary returns and evaluate them."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
from fit_left import RawBandGeometry, BAND_EPS, rows, write_json
sys.path.insert(0, str(ROOT/'guard'))
from classify_points import classify_points

def fit_side(scans, side, region, split=None, separated_lines=False):
    points = scans[side]
    frame = np.repeat(np.arange(len(scans[side+'_n'])), scans[side+'_n'])
    inside = rows(points[:,:3].astype(float), region)
    kept = []
    for ring in np.unique(points[inside,3]):
        take = inside & (points[:,3] == ring)
        hits = points[take,:3].astype(float)
        unique, inverse = np.unique(hits, axis=0, return_inverse=True)
        pairs = cKDTree(unique).query_pairs(.016,output_type='ndarray')
        graph = coo_matrix((np.ones(len(pairs)),pairs.T), shape=(len(unique),len(unique)))
        _,labels = connected_components(graph,directed=False)
        for label in np.unique(labels):
            mask = labels[inverse] == label
            frames = np.unique(frame[take][mask])
            if split is None:
                blocks = np.histogram(frames,bins=[0,100,200,300])[0]
                if np.min(blocks)<3: continue
            else:
                edges=np.r_[np.linspace(0,split,4),np.linspace(split,len(scans[side+'_n']),4)[1:]]
                blocks=np.histogram(frames,bins=edges)[0]
                if blocks[:3].sum()<3 or blocks[3:].sum()<6 or (blocks>=2).sum()<4:
                    continue
            group = hits[mask]
            kept.append(dict(ring=int(ring),blocks=blocks.tolist(),n=len(group),
                             lo=group.min(0),hi=group.max(0)))
    # Adjacent right-rear scan lines cover one below-origin patch. Keep the
    # isolated lower-support forward extension in its own short rectangle.
    boxes = []
    rear_groups = {}
    for k in kept:
        if not separated_lines and side=='right' and k['hi'][0]<0 and k['hi'][2]<0:
            rear_groups.setdefault(k['lo'][0]<-.21,[]).append(k)
        else: boxes.append([k])
    boxes.extend(rear_groups.values())
    results=[]
    for group in boxes:
        lo=np.min([k['lo'] for k in group],axis=0)
        hi=np.max([k['hi'] for k in group],axis=0)
        # One millimetre on each face, plus outward quantisation to 1 mm.
        low=np.maximum(np.floor(lo*1000-1)/1000,region.low)
        high=np.minimum(np.ceil(hi*1000+1)/1000,region.high)
        results.append(dict(bounds=np.column_stack([low,high]).ravel().tolist(),
                            support=[{k:v for k,v in item.items() if k in ('ring','blocks','n')} for item in group]))
    return sorted(results,key=lambda a:(a['bounds'][4]>.04,a['bounds'][0]))

def build():
    config=json.loads((HERE.parent/'left-body-edge.json').read_text())
    geom=RawBandGeometry(config)
    fitted={}
    labels=[]
    with np.load(HERE/'empty-fit.npz') as data:
        assert all(len(data[s+'_n'])==300 for s in ('top','front','left','right'))
        for region in geom.regions:
            side=region.name
            fitted[side]=fit_side(data,side,region)
            for b in fitted[side]:
                x0,x1,y0,y1,z0,z1=b['bounds']
                name=('左' if side=='left' else '右')+('侧近地' if z1<.04 else '侧上方')
                labels.append(f'{name} X{(x0+x1)*50:.0f} Y{(y0+y1)*50:.1f}cm')
    config['boxes']=[item['bounds'] for side in ('left','right') for item in fitted[side]]
    config['box_labels']=labels
    config['provenance']=dict(source_vehicle='021',target_vehicle='021',validation_status='STATIONARY_PREVIEW_ONLY',
        validation_label='021 静止空场局部黄框，实物检出待验证',control_enabled=False)
    write_json(HERE/'refined-boxes.json',config)
    write_json(HERE/'fit-support.json',fitted)
    regions=[dict(name=r.name,low=r.low.tolist(),high=r.high.tolist(),
                  crops=[[lo.tolist(),hi.tolist()] for lo,hi in r.crops]) for r in RawBandGeometry(config).regions]
    write_json(HERE/'preview-regions.json',dict(epsilon=BAND_EPS,config=config,regions=regions))

def cube_union_volume(crops):
    if not crops:return 0.
    axes=[np.unique([v[i] for pair in crops for v in pair]) for i in range(3)]
    mids=[(a[:-1]+a[1:])*.5 for a in axes]
    grid=np.stack(np.meshgrid(*mids,indexing='ij'),axis=-1)
    volume=np.einsum('i,j,k->ijk',*[np.diff(a) for a in axes])
    inside=np.zeros(volume.shape,bool)
    for lo,hi in crops:inside|=((grid>=lo)&(grid<hi)).all(3)
    return float(volume[inside].sum()*1e6)

def compare(path):
    configs={name:RawBandGeometry(json.loads(p.read_text())) for name,p in
             [('deployed',ROOT/'guard/raw_band_geometry.json'),('previous',HERE.parent/'left-body-edge.json'),
              ('refined',HERE/'refined-boxes.json')]}
    output={}
    with np.load(path) as data:
        for sensor in ('top','front','left','right'):
            counts=data[sensor+'_n']
            frames=np.repeat(np.arange(len(counts)),counts)
            xyz=data[sensor][:,:3]
            out={}
            for name,geometry in configs.items():
                hits,_,_=classify_points(geometry,xyz)
                n=np.bincount(frames[hits],minlength=len(counts))
                out[name]=dict(points=int(n.sum()),hit_frames=int((n>0).sum()),max=int(n.max()),median=float(np.median(n)))
            output[sensor]=out
        output['recording']=dict(scans_per_sensor=len(data['left_n']),stationary_velocity_samples=len(data['motion']),
             max_abs_velocity=float(np.abs(data['motion'][:,1:]).max()),
             duration_s=float(np.ptp(data['left_stamps'])),
             max_scan_gap_s=max(float(np.diff(data[s+'_stamps']).max()) for s in ('top','front','left','right')))
    output['ignored_volume_cm3']={k:{r.name:cube_union_volume(r.crops) for r in g.regions} for k,g in configs.items()}
    return output

if __name__=='__main__':
    if sys.argv[1]=='fit':build()
    else:
        path=HERE/sys.argv[1]
        result=compare(path)
        write_json(path.with_suffix('.json'),result)
        print(json.dumps(result,ensure_ascii=False))
