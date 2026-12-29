"""Refine box extents using repeat support across two stationary captures."""
import copy
import json
from pathlib import Path

import numpy as np
from refine import HERE, RawBandGeometry, BAND_EPS, fit_side, write_json

def build():
    config=json.loads((HERE.parent/'left-body-edge.json').read_text())
    geometry=RawBandGeometry(config)
    config['boxes']=[]
    config['box_labels']=[]
    groups={}
    with np.load(HERE/'empty-fit.npz') as a, np.load(HERE/'empty-holdout.npz') as b:
        for region in geometry.regions:
            side=region.name
            joined={key:np.concatenate((a[key],b[key])) for key in (side,side+'_n')}
            assert a[side+'_stamps'][-1]<b[side+'_stamps'][0]
            clusters=fit_side(joined,side,region,split=len(a[side+'_n']))
            groups[side]=clusters
            for cluster in clusters:
                box=cluster['bounds']
                config['boxes'].append(box)
                x0,x1,y0,y1,z0,z1=box
                name=('左' if side=='left' else '右')+('侧近地' if z1<.04 else '侧上方')
                config['box_labels'].append(f'{name} X{(x0+x1)*50:.0f} Y{(y0+y1)*50:.1f}cm')
    config['provenance']=dict(source_vehicle='021',target_vehicle='021',validation_status='STATIONARY_PREVIEW_ONLY',
        validation_label='021 两段独立静止空场标定，实物检出待验证',control_enabled=False)
    frozen=HERE/'two-captures'
    frozen.mkdir(exist_ok=True)
    write_json(frozen/'refined-boxes.json',config)
    write_json(frozen/'fit-support.json',groups)
    regions=[dict(name=r.name,low=r.low.tolist(),high=r.high.tolist(),crops=[[lo.tolist(),hi.tolist()] for lo,hi in r.crops])
             for r in RawBandGeometry(config).regions]
    write_json(frozen/'preview-regions.json',dict(epsilon=BAND_EPS,config=config,regions=regions))
if __name__=='__main__':build()
