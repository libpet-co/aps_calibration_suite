"""Fit background boxes solely to the real ROS self-cropped output on 021."""
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
sys.path.insert(0,str(HERE.parent/'refinement'))
from refine import RawBandGeometry, fit_side, write_json

def build():
    snapshot=json.loads((HERE/'ros-self-bounds.json').read_text())
    assert len(snapshot)==4 and all(b['negative'] and b['frame']=='base_link' and
        b['min']==snapshot[0]['min'] and b['max']==snapshot[0]['max'] for b in snapshot)
    config=json.loads((HERE.parent/'left-body-edge.json').read_text())
    left=snapshot[0]['max'][1];right=snapshot[0]['min'][1]
    config['bands']['left'][2:4]=[left,round(left+.05,6)]
    config['bands']['right'][2:4]=[round(right-.05,6),right]
    config['boxes']=[];config['box_labels']=[]
    geometry=RawBandGeometry(config)
    support={}
    with np.load(HERE/'training.npz') as first,np.load(HERE/'training-repeat.npz') as second:
        for region in geometry.regions:
            side=region.name
            assert first[side+'_stamps'][-1]<second[side+'_stamps'][0]
            data={k:np.concatenate([first[k],second[k]]) for k in (side,side+'_n')}
            clusters=fit_side(data,side,region,split=len(first[side+'_n']),separated_lines=True)
            support[side]=clusters
            for item in clusters:
                bounds=item['bounds']
                x0,x1,y0,y1,z0,z1=bounds
                pos='近地' if z1<.04 else '上方'
                side_name='左' if side=='left' else '右'
                config['boxes'].append(bounds)
                config['box_labels'].append(f'{side_name}{pos} X{(x0+x1)*50:.0f} Y{(y0+y1)*50:.1f}cm')
    config['provenance']=dict(source_vehicle='021',target_vehicle='021',input_stage='self_cropped',
        validation_status='STATIONARY_ONLY',validation_label='021 ROS 自车剔除后 · 已采静止空场',
        control_enabled=False)
    write_json(ROOT/'guard/self_band_geometry.json',config)
    write_json(HERE/'fit-support.json',support)
if __name__=='__main__':build()
