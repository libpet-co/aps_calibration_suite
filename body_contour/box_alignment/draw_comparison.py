"""Compare box placement against the same left-side held-out point cloud."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

here = Path(__file__).resolve().parent
root = here.parent
old = json.loads((root/'guard/APS997-source-geometry.json').read_text())
new = json.loads((here/'left-body-edge.json').read_text())
model = json.loads((root/'guard/vehicle-model-check.json').read_text())['model_bounds_base_link']
pts = np.load(root/'body-surface/repeat.npz')['xyz_channel_intensity'][:, :3]
pts = pts[(pts[:, 0] >= -.32) & (pts[:, 0] <= .62) & (pts[:, 1] >= .318)
          & (pts[:, 1] <= .391) & (pts[:, 2] >= -.021) & (pts[:, 2] <= .333)] * 100
colors = dict(green='#0c8260', yellow='#aa6902', body='#364f6b', self='#aa5572')
plt.rcParams.update({'font.sans-serif':['Noto Sans CJK JP','DejaVu Sans'], 'axes.unicode_minus':False})
fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), sharex=True, sharey='row')
def rectangle(ax, bounds, axis, color, fill):
    x0,x1 = bounds[:2]
    y0,y1 = bounds[axis*2:axis*2+2]
    patch = Rectangle((100*x0,100*y0),100*(x1-x0),100*(y1-y0), facecolor=matplotlib.colors.to_rgba(color,fill),edgecolor=color,lw=1.6,zorder=4)
    ax.add_patch(patch)
for column,cfg in enumerate((old,new)):
    band = np.array(cfg['bands']['left'])
    for row,axis in enumerate((1,2)):
        ax = axes[row,column]
        ax.grid(alpha=.2)
        ax.scatter(pts[:,0],pts[:,axis],color='#718291',s=5,linewidths=0,alpha=.45,rasterized=True)
        rectangle(ax, band, axis, colors['green'], .045)
        for box in cfg['boxes']:
            if box[2] > 0:
                limits = np.array(box)
                limits[::2] = np.maximum(limits[::2], band[::2])
                limits[1::2] = np.minimum(limits[1::2], band[1::2])
                rectangle(ax, limits, axis, colors['yellow'], .18)
        if axis == 1:
            ax.axhline(model['y'][1]*100,color=colors['body'],lw=1.7,ls='--')
            ax.axhline(35,color=colors['self'],lw=1.2,ls=':')
            ax.set_ylim(31.5,39.2)
        else:
            ax.set_ylim(-3.3,35)
            ax.axhline(0,color=colors['body'],lw=1.2,ls='--')
            ax.set_xlabel('X 向车头（cm）')
        ax.set_xlim(-32,62)
axes[0,0].set_title('原 APS997 框位')
axes[0,1].set_title('021 左侧候选框位')
axes[0,0].set_ylabel('俯视 · Y 向左（cm）')
axes[1,0].set_ylabel('侧视 · Z 向上（cm）')
legend = [Line2D([],[],color=colors[k],ls=l,label=s) for k,l,s in [('body','--','021 车体模型边界'),('self',':','ROS 自车剔除框外缘'),('green','-','保护带'),('yellow','-','黄框在绿框内的有效范围')]]
fig.legend(handles=legend,loc='lower center',ncol=4,frameon=False)
fig.suptitle('021 左侧框位对照　｜　同一批 24 帧空场回波',fontsize=16)
fig.tight_layout(rect=(0,.07,1,.95))
fig.savefig(here/'left-comparison.png',dpi=155)
