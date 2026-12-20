"""Compare nearby online samples after aligning by RGB flow, without scoring realism."""
import json
from pathlib import Path
import cv2
import numpy as np


def evaluate(folder):
    stats=json.loads((folder/'metrics.json').read_text())
    frames=[v['frame'] for v in stats['views'] if v['online']]
    def read(n,mode):
        return cv2.imdecode(np.fromfile(folder/f'{n}-{mode}.jpg',np.uint8),1)
    pairs=[]
    flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for a,b in zip(frames,frames[1:]):
        if not 0<b-a<=10:
            continue
        src,dst=[cv2.cvtColor(read(n,'c'),cv2.COLOR_BGR2GRAY) for n in (a,b)]
        y,x=np.indices(src.shape,dtype='f')
        warp=flow.calc(src,dst,None)
        u,v=x+warp[:,:,0],y+warp[:,:,1]
        def align(img):
            return cv2.remap(img,u,v,cv2.INTER_LINEAR)
        valid=(u>=1)&(u<src.shape[1]-2)&(v>=1)&(v<src.shape[0]-2)
        valid&=np.linalg.norm(warp+align(flow.calc(dst,src,None)),axis=2)<1.
        valid&=cv2.absdiff(src,align(dst))<12
        ma=read(a,'mask').max(2)>130
        mb=align(read(b,'mask')).max(2)>130
        support=valid&(ma|mb)
        row=dict(frames=[a,b],pixels=int(support.sum()))
        if support.any():
            row['mask_iou']=round(float((ma&mb)[support].mean()),4)
            for mode in ['c','v','r','remat']:
                err=cv2.absdiff(read(a,mode),align(read(b,mode))).mean(2)
                row[mode]=np.percentile(err[support],[50,95]).round(2).tolist()
        pairs.append(row)
    return pairs


if __name__=='__main__':
    out=Path(__file__).resolve().parent/'out/stream'
    pairs=evaluate(out)
    (out/'temporal.json').write_text(json.dumps(pairs,indent=2))
    print(pairs)
