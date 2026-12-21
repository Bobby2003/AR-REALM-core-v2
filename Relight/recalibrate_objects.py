"""Estimate anchors causally from a registered RGB-D clip or recorded stream packets."""
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
from objects_rt import ObjectTracker, KINDS
from stream_room import Structure


def read_packet(path):
    data=path.read_bytes()
    h=4+int.from_bytes(data[:4],'little')
    f=json.loads(data[4:h])
    w,height=f['intr'][4:]
    raw=np.frombuffer(data,'<u2',w*height*2,offset=h).reshape(height,w,2)
    jpeg=data[h+w*height*4:len(data)-f.get('objectBytes',0)]
    rgb=cv2.imdecode(np.frombuffer(jpeg,'B'),1)
    if rgb is None:
        raise ValueError('Invalid JPEG in '+str(path))
    return (f['seq'],cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB),raw[:,:,0].copy(),
            np.array(f['T'],'f'),f['intr'],f['good'],f.get('reset',False))


def observations(clip,start,step):
    if clip.is_dir():
        # Never silently use a single final packet as a calibrated sequence.
        packets={}
        log=clip/'stream.jsonl'
        stamps=None
        if log.is_file():
            stamps={r['seq']:r['stamp'] for r in map(json.loads,log.read_text().splitlines())}
        for path in clip.glob('*.rgbd'):
            if stamps is not None:
                with path.open('rb') as file:
                    header=json.loads(file.read(int.from_bytes(file.read(4),'little')))
                if stamps.get(header['seq'])!=header['stamp']:
                    continue
            frame=read_packet(path)
            packets[frame[0]]=path
        if len(packets)<2:
            raise ValueError('Need two or more .rgbd packets for recalibration. '
                             'Use --clip <source.npz> or record with LS_EVIDENCE=1.')
        for seq in sorted(packets)[start::step]:
            yield read_packet(packets[seq])
    else:
        with np.load(clip,allow_pickle=False) as f:
            rgb,d,T,K=f['rgb'],f['depth' if 'depth' in f else 'depth_mm'],f['poses'],f['K'].ravel()
            if len(K)!=4 or d.shape!=rgb.shape[:3] or T.shape!=(len(rgb),4,4):
                raise ValueError('Expected aligned rgb, depth (mm), poses (N,4,4), K (fx,fy,cx,cy)')
            intr=[*K.astype(float).tolist(),rgb.shape[2],rgb.shape[1]]
            idx=next((f[k] for k in ('idx','frame_ids') if k in f),np.arange(1,len(rgb)+1))
            for i in range(start,len(rgb),step):
                yield int(idx[i]),rgb[i],d[i],T[i],intr,True,False


def diagnostic(rgb,mask,info):
    colours=np.uint8([[0,0,0],[55,205,158],[215,146,72],[85,164,246],[255,97,124]])
    out=rgb.copy()
    m=cv2.resize(mask,rgb.shape[1::-1],interpolation=cv2.INTER_NEAREST)
    blend=cv2.addWeighted(rgb,.54,colours[m],.46,0)
    out[m>0]=blend[m>0]
    for k,a in info['anchors'].items():
        x,y,r,b=a['box']
        color=tuple(map(int,colours[KINDS.index(k)+1]))
        cv2.rectangle(out,(x,y),(r,b),color,2)
        cv2.putText(out,k+' %.2f'%a['confidence'],(x,max(18,y-5)),0,.52,color,2,cv2.LINE_AA)
    return cv2.cvtColor(out,cv2.COLOR_RGB2BGR)


def run(clip,out,start=0,step=1):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'calibration.json').exists():
        raise FileExistsError('Choose a fresh --out directory')
    intr=None
    by_kind={k:[] for k in KINDS}
    best={}
    seen=[]
    t=time.perf_counter()
    with (out/'observations.jsonl').open('w',encoding='utf-8') as log:
        for seq,rgb,depth,T,K,good,reset in observations(clip,start,step):
            if intr!=K:
                tracker=ObjectTracker(K)
                if intr is None:
                    model=Structure(K)
                intr=K
                reset=True
            _,ids=model.predict(rgb,full=True)
            info,mask=tracker.update(rgb,depth,T,ids,seq,good,reset)
            seen.append(seq)
            log.write(json.dumps(dict(seq=seq,intr=K,T=T.tolist(),**info),allow_nan=False)+'\n')
            for k,a in info['anchors'].items():
                by_kind[k].append(seq)
                score=a['confidence']*np.count_nonzero(mask==KINDS.index(k)+1)
                if k not in best or best[k][0]<score:
                    best[k]=(score,seq,a,diagnostic(rgb,mask,info),info['generation'])
    if not seen:
        raise ValueError('Empty input or start past end of clip')
    summary=dict(source=str(clip),frames=len(seen),first=seen[0],last=seen[-1],
                 seconds=round(time.perf_counter()-t,2),intr=intr,latest=info,objects={},
                 planes={},units='metres',pose='camera_to_world')
    if info['floor'] is not None:
        summary['planes']['floor']=[*info['up'],-float(np.dot(info['up'],info['floor']))]
    lines=['# 物体自动标定诊断','',f'处理 {len(seen)} 帧，范围 {seen[0]}–{seen[-1]}。仅统计检测可用性，未评价准确率。','']
    for k,ids in by_kind.items():
        row=dict(observed=ids,count=len(ids),status='observed' if ids else 'not_detected')
        if k in best:
            _,seq,a,im,gen=best[k]
            row.update(example=a,frame=seq,generation=gen)
            if k in ('desk','window'):
                normal=a['up'] if k=='desk' else np.cross(a['right'],a['up']).tolist()
                row['plane']=[*normal,-float(np.dot(normal,a['center']))]
            cv2.imencode('.jpg',im,[1,94])[1].tofile(out/(k+'.jpg'))
            lines.append(f'- [{k}](./{k}.jpg) 有效 {len(ids)} 帧，示例 {seq}')
        else:
            lines.append(f'- {k} 未检测到')
        summary['objects'][k]=row
    (out/'calibration.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(out,len(seen),{k:len(v) for k,v in by_kind.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clip',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path('Relight/out/objects_rt')/time.strftime('%Y%m%d_%H%M%S'))
    parser.add_argument('--start',type=int,default=0,help='Zero-based starting offset')
    parser.add_argument('--step',type=int,default=1)
    args=parser.parse_args()
    if args.step<1 or args.start<0:
        parser.error('Require positive step and nonnegative start')
    run(args.clip,args.out,args.start,args.step)
