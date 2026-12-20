"""Summarize only the current run. Browser latency ends at the animation callback."""
import json
from pathlib import Path
import numpy as np
import cv2

root=Path(__file__).resolve().parent
scan=root/'scan'
out=root/'out/stream'
rows=[json.loads(line) for line in (scan/'stream.jsonl').read_text().splitlines()]
stats={r['seq']:r for r in rows}
if 'Traceback (most recent call last)' in (scan/'session.log').read_text(errors='replace'):
    raise RuntimeError('The scan log contains an exception. Reject this run before scoring.')
times=json.loads((out/'times.json').read_text())
times=[t for t in times if t[0] in stats and t[1]==stats[t[0]]['stamp']]
meta=json.loads((scan/'meta.json').read_text())
def dist(x):
    return np.round(np.percentile(x,[50,95]),2).tolist()
result=dict(mesh=meta.get('repair'),frames=meta['frames'],packets=len(rows),
            publish_ms_p50_p95=dist([r['ms'] for r in rows]),
            stream_fps=(len(rows)-1)*1000/(rows[-1]['stamp']-rows[0]['stamp']),
            browser_samples=len(times))
# Check the exported mesh independently of the patcher's planned edge count.
buf=(scan/'mesh.bin').read_bytes()
assert buf[:4]==b'RLM3'
vertices,faces=map(int,np.frombuffer(buf,'<u4',2,4))
assert (vertices,faces)==(meta['verts'],meta['faces'])
tri=np.frombuffer(buf,'<u4',3*faces,12+15*vertices).reshape(-1,3)
assert tri.max()<vertices
edges=np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]).astype(np.int64)
keys=edges.min(1)*vertices+edges.max(1)
_,counts=np.unique(keys,return_counts=True)
result['topology']={'vertices':vertices,'faces':faces,'open_edges':int((counts==1).sum()),
                    'nonmanifold_edges':int((counts>2).sum())}
if len(times)>2:
    result.update(browser_span=[times[0][0],times[-1][0]],
                  browser_fps=(len(times)-1)*1000/(times[-1][2]-times[0][2]),
                  browser_ms_p50_p95=dist([t[2]-t[1] for t in times]))
samples=[]
for n in stats:
    record=out/f'{n}.json'
    if not record.exists() or json.loads(record.read_text())['stamp']!=stats[n]['stamp']:continue
    def img(mode):
        return cv2.imdecode(np.fromfile(out/f'{n}-{mode}.jpg',np.uint8),1).astype('f')
    def change(m):
        return round(float(np.mean(abs(img('remat')-img(m)).mean(2)>10)),4)
    region=img('mask').max(2)>130
    delta=abs(img('remat')-img('off')).mean(2)
    response=round(float(np.mean(delta[region]>10)),4) if region.any() else None
    samples.append(dict(frame=n,online=json.loads(record.read_text()).get('online',False),
                        mask=stats[n]['coverage'],material=change('r'),light=change('off'),
                        material_light_response=response))
result['views']=samples
(out/'metrics.json').write_text(json.dumps(result,indent=2))
print(result)
