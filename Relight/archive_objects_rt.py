"""Check synchronized live browser evidence and save a non-overwriting local archive."""
from pathlib import Path
import json
import sys
import shutil
import numpy as np
import cv2

root=Path(__file__).resolve().parent/'out/objects_rt'


def archive(name):
    if not name.isalnum():
        raise ValueError('Archive name must be alphanumeric')
    scan=root/'scan'
    browser=root/'browser'
    rows=[json.loads(x) for x in (scan/'stream.jsonl').read_text().splitlines()]
    stamps={r['seq']:r['stamp'] for r in rows}
    times=[t for t in json.loads((browser/'times.json').read_text()) if t[1]==stamps.get(t[0])]
    if not times or times[-1][0]!=rows[-1]['seq'] or len(times)<2:
        raise ValueError('Record a full synchronized browser run before archiving')
    if 'Traceback' in (root/'errors.log').read_text(errors='replace'):
        raise RuntimeError('Python error during scan')
    dest=root/name
    dest.mkdir()
    for path in [scan/'stream.jsonl',browser/'times.json',root/'replay.log',root/'errors.log']:
        shutil.copy2(path,dest)
    stats={'packets':len(rows),'browser_frames':len(times),'range':[times[0][0],times[-1][0]],
           'fps':round(1000*(len(times)-1)/(times[-1][2]-times[0][2]),2),
           'ms_p50_p95':np.percentile([t[2]-t[1] for t in times],[50,95]).round(2).tolist(),
           'detections':{},'captures':[],'verified':{},'ui':[]}
    for kind in ['desk','chair','window','cup']:
        stats['detections'][kind]=sum(kind in r['objects']['anchors'] for r in rows)
    for row in rows:
        n=row['seq']
        file=browser/f'{n}.json'
        if not file.exists():
            continue
        entry=json.loads(file.read_text())
        if entry.get('stamp')!=row['stamp'] or entry['objects']!=row['objects']:
            continue
        if entry['err']:
            raise RuntimeError('WebGL error at '+str(n))
        shutil.copy2(file,dest)
        paths=[browser/f'{n}-{key}.jpg' for key in entry['images']]
        for p in paths:
            shutil.copy2(p,dest)
        if 'off' in entry['images']:
            def decode(k):
                return cv2.imdecode(np.fromfile(dest/f'{n}-{k}.jpg','B'),1)
            for k in ('top','table','seat','fabric','blind','rim','mug'):
                if k not in entry['images']:
                    continue
                first=decode(k)
                def changes(other):
                    return int(np.count_nonzero(cv2.absdiff(first,decode(other)).mean(2)>10))
                active=changes('off')
                alternative=changes(k+'2')
                if active>30 and alternative>30:
                    stats['verified'][k]=dict(seq=n,vs_off=active,vs_alternative=alternative)
        stats['captures'].append(n)
    if not stats['captures']:
        raise ValueError('No synchronized screenshots')
    for ui in browser.glob('ui-*.png'):
        if ui.stat().st_mtime*1000<rows[0]['stamp']:
            continue
        shutil.copy2(ui,dest)
        stats['ui'].append(ui.name)
    (dest/'metrics.json').write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__=='__main__':
    archive(sys.argv[1])
