"""Archive timestamp-matched online evidence once a scan has stopped."""
import argparse
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from stream_temporal import evaluate


def archive(name):
    root=Path(__file__).resolve().parent
    out=root/'out/stream'
    scan=root/'scan'
    if not name.isascii() or not name.isalnum():
        raise ValueError('Use an alphanumeric run name')
    dest=out/name
    if dest.exists():
        raise FileExistsError(dest)
    rows=[json.loads(line) for line in (scan/'stream.jsonl').read_text().splitlines()]
    stamps={row['seq']:row['stamp'] for row in rows}
    stats=json.loads((out/'metrics.json').read_text())
    if len(rows)!=stats['packets'] or not stats['views']:
        raise ValueError('Run stream_metrics.py on the completed scan first')
    times=json.loads((out/'times.json').read_text())
    if sum(stamps.get(seq)==stamp for seq,stamp,_ in times)!=stats['browser_samples']:
        raise ValueError('Browser timestamps do not match the current scan')
    files=[scan/'stream.jsonl',scan/'session.log',scan/'meta.json',out/'metrics.json',out/'times.json']
    for view in stats['views']:
        n=view['frame']
        metadata=out/f'{n}.json'
        info=json.loads(metadata.read_text())
        if not info.get('online') or info['stamp']!=stamps[n] or info['seq']!=n:
            raise ValueError(f'Missing live evidence for frame {n}')
        files.append(metadata)
        files.extend(out/f'{n}-{mode}.jpg' for mode in ('c','t','v','r','remat','mask','off'))
    with TemporaryDirectory(dir=out) as work:
        stage=Path(work)/name
        stage.mkdir()
        for file in files:
            copy2(file,stage)
        (stage/'temporal.json').write_text(json.dumps(evaluate(stage),indent=2))
        stage.rename(dest)
    copy2(dest/'temporal.json',out)
    print(dest,len(stats['views']),'synchronized sets')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    archive(parser.parse_args().name)
