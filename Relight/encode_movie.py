"""Encode an online capture at its original display cadence without interpolation."""
import json
import subprocess
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

out=Path(__file__).resolve().parent/'out/movie'
frames=out/'frames'
rows=json.loads((frames/'timeline.json').read_text())
stamps={r['seq']:r['stamp'] for r in map(json.loads,(out/'scan/stream.jsonl').read_text().splitlines())}
assert all(stamps[r['seq']]==r['stamp'] for r in rows)
times=np.array([r['now'] for r in rows])
times-=times[0]
assert np.all(np.diff(times)>0)
fps=30
indices=np.searchsorted(times,np.arange(0,times[-1]+1000/fps,1000/fps),side='right')-1
print(len(rows),'renders',len(indices),'video frames',times[-1]/1000,'s',(len(rows)-1)*1000/times[-1],'fps')
header=Image.new('RGB',(1280,60),'#10191f')
draw=ImageDraw.Draw(header)
title=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',22)
small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
for x,label,note,color in [(0,'原始画面','TUM RGB-D  /  freiburg1_room','#c5d7ea'),
                           (640,'实时换装','砖墙  /  木地板  /  涂料顶','#60e5c0')]:
    draw.ellipse((x+21,25,x+31,35),fill=color)
    draw.text((x+44,28),label,font=title,fill='white',anchor='lm')
    draw.text((x+618,29),note,font=small,fill=color,anchor='rm')
canvas=np.empty((540,1280,3),np.uint8)
canvas[:60]=np.asarray(header)[:,:,::-1]
options=['-c:v','libx264','-crf','16','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart']
cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x540','-r',str(fps),'-i','pipe:0',
     '-map','0:v',*options,str(out/'compare.mp4'),'-map','0:v','-vf','crop=640:480:640:60',*options,str(out/'remat.mp4')]
last=-1
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
    for i in indices:
        if i!=last:
            for x,mode in [(0,'c'),(640,'remat')]:
                src=frames/f"{rows[i]['seq']}-{mode}.jpg"
                canvas[60:,x:x+640]=cv2.imdecode(np.fromfile(src,np.uint8),1)
            last=i
        enc.stdin.write(canvas.tobytes())
    enc.stdin.close()
    if enc.wait():raise RuntimeError('Encoding failed')
