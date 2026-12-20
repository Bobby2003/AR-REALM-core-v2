"""Compare matched camera poses over the live HTTP path, separate from the training code."""
import http.client
import json
from pathlib import Path
import cv2
import numpy as np

root = Path(__file__).resolve().parent
out = root / "out" / "lighting"
out.mkdir(exist_ok=True)
test = np.load(root.parent / "temp/tum/splat/test_cache.npz")
client = http.client.HTTPConnection("127.0.0.1",8792,timeout=30)
rows = []
views_by_frame = {}
for frame, pose, reference in zip(test["idx"], test["poses"],test["rgb"]):
    if frame not in [0,70,160,300,400,464,560,680,760,880,1020,1104,1200,1300]:
        continue
    views_by_frame[str(frame)] = pose.tolist()
    cv2.imencode('.jpg',reference[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,96])[1].tofile(out/f'camera_{frame}.jpg')
    views = []
    for query in ["", "&lighting=r&power=0", "&lighting=r", "&lighting=remat"]:
        client.request("GET","/render?detail=1&fmt=png&pose="+",".join(map(str,pose.flat))+query)
        response = client.getresponse()
        blob = response.read()
        if response.status != 200:
            raise RuntimeError(blob[:200])
        image = cv2.imdecode(np.frombuffer(blob,np.uint8),1)
        assert image.shape == (960,1280,3)
        views.append(image)
    for i, label in [(1,'window'),(3,'material')]:
        diff = cv2.absdiff(views[i],views[2]).mean(2)
        print(int(frame), label, round(float((diff>10).mean()*100),2), flush=True)
    row = np.hstack([cv2.resize(x,(320,240),interpolation=cv2.INTER_AREA) for x in views])
    cv2.putText(row,str(frame),(12,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,230,255),2)
    rows.append(row)
    cv2.imencode('.jpg',views[3],[cv2.IMWRITE_JPEG_QUALITY,96])[1].tofile(out/f'{frame}.jpg')
client.close()
(out/'poses.json').write_text(json.dumps(views_by_frame))
cv2.imencode('.jpg',np.vstack(rows))[1].tofile(out/'comparison.jpg')
