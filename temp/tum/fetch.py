import os, sys, time, threading, queue, urllib.request
base = 'https://hf-mirror.com/datasets/voviktyl/TUM_RGBD-SLAM/resolve/main/rgbd_dataset_freiburg1_room/'
dst = r'temp/tum/hf/rgbd_dataset_freiburg1_room/'
names = []
for fn in ('rgb.txt', 'depth.txt'):
    for l in open(dst + fn, encoding='utf8'):
        l = l.strip()
        if not l or l.startswith('#'): continue
        names.append(l.split()[1])
todo = []
for n in names:
    p = os.path.join(dst, n.replace('/', os.sep))
    if not (os.path.exists(p) and os.path.getsize(p) > 1000):
        todo.append(n)
print('todo', len(todo), flush=True)
q = queue.Queue()
for n in todo: q.put(n)
done = [0]; lock = threading.Lock(); t0 = time.time()
def worker():
    while True:
        try: n = q.get_nowait()
        except queue.Empty: return
        p = os.path.join(dst, n.replace('/', os.sep)); os.makedirs(os.path.dirname(p), exist_ok=True)
        for attempt in range(6):
            try:
                req = urllib.request.Request(base + n, headers={'User-Agent': 'Mozilla/5.0', 'Range': 'bytes=0-'})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                if len(data) < 1000: raise IOError('short %d' % len(data))
                tmp = p + '.part'; open(tmp, 'wb').write(data); os.replace(tmp, p)
                with lock:
                    done[0] += 1
                    if done[0] % 25 == 0:
                        el = time.time() - t0
                        print('done %d/%d  %.1f files/s  %.1f MB in %.0fs' % (done[0], len(todo), done[0] / el, done[0] * 0.2 / el, el), flush=True)
                break
            except Exception as e:
                time.sleep(2 + 3 * attempt)
        q.task_done()
ths = [threading.Thread(target=worker, daemon=True) for _ in range(10)]
for t in ths: t.start()
for t in ths: t.join()
print('ALL DONE %d in %.0fs' % (done[0], time.time() - t0), flush=True)
