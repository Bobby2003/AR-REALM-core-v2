"""Run the existing scan pipeline in a child process so a camera SDK crash can fall back to TUM."""
from pathlib import Path
import subprocess
import os
import sys
import time

HERE = Path(__file__).resolve().parent
SCAN = HERE / 'scan'


def run():
    os.environ['LS_STREAM']='1'
    if 'LS_GRID' not in os.environ and 'LS_GORIGIN' not in os.environ:
        os.environ.update(LS_GRID='384,160,448',LS_GORIGIN='-6,-2.5,-7')
    os.environ.setdefault('LS_REPLAY_SLEEP', '0.03333333')
    SCAN.mkdir(exist_ok=True)
    command = [sys.executable, '-u', str(HERE/'live_scan.py'), '--out', str(SCAN)]
    with (SCAN/'session.log').open('w', encoding='utf-8') as log:
        try:
            probe = subprocess.run([sys.executable, '-c',
                'import pyorbbecsdk as ob; raise SystemExit(int(ob.Context().query_devices().get_count()==0))'],
                stdout=log, stderr=log,timeout=12)
            available=probe.returncode==0
        except subprocess.TimeoutExpired:
            available=False
        if available:
            started = time.time()
            with subprocess.Popen(command + ['--seconds','600'], stdout=log, stderr=log) as camera:
                while camera.poll() is None:
                    image = SCAN/'color.jpg'
                    latest = max(started, image.stat().st_mtime) if image.exists() else started
                    if time.time()-latest > 20:
                        camera.terminate()
                        break
                    time.sleep(1)
                if camera.wait() == 0 and time.time()-started > 595:
                    return 0
        print('Camera unavailable. Replaying TUM RGB-D.', file=log, flush=True)
        source = HERE.parent/'temp/tum/fr1_room_52full.npz'
        return subprocess.call(command + ['--replay',str(source),'--seconds','600'],
                               stdout=log, stderr=log)


if __name__ == '__main__':
    if '--objects' in sys.argv:
        os.environ['LS_OBJECTS']='1'
    SCAN.mkdir(exist_ok=True)
    with (SCAN/'producer.lock').open('a+b') as lock:
        if os.name=='nt':
            import msvcrt
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:
                sys.exit('A scan is already active.')
        sys.exit(run())
