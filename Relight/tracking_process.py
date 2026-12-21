"""Optional CPU tracker. One writer, one outstanding frame, no frame queue."""
import multiprocessing as mp

import numpy as np


def _views(buffers, w, h):
    rgb, depth, labels = buffers
    return (np.frombuffer(rgb, 'B').reshape(h, w, 3),
            np.frombuffer(depth, 'H').reshape(h, w),
            np.frombuffer(labels, 'B').reshape(h//2, w//2))


def _track(pipe, intr, buffers):
    from objects_rt import ObjectTracker

    with pipe:
        tracker = ObjectTracker(intr)
        rgb, depth, labels = _views(buffers, *intr[-2:])
        pipe.send(None)  # Ready before capture starts.
        while True:
            try:
                pose, seq, good, reset = pipe.recv()
            except EOFError:
                return
            pipe.send(tracker.update(rgb, depth, pose, labels, seq, good, reset))


class TrackingProcess:
    """Run ObjectTracker outside the stream's interpreter without copying its state."""

    def __init__(self, intr):
        # The scanner may have already initialized CUDA. Never fork it.
        ctx = mp.get_context('spawn')
        w, h = intr[-2:]
        buffers = (ctx.RawArray('B', w*h*3), ctx.RawArray('H', w*h),
                   ctx.RawArray('B', (w//2)*(h//2)))
        self.inputs = _views(buffers, w, h)
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=_track, args=(child, intr, buffers),
                                   name='object_tracker', daemon=True)
        try:
            with child:
                self.process.start()
            self._receive(15)
        except BaseException:
            self.close()
            raise

    def _receive(self, timeout):
        if not self.pipe.poll(timeout):
            raise TimeoutError('No response from the object tracker process')
        return self.pipe.recv()

    def update(self, rgb, depth, pose, labels, seq, good, reset):
        # The writer joins this call (also on geometry failure) before the
        # single shared slot can be reused. The pipe returns the mask and anchors.
        for dst, src in zip(self.inputs, (rgb, depth, labels), strict=True):
            if dst.shape != src.shape:
                raise ValueError('Unexpected tracker input shape')
            np.copyto(dst, src, casting='no')
        self.pipe.send((pose, seq, good, reset))
        return self._receive(5)

    def close(self):
        self.pipe.close()
        if self.process.pid is not None:
            self.process.join(2)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(2)
        self.process.close()
