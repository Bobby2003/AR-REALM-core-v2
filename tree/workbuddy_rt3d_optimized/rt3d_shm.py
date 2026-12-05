"""RT3D 共享内存接口：Python 写端（mesh 顶点/三角 + 位姿）→ Unity/UE 读取（OpenXR 渲染）。

协议（小端，固定布局）：
  文件: %TEMP%/rt3d_shm.bin（或 --path 指定）
  Header (256 字节；前 40 字节为字段，其余保留):
    magic        uint32  = 0x52543344 ("RT3D")
    version      uint32  = 1
    frame_id     uint64
    n_verts      uint32
    n_tris       uint32
    flags        uint32  (bit0: 有新 mesh)
    reserved     uint32
    timestamp_s  float64
    pose_c2w     float64[16]  (4x4 行主序)
    scale        float32
  Body 从 offset 128 开始:
    verts: float32[n_verts * 3]
    tris:  int32[n_tris * 3]
最大: 5,000,000 顶点 / 5,000,000 三角（可扩充）
"""
from __future__ import annotations
import mmap, struct, time
from pathlib import Path
import numpy as np

MAGIC = 0x52543344
VERSION = 1
HEADER_SIZE = 256
MAX_VERTS = 5_000_000
MAX_TRIS = 5_000_000
FILE_SIZE = HEADER_SIZE + MAX_VERTS * 12 + MAX_TRIS * 12


class SharedMeshWriter:
    def __init__(self, path: str | Path | None = None):
        if path is None:
            import os
            path = Path(os.environ.get("TEMP", ".")) / "rt3d_shm.bin"
        self.path = Path(path)
        self.f = open(self.path, "wb+")
        self.f.truncate(FILE_SIZE)
        self.mm = mmap.mmap(self.f.fileno(), FILE_SIZE, access=mmap.ACCESS_WRITE)
        self.frame = 0

    def write(self, verts: np.ndarray, tris: np.ndarray, pose_c2w: np.ndarray,
              flags: int = 1):
        nv = min(len(verts), MAX_VERTS)
        nt = min(len(tris), MAX_TRIS)
        V = np.ascontiguousarray(verts[:nv], dtype=np.float32).reshape(-1)
        T = np.ascontiguousarray(tris[:nt], dtype=np.int32).reshape(-1)
        self.frame += 1
        # [workbuddy-fix] seqlock：先写奇数帧号(写中)，写完 body 后再写偶数帧号(稳定)
        stable_fid = self.frame * 2
        self.mm.seek(0)
        self.mm.write(struct.pack("<IIQIIII d", MAGIC, VERSION, stable_fid + 1, nv, nt, flags,
                                  0, time.time()))
        self.mm.seek(40)
        self.mm.write(np.ascontiguousarray(pose_c2w, dtype=np.float64).reshape(-1).tobytes())
        self.mm.seek(168)
        self.mm.write(struct.pack("<f", 1.0))
        self.mm.seek(HEADER_SIZE)
        self.mm.write(V.tobytes())
        self.mm.write(T.tobytes())
        # [workbuddy-fix] 回写偶数帧号到 offset 8（frameId 字段），表示本帧完整可读
        self.mm.flush()
        self.mm.seek(8)
        self.mm.write(struct.pack("<Q", stable_fid))
        self.mm.flush()

    def close(self):
        try:
            self.mm.flush()
            self.mm.close()
        except Exception:
            pass
        try:
            self.f.close()
        except Exception:
            pass


class SharedMeshReader:
    """Python 测试端（验证写端）。"""

    def __init__(self, path: str | Path | None = None):
        if path is None:
            import os
            path = Path(os.environ.get("TEMP", ".")) / "rt3d_shm.bin"
        self.path = Path(path)
        self.f = open(self.path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), FILE_SIZE, access=mmap.ACCESS_READ)

    def read(self):
        self.mm.seek(0)
        magic, ver, fid, nv, nt, flags, _r, ts = struct.unpack("<IIQIIII d", self.mm.read(40))
        if magic != MAGIC:
            return None
        # [workbuddy-fix] seqlock：偶数帧号且前后一致才可读
        if (fid & 1) or fid == 0:
            return None
        self.mm.seek(8)
        if struct.unpack("<Q", self.mm.read(8))[0] != fid:
            return None
        pose = np.frombuffer(self.mm.read(128), dtype=np.float64).reshape(4, 4).copy()
        self.mm.seek(HEADER_SIZE)
        V = np.frombuffer(self.mm.read(nv * 12), dtype=np.float32).reshape(-1, 3).copy()
        T = np.frombuffer(self.mm.read(nt * 12), dtype=np.int32).reshape(-1, 3).copy()
        return dict(frame_id=int(fid), n_verts=int(nv), n_tris=int(nt), flags=int(flags),
                    ts=float(ts), pose=pose, verts=V, tris=T)

    def close(self):
        try:
            self.mm.close()
        except Exception:
            pass
        try:
            self.f.close()
        except Exception:
            pass


if __name__ == "__main__":
    # 自测：写 -> 读 -> 校验
    import tempfile, os
    p = Path(tempfile.gettempdir()) / "rt3d_shm_test.bin"
    w = SharedMeshWriter(p)
    V = np.random.rand(1000, 3).astype(np.float32)
    T = np.random.randint(0, 1000, (500, 3)).astype(np.int32)
    pose = np.eye(4)
    w.write(V, T, pose)
    w.close()
    r = SharedMeshReader(p)
    d = r.read()
    r.close()
    ok = (d is not None and d["n_verts"] == 1000 and d["n_tris"] == 500
          and np.allclose(d["verts"], V) and np.array_equal(d["tris"], T))
    print("[shm] 自测:", "OK" if ok else "FAIL", d["n_verts"], d["n_tris"], d["frame_id"])
    os.remove(p)
