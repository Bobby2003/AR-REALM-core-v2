// RT3D SharedMesh Unity Reader（OpenXR 渲染接入示例）
// 用法：挂到 GameObject 上，配置 shmPath（默认 %TEMP%/rt3d_shm.bin），每帧更新 Mesh。
using System;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using UnityEngine;

public class RT3DSharedMesh : MonoBehaviour
{
    public string shmPath = Path.Combine(Path.GetTempPath(), "rt3d_shm.bin");
    const int HEADER_SIZE = 256;
    const int MAGIC = 0x52543344;
    const int MAX_VERTS = 5_000_000;
    const int MAX_TRIS = 5_000_000;
    const int FILE_SIZE = HEADER_SIZE + MAX_VERTS * 12 + MAX_TRIS * 12;

    MemoryMappedFile mmf;
    MemoryMappedViewAccessor view;
    Mesh mesh;
    long lastFrame = -1;

    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    struct Header
    {
        public uint magic, version;
        public ulong frameId;
        public uint nVerts, nTris, flags, reserved;
        public double timestamp;
    }

    void Start()
    {
        mesh = new Mesh();
        mesh.indexFormat = UnityEngine.Rendering.IndexFormat.UInt32;
        var filter = GetComponent<MeshFilter>();
        if (filter == null) filter = gameObject.AddComponent<MeshFilter>();
        filter.sharedMesh = mesh;
        if (GetComponent<MeshRenderer>() == null) gameObject.AddComponent<MeshRenderer>();
        mmf = MemoryMappedFile.CreateFromFile(shmPath, FileMode.Open, null, FILE_SIZE, MemoryMappedFileAccess.Read);
        view = mmf.CreateViewAccessor(0, FILE_SIZE, MemoryMappedFileAccess.Read);
    }

    void Update()
    {
        if (view == null) return;
        Header h;
        view.Read(0, out h);
        if (h.magic != MAGIC || h.frameId == lastFrame) return;
        // [workbuddy-fix] seqlock：写端前后各写一次 frameId，前后不一致说明正在写，跳过本帧
        long fid2 = view.ReadInt64(8);
        if (fid2 != (long)h.frameId || ((long)h.frameId & 1) != 0) return;
        lastFrame = (long)h.frameId;
        var verts = new Vector3[h.nVerts];
        view.ReadArray(HEADER_SIZE, verts, 0, (int)h.nVerts);  // Vector3 = 12B 对齐
        var tris = new int[h.nTris * 3];
        // [workbuddy-fix] 三角紧跟顶点紧凑排列（与 Python 写端一致），非固定 MAX_VERTS 偏移
        view.ReadArray(HEADER_SIZE + (long)h.nVerts * 12, tris, 0, (int)(h.nTris * 3));
        mesh.Clear();
        mesh.vertices = verts;
        mesh.triangles = tris;
        mesh.RecalculateNormals();
    }

    void OnDestroy()
    {
        view?.Dispose();
        mmf?.Dispose();
    }
}
