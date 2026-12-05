// RT3D: minimal fixed-grid TSDF integrate + dirty-block tracking (CUDA, torch extension)
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector>

// 体素网格参数: origin (3), dims (3), voxel, trunc
// 输入: depth (H,W) float32 CUDA, K (fx,fy,cx,cy), T_w2c (4x4) CUDA
// 输出: tsdf (X*Y*Z) float32, weight (X*Y*Z) float32, (in-place 更新)
__global__ void integrate_kernel(
    const float* __restrict__ depth, int H, int W,
    float fx, float fy, float cx, float cy,
    const float* __restrict__ T_w2c,
    float ox, float oy, float oz,
    int nx, int ny, int nz, float voxel, float trunc, float depth_max,
    float* __restrict__ tsdf, float* __restrict__ weight,
    int* __restrict__ dirty) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)nx * ny * nz;
    if (idx >= total) return;
    int ix = idx / ((long long)ny * nz);
    int iy = (idx / nz) % ny;
    int iz = idx % nz;
    // 世界点
    float px = ox + ix * voxel;
    float py = oy + iy * voxel;
    float pz = oz + iz * voxel;
    float cxw = T_w2c[0]*px + T_w2c[1]*py + T_w2c[2]*pz + T_w2c[3];
    float cyw = T_w2c[4]*px + T_w2c[5]*py + T_w2c[6]*pz + T_w2c[7];
    float czw = T_w2c[8]*px + T_w2c[9]*py + T_w2c[10]*pz + T_w2c[11];
    if (czw <= 0.1f || czw > depth_max) return;
    float u = fx * cxw / czw + cx;
    float v = fy * cyw / czw + cy;
    int ui = (int)u, vi = (int)v;
    if (ui < 0 || ui >= W || vi < 0 || vi >= H) return;
    float d = depth[vi * W + ui];
    if (d <= 0.1f) return;
    float sdf = d - czw;
    // [workbuddy-note] 原实现直接跳过表面后方体素。实测"主动擦除"会把模型削薄
    // （相机看不见的墙面被误删 -> 模型碎裂），故保留原语义；分层问题改由位姿平滑解决。
    if (sdf < -trunc) return;
    float tsdf_new = sdf / trunc;   // [workbuddy-fix] 不再把 sdf>trunc 压成常数 1.0：
                                    // 那会把正半空间的梯度信息全丢掉（实测 82% 体素 tsdf=1.0），
                                    // 导致中心差分算出的法线恒为 0 -> 法线退化成 (0,0,1)。
                                    // 存真实 sdf/trunc（可 >1）不影响 MC 的零交叉提取。
    float w_old = weight[idx];
    float t_old = tsdf[idx];
    // [workbuddy-fix] 权重封顶：避免长时间扫描时旧证据饱和、新表面无法占主导
    float w_new = w_old + 1.0f;
    if (w_new > 32.0f) w_new = 32.0f;
    float t_new = (t_old * w_old + tsdf_new) / w_new;
    tsdf[idx] = t_new;
    weight[idx] = w_new;
    // 只有显著变化才标脏（新块或 tsdf 变化超过阈值），避免每帧全量 MC
    if (w_old == 0.0f || fabsf(t_new - t_old) > 0.02f) {
        int by_ = (ny + 7) >> 3, bz_ = (nz + 7) >> 3;
        long long bidx = ((long long)((ix >> 3) * by_ + (iy >> 3))) * bz_ + (iz >> 3);
        atomicOr(reinterpret_cast<unsigned int*>(&dirty[bidx]), 1u);
    }
}

// 导出: 返回 new dirty count (简单统计: 用 python 侧)
void integrate(
    torch::Tensor depth, std::vector<double> K,
    torch::Tensor T_w2c, torch::Tensor tsdf, torch::Tensor weight,
    std::vector<int64_t> dims, std::vector<double> origin,
    double voxel, double trunc, double depth_max, torch::Tensor dirty) {
    int H = depth.size(0), W = depth.size(1);
    float fx = (float)K[0], fy = (float)K[1], cx = (float)K[2], cy = (float)K[3];
    int nx = (int)dims[0], ny = (int)dims[1], nz = (int)dims[2];
    long long total = (long long)nx * ny * nz;
    int threads = 256;
    long long blocks = (total + threads - 1) / threads;
    integrate_kernel<<<(unsigned)blocks, threads>>>(
        depth.data_ptr<float>(), H, W, fx, fy, cx, cy,
        T_w2c.data_ptr<float>(),
        (float)origin[0], (float)origin[1], (float)origin[2],
        nx, ny, nz, (float)voxel, (float)trunc, (float)depth_max,
        tsdf.data_ptr<float>(), weight.data_ptr<float>(),
        dirty.data_ptr<int>());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("integrate", &integrate, "TSDF integrate");
}
