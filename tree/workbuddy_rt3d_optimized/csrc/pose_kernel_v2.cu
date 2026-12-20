// RT3D: sparse point-to-plane ICP v2 (projection assoc + shared-mem reduction) - target <=1ms
#include <torch/extension.h>
#include <cuda_runtime.h>

__device__ float depth_at(const float* d, int H, int W, int u, int v) {
    u = max(0, min(W-1, u)); v = max(0, min(H-1, v));
    return d[v*W + u];
}

__global__ void icp_v2_kernel(
    const float* __restrict__ cur_pts, int N,
    const float* __restrict__ prev_depth, int H, int W,
    float fx, float fy, float cx, float cy,
    const float* __restrict__ T_rel,
    float* __restrict__ Hb) {
    __shared__ float sH[42];
    int tid = threadIdx.x;
    if (tid < 42) sH[tid] = 0.0f;
    __syncthreads();
    float lH[6][6];
    float lb[6];
    for (int a = 0; a < 6; a++) { lb[a] = 0; for (int b = 0; b < 6; b++) lH[a][b] = 0; }
    for (int i = blockIdx.x * blockDim.x + tid; i < N; i += gridDim.x * blockDim.x) {
        float x = cur_pts[i*3], y = cur_pts[i*3+1], z = cur_pts[i*3+2];
        float px = T_rel[0]*x + T_rel[1]*y + T_rel[2]*z + T_rel[3];
        float py = T_rel[4]*x + T_rel[5]*y + T_rel[6]*z + T_rel[7];
        float pz = T_rel[8]*x + T_rel[9]*y + T_rel[10]*z + T_rel[11];
        if (pz < 0.15f) continue;
        float u = fx * px / pz + cx;
        float v = fy * py / pz + cy;
        int ui = (int)(u + 0.5f), vi = (int)(v + 0.5f);
        if (ui < 1 || ui >= W-1 || vi < 1 || vi >= H-1) continue;
        float d = depth_at(prev_depth, H, W, ui, vi);
        if (d < 0.15f) continue;
        // 对应点（上一帧相机系）: 沿投影射线，深度 d
        float qx = (u - cx) * d / fx;
        float qy = (v - cy) * d / fy;
        float qz = d;
        // 法线（当前点 p 处，用 prev 深度图差分近似，在 prev 相机系）
        float dx = depth_at(prev_depth, H, W, ui+1, vi) - depth_at(prev_depth, H, W, ui-1, vi);
        float dy = depth_at(prev_depth, H, W, ui, vi+1) - depth_at(prev_depth, H, W, ui, vi-1);
        float nx = -dx * fx / (2.0f * d);   // 近似法线
        float ny = -dy * fy / (2.0f * d);
        float nz = 1.0f;
        float nl = sqrtf(nx*nx + ny*ny + nz*nz);
        if (nl < 1e-6f) continue;
        nx /= nl; ny /= nl; nz /= nl;
        // 点到面残差 r = (q - p) · n
        float rx = qx - px, ry = qy - py, rz = qz - pz;
        float r = rx*nx + ry*ny + rz*nz;
        if (fabsf(r) > 0.15f) continue;  // 剔除大残差
        // [workbuddy-fix] 雅可比 J=[-(p×n), -n]，p 必须与残差同坐标系(prev 相机系)
        // 原实现用未变换的当前帧点 (x,y,z)，与 r=(q-p)·n 的 prev 系不一致 -> GN 方向错误
        //
        // [workbuddy-fix v7] **旋转块差一个负号**。推导：残差 r = (q - p)·n，
        // 增量更新 p' = exp(w)p + t，则
        //   r(w,t) = (q - exp(w)p - t)·n ≈ r0 - ((w×p)·n) - t·n
        //          = r0 + w·(-(p×n)) + t·(-n)
        // 所以 J = [-(p×n), -n]。原实现写 J = [+(p×n), -n]，
        // 数值验证：J_plus·dx 与真实 dr 差 2.3e-3，J_minus·dx 差 2.9e-7。
        // 在已知真值的两平面场景上跑同一个 GN 步：
        //   J_rot = +(p×n)  -> 平移误差 27.2cm / 旋转误差 67.6deg（发散）
        //   J_rot = -(p×n)  -> 平移误差 0.80cm / 旋转误差 0.000deg（收敛）
        // 这解释了实测中 ICP 旋转与真值**负相关**（x -0.46 / y -0.72 / z -0.86）、
        // 幅度为真值 3.17 倍、累积旋转误差中位 123deg。
        float j0 = -(py*nz - pz*ny);
        float j1 = -(pz*nx - px*nz);
        float j2 = -(px*ny - py*nx);
        float j3 = -nx, j4 = -ny, j5 = -nz;
        float J[6] = {j0, j1, j2, j3, j4, j5};
        for (int a = 0; a < 6; a++) {
            lb[a] += J[a] * r;
            for (int b = a; b < 6; b++) lH[a][b] += J[a] * J[b];
        }
    }
    // 块内规约到共享
    for (int a = 0; a < 6; a++) {
        for (int b = a; b < 6; b++) atomicAdd(&sH[a*6+b], lH[a][b]);
        atomicAdd(&sH[36+a], lb[a]);
    }
    __syncthreads();
    if (tid < 42) atomicAdd(&Hb[tid], sH[tid]);
}

// 入口：预分配缓冲版（无 torch.zeros，Hb 由调用方清零）
void icp_v2(torch::Tensor cur_pts, torch::Tensor prev_depth, torch::Tensor T_rel,
            double fx, double fy, double cx, double cy, torch::Tensor Hb) {
    int N = cur_pts.size(0);
    int H = prev_depth.size(0), W = prev_depth.size(1);
    int threads = 256;
    int blocks = min(16, (N + threads - 1) / threads);
    icp_v2_kernel<<<blocks, threads>>>(
        cur_pts.data_ptr<float>(), N,
        prev_depth.data_ptr<float>(), H, W,
        (float)fx, (float)fy, (float)cx, (float)cy,
        T_rel.data_ptr<float>(), Hb.data_ptr<float>());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("icp_v2", &icp_v2, "point-to-plane ICP iter (reduction)");
}
