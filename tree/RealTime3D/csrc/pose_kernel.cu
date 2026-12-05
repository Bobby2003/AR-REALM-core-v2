// RT3D: sparse depth ICP (projection association) CUDA - ms 级位姿
#include <torch/extension.h>
#include <cuda_runtime.h>

// 当前帧点云 (N,3, 相机系) -> 上一帧相机系 -> 投影到上一帧深度图 -> 残差 (点到点)
// 输出残差 & 对应点（用于 GN 求解 6DoF 增量）
__global__ void project_residual_kernel(
    const float* __restrict__ cur_pts, int N,       // 当前帧点（相机系）
    const float* __restrict__ prev_depth, int H, int W,
    float fx, float fy, float cx, float cy,
    const float* __restrict__ T_rel,                 // 4x4: cur -> prev 相机系
    float* __restrict__ resid, float* __restrict__ jac,  // resid(N,3), jac(N,3,6)
    int* __restrict__ valid, int max_iter_flag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float x = cur_pts[i*3+0], y = cur_pts[i*3+1], z = cur_pts[i*3+2];
    float px = T_rel[0]*x + T_rel[1]*y + T_rel[2]*z + T_rel[3];
    float py = T_rel[4]*x + T_rel[5]*y + T_rel[6]*z + T_rel[7];
    float pz = T_rel[8]*x + T_rel[9]*y + T_rel[10]*z + T_rel[11];
    valid[i] = 0;
    if (pz < 0.1f) return;
    float u = fx * px / pz + cx;
    float v = fy * py / pz + cy;
    int ui = (int)u, vi = (int)v;
    if (ui < 0 || ui >= W || vi < 0 || vi >= H) return;
    float d = prev_depth[vi * W + ui];
    if (d < 0.1f) return;
    // 对应点：上一帧相机系深度 (d) 沿投影射线
    float qx = (u - cx) * d / fx;
    float qy = (v - cy) * d / fy;
    float qz = d;
    resid[i*3+0] = qx - px;
    resid[i*3+1] = qy - py;
    resid[i*3+2] = qz - pz;
    // 雅可比（对 6DoF 增量 [rx,ry,rz,tx,ty,tz] 近似，点在相机系）
    // p' = p + w x p + t; d p'/d rx = [0, z, -y] 等（对当前点 p 的旋转近似）
    float rx = x, ry = y, rz = z;
    jac[i*3+0] = 0;     jac[i*3+1] = pz;  jac[i*3+2] = -py;  jac[i*3+3] = 1; jac[i*3+4] = 0; jac[i*3+5] = 0;
    jac[i*3+6] = -pz;   jac[i*3+7] = 0;   jac[i*3+8] = px;   jac[i*3+9] = 0; jac[i*3+10] = 1; jac[i*3+11] = 0;
    jac[i*3+12] = py;   jac[i*3+13] = -px; jac[i*3+14] = 0;  jac[i*3+15] = 0; jac[i*3+16] = 0; jac[i*3+17] = 1;
    // 注意：上述雅可比为对世界/相机增量近似，实际使用面到点可更准；此处 point-to-point 简化
    valid[i] = 1;
}

// 求和 H (6x6) 和 b (6)
__global__ void accumulate_kernel(
    const float* __restrict__ resid, const float* __restrict__ jac,
    const int* __restrict__ valid, int N,
    float* __restrict__ Hb) {  // Hb(42)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N || !valid[i]) return;
    for (int a = 0; a < 6; a++) {
        float jr_a = jac[i*6+a];
        for (int b = a; b < 6; b++) {
            float val = jr_a * jac[i*6+b];
            atomicAdd(&Hb[a*6+b], val);
        }
        float bval = jr_a * (resid[i*3+0] + resid[i*3+1] + resid[i*3+2]);
        atomicAdd(&Hb[36+a], bval);
    }
}

// Python: 单次迭代 -> 返回 H(6x6), b(6), valid_count
std::vector<torch::Tensor> icp_iter(
    torch::Tensor cur_pts, torch::Tensor prev_depth, torch::Tensor T_rel,
    double fx, double fy, double cx, double cy) {
    int N = cur_pts.size(0);
    int H = prev_depth.size(0), W = prev_depth.size(1);
    auto dev = cur_pts.device();
    auto resid = torch::zeros({N, 3}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto jac = torch::zeros({N, 18}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto valid = torch::zeros({N}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    int threads = 256;
    project_residual_kernel<<<(N+threads-1)/threads, threads>>>(
        cur_pts.data_ptr<float>(), N,
        prev_depth.data_ptr<float>(), H, W,
        (float)fx, (float)fy, (float)cx, (float)cy,
        T_rel.data_ptr<float>(),
        resid.data_ptr<float>(), jac.data_ptr<float>(), valid.data_ptr<int>(), 0);
    auto Hb = torch::zeros({42}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    accumulate_kernel<<<(N+threads-1)/threads, threads>>>(
        resid.data_ptr<float>(), jac.data_ptr<float>(), valid.data_ptr<int>(), N,
        Hb.data_ptr<float>());
    return {Hb, valid.sum()};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("icp_iter", &icp_iter, "sparse ICP iteration");
}
