// Oasis C++ 加速扩展（pybind11）：深度图 -> 点云 + 法线（tracker 热路径）
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <vector>

namespace py = pybind11;

// 深度图（H,W）float32 或 uint16(mm) -> 点云 (N,3) float32 相机系 + 法线 (N,3) float32
py::tuple depth_to_points(py::array_t<float, py::array::c_style | py::array::forcecast> depth,
                          double fx, double fy, double cx, double cy,
                          double depth_scale, double depth_trunc,
                          int stride, bool compute_normals) {
    auto buf = depth.request();
    if (buf.ndim != 2) throw std::runtime_error("depth must be 2D");
    int H = (int)buf.shape[0];
    int W = (int)buf.shape[1];
    const float* d = (const float*)buf.ptr;
    if (stride < 1) stride = 1;

    std::vector<float> pts;
    std::vector<float> nrm;
    pts.reserve((size_t)(H / stride) * (W / stride) * 3);
    if (compute_normals) nrm.reserve((size_t)(H / stride) * (W / stride) * 3);

    for (int v = 0; v < H - 1; v += stride) {
        for (int u = 0; u < W - 1; u += stride) {
            float z = d[(size_t)v * W + u];
            if (!(z > 0.0f)) continue;
            float zm = z / (float)depth_scale;                 // 米
            if (zm > (float)depth_trunc) continue;
            float x = (u - (float)cx) * zm / (float)fx;
            float y = (v - (float)cy) * zm / (float)fy;
            pts.push_back(x); pts.push_back(y); pts.push_back(zm);
            if (compute_normals) {
                float zx = d[(size_t)v * W + (u + 1)];
                float zy = d[(size_t)(v + 1) * W + u];
                if (!(zx > 0.0f) || !(zy > 0.0f)) {
                    nrm.push_back(0.0f); nrm.push_back(0.0f); nrm.push_back(-1.0f);
                    continue;
                }
                float zxm = zx / (float)depth_scale;
                float zym = zy / (float)depth_scale;
                float px = (u + 1 - (float)cx) * zxm / (float)fx - x;
                float py = (v - (float)cy) * zxm / (float)fy - y;
                float pz = zxm - zm;
                float qx = (u - (float)cx) * zym / (float)fx - x;
                float qy = (v + 1 - (float)cy) * zym / (float)fy - y;
                float qz = zym - zm;
                float nx = py * qz - pz * qy;
                float ny = pz * qx - px * qz;
                float nz = px * qy - py * qx;
                float nn = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (nn < 1e-8f) { nx = 0; ny = 0; nz = -1; }
                else { nx /= nn; ny /= nn; nz /= nn; }
                if (nz > 0) { nx = -nx; ny = -ny; nz = -nz; }
                nrm.push_back(nx); nrm.push_back(ny); nrm.push_back(nz);
            }
        }
    }
    size_t n = pts.size() / 3;
    py::array_t<float> out_pts({(py::ssize_t)n, (py::ssize_t)3});
    float* op = out_pts.mutable_data();
    std::copy(pts.begin(), pts.end(), op);
    py::array_t<float> out_nrm({(py::ssize_t)n, (py::ssize_t)3});
    if (compute_normals) {
        float* on = out_nrm.mutable_data();
        std::copy(nrm.begin(), nrm.end(), on);
    }
    return py::make_tuple(out_pts, out_nrm);
}

PYBIND11_MODULE(oasis_fast, m) {
    m.doc() = "Oasis C++ acceleration (depth->points, etc.)";
    m.def("depth_to_points", &depth_to_points,
          py::arg("depth"), py::arg("fx"), py::arg("fy"), py::arg("cx"), py::arg("cy"),
          py::arg("depth_scale") = 1000.0, py::arg("depth_trunc") = 20.0,
          py::arg("stride") = 2, py::arg("compute_normals") = true);
}
