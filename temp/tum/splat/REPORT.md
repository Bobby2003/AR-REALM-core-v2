# TUM RGB-D fr1_room — 3D Gaussian Splatting (gsplat) report

Date: 2026-12-19.  Author: subagent `splat`.  Everything here is new work under `temp/tum/splat/` and `Relight/out/splat_test/`.
No files under `Relight/live*`, `Relight/live_viewer.html`, `Relight/live_scan.py` were touched; no camera was opened.
(`Relight/splat_server.py` is the lead's own HTTP service built on top of `GSRenderer` from this directory.)

## FINAL DELIVERABLES

| file | content |
|---|---|
| `temp/tum/splat/model.pt` | **final model**, step **16,088**, **1,353,216** Gaussians, 319,361,800 bytes, SHA-256 `A0C38DAE4F695CE677D06963F30B7E5343C359E637B2DD620A644D643FF294D3`. Dict: `params{means[N,3], scales[N,3] (log), quats[N,4] (w,xyzw), opacities[N] (logit), sh0[N,1,3], shN[N,15,3]}`, `K`=[517.3,516.5,318.6,255.3], `W`=640, `H`=480, `sh_degree`=3, `step`, `elapsed`, `scene_scale`, `args`. |
| `temp/tum/splat/render_views.py` | renderer + evaluator: `GSRenderer`, `get_renderer()`, `render_pose()`, CLI `eval / novel / bench / pose`. Works from **plain python** (no vcvars shell needed). |
| `temp/tum/splat/train_gs.py` | compact self-contained gsplat trainer (init from GT-depth unprojection, SH deg 3, DefaultStrategy densify/prune, L1+D-SSIM, periodic ckpt + preview). |
| `temp/tum/splat/prep.py` | builds `train_cache.npz`, `test_cache.npz`, `init_pc.npz` from `temp/tum/fr1_room_52full.npz` + `temp/tum/recon/diag.npz` (~5 s). |
| `temp/tum/splat/run_py.bat` | wrapper that calls `vcvars64.bat` then the conda env python (needed only for training / gsplat JIT linker; see gsplat note). |
| `temp/tum/splat/make_report_assets.py` | aggregates metrics/curves into `summary_numbers.json`, builds labelled comparison sheets. |
| `Relight/out/splat_test/gs_f0070.png, gs_f0300.png, gs_f1020.png, gs_f1300.png` | final-model renders at held-out dataset poses (640×480, native resolution) |
| `Relight/out/splat_test/gs_compare_sheet.png` | GT original vs 3DGS, the 4 key frames, labelled with PSNR/SSIM |
| `Relight/out/splat_test/gs_vs_mesh_f0070/0300/1020/1300.png` | GT original \| mesh TSDF baseline `recon_test/final_fXXXX.png` \| 3DGS |
| `Relight/out/splat_test/gs_novel_*.png` (13 views) + `gs_novel_sheet_orbit.png`, `gs_novel_sheet_misc.png` | novel views around f1020 + interpolation, see table below |
| `temp/tum/splat/eval_metrics.json`, `novel_views.json`, `bench.json`, `summary_numbers.json`, `train_main.log`, `log_main.jsonl`, `ckpt_main.pt` (copy of final) | raw numbers / logs |
| `extra_eval_step16088.json`, `extra_eval_live_snapshot.json` | holdout comparison of final `model.pt` vs the lead's `live_snapshot.pt` copy |

## HEADLINE NUMBERS (final `model.pt`, step 16,088)

- **Held-out test set: 175 frames** = every 8th frame (171) **plus** the 4 key frames f70, f300, f1020, f1300; these 175 frames were **never used for training or init** (and frames 70/300/1020/1300 were removed even from the sharp-frame candidate pool).
- **PSNR mean 20.70 dB** (median 20.91, std 3.69, min 9.25, max 28.67), **SSIM mean 0.7382** (median 0.760), computed on full 640×480 RGB uint8, black background, standard gaussian-window SSIM (11×11, σ=1.5). PSNR on covered pixels (alpha>0.5): 21.02 dB. Mean alpha>0.5 coverage 0.984 (min 0.787). LPIPS was **not** computed (no `lpips`/`torchmetrics`/`pytorch_msssim`/`fused_ssim` installed; SSIM is a small custom PyTorch implementation).
- **Training:** 16,088 iterations, **1,653 s (27.5 min)** wall-clock on RTX 4060 Laptop 8 GB, batch 4 images/iter at **640×480 native (`downsample_factor = 1`)**. Throughput 14.9 it/s @step 1k → 10.2 it/s @step 6k → 9.8 it/s end. `prep.py` 4.5 s. Peak VRAM **2,624 MB allocated / 4,082 MB reserved** (training, incl. 1.35M Gaussians and Adam states); renderer alone 313 MB.
- **Gaussians:** 320,000 init → 1,353,216 final (cap 1,300,000 hit at step 2,101, densification then stopped; the +53k overshoot is the last clone/split batch).
- **Render speed (final model, 640×480, single pose, RTX 4060 Laptop):** rasterization only **6.95 ms** median (packed=True; 7.9 ms mean-of-p90 8.2), 5.34 ms packed=False; full `render_pose(pose, out_png_path)` incl. H2D/pose inversion/PNG encode+write **17.5 ms** median. Batched 175-frame eval: 31.9 ms/frame incl. SSIM and PNG-free bookkeeping. Model load ~2.7 s.

### Per-frame (held-out)

| frame | PSNR | SSIM | coverage | note |
|---|---|---|---|---|
| f0070 | 24.44 dB | 0.825 | 1.000 | clean, sharp source frame |
| f0300 | 17.98 dB | 0.682 | 1.000 | fast-rotation motion-blurred frame, hardest of the 4 |
| f1020 | 19.83 dB | 0.723 | 0.999 | visually closest to a real photo; GT itself is blurry |
| f1300 | 20.18 dB | 0.748 | 0.999 | sharp clutter-rich desk view, very photo-like |
| **mean of 175** | **20.70 dB** | **0.738** | 0.984 | |

Split by source-frame Laplacian sharpness: sharp half (88 frames, sharpness ≥ median) **22.10 dB / SSIM 0.777**; blurry half (87 frames) **19.28 dB / 0.699**. Best frames 27.3–28.7 dB (f520, f464, f512, f528, f576). Worst 5: f832 9.25 dB, f488 9.79, f824 10.31, f592 11.02, f544 11.27 — all extremely motion-blurred source frames (sharp_lap 484–1001; coverage 0.79–0.91) where the rendered scene does not match the smeared capture. Full 175-row table in `eval_metrics.json`; per-frame sharpness in `summary_numbers.json`.

### Checkpoint / holdout curve (same 175 held-out frames)

| checkpoint | step | PSNR | SSIM | coverage |
|---|---|---|---|---|
| `ckpt_main.pt` early | 2,000 | 19.39 | 0.7119 | 0.971 |
| lead's `smoke.pt` snapshot | ≈6,000 | 20.24 | 0.7300 | 0.981 |
| `ckpt_main.pt` around 10k | 10,000 | 20.51 | 0.7351 | 0.983 |
| lead's `live_snapshot.pt` (≈12k step; the one that scored 8.1/10 in the acceptance test) | ≈12,000 | 20.60 | 0.7366 | 0.9835 |
| **final `model.pt`** | **16,088** | **20.70** | **0.7382** | **0.9841** |

The final model is the best on holdout (+0.10 dB / +0.0016 SSIM over the 12k snapshot), so **`model.pt` was kept as the final deliverable** (it is identical to `ckpt_main.pt`). f1020 alone is flat/slightly noisy across checkpoints (19.43 @6k, 19.92 @10k, 19.69 @12k, 19.83 @16k) because its GT is motion-blurred; the aggregate is the reliable signal.

Training loss EMA: 0.1125 @1k, 0.0915 @4k, 0.0864 @6k, 0.0808 @12k, 0.0788 @16k (minibatch 4; 0.8·L1+0.2·(1−SSIM)); batch SSIM 0.74–0.84 late.

## DATA / PREPROCESSING (`prep.py`)

- Source: `temp/tum/fr1_room_52full.npz` — 1362 frames, `rgb` uint8 480×640×3, `depth` uint16 **millimetres** (depth_m = value/1000; 0 = invalid), `poses` 4×4 camera-to-world OpenCV (x right, y down, z forward), K = [517.3, 516.5, 318.6, 255.3]; world frame gravity-aligned, metres (camera centres span x −0.76..1.78, y −0.55..0.25, z −0.42..1.70 m; `scene_scale` = 1.589 from gsplat's max-distance-to-camera-centroid×1.1 rule).
- **Split:** test = indices `i % 8 == 0` (171) ∪ {70, 300, 1020, 1300} = 175. Train candidates = remaining 1187.
- **Sharpness selection:** `sharp_lap` from `temp/tum/recon/diag.npz` (Laplacian variance); keep candidates with `sharp_lap ≥ 32nd percentile (1483.4)` → **807 training frames** (indices 1..1361). This drops the worst motion-blurred frames but keeps ~60 % of the sequence for coverage. No exposure normalisation, no colour jitter, no white-balance correction.
- **Init point cloud:** 180 evenly spaced training frames; depth unprojection of pixels with stride 3 and 0.35 m < d < 5.5 m (4.57 M raw points, bbox [−5.28,−2.48,−5.38]..[5.22,2.94,5.90] m incl. far corridor/outside); random 320,000 points (seed 0), colours = RGB/255. Median NN spacing 14.7 mm → initial isotropic scale 0.012 m. Depth is used **only** for init; training is pure RGB.

## METHOD / HYPERPARAMETERS (`train_gs.py`)

- **gsplat 1.4.0**, torch 2.6.0+cu124, `gsplat.rasterization(..., sh_degree=3, packed=True, near_plane=0.05, far_plane=80.0, absgrad=False, rasterize_mode='classic')`, `sh_degree=3` from step 0 (16 SH coeffs: `sh0` [N,1,3] + `shN` [N,15,3], colours = cat → [N,16,3]). No SH-degree warmup, no antialiasing, no MCMC, no external depth/normal/scale regulariser, black background during training.
- **Camera convention:** `viewmats = inv(c2w_pose)` (OpenCV world-to-camera) — verified by the result (renders align with GT frames to 20+ dB at held-out poses).
- **Params:** `means` init from point cloud (lr 1.6e-4 × scene_scale = 2.54e-4); `scales = log(0.012)` (lr 5e-3); `quats` identity `[1,0,0,0]` (lr 1e-3); `opacities = logit(0.1)` (lr 5e-2); `sh0 = (rgb−0.5)/0.28209479` (lr 2.5e-3); `shN = 0` (lr 2.5e-3/20 = 1.25e-4). One Adam per parameter (eps 1e-15), all with exponential decay `lr × 0.01^(step/max_steps)` (max_steps = 40000 nominal; the run stopped on the wall-clock budget at 16,088, so the decay only reached 0.01^0.40 ≈ 16 %).
- **Densification (gsplat `DefaultStrategy`):** `prune_opa=0.005`, `grow_grad2d=0.0002`, `grow_scale3d=0.01`, `prune_scale3d=0.1`, `refine_start_iter=500`, `refine_stop_iter=15000`, `refine_every=100`, `reset_every=3000`, `pause_refine_after_reset=0`, `revised_opacity=False`, `key_for_gradient='means2d'`, state `scene_scale=1.589`, `step_pre_backward` / `step_post_backward(packed=True)` after each backward. **Cap:** when N ≥ 1,300,000 the script sets `strategy.refine_stop_iter = step` (stops clone/split/prune/opacity-reset from then on; at step 2,101, N = 1,353,216).
- **Loss:** `0.8·L1(render, GT) + 0.2·(1 − SSIM(render.clamp(0,1), GT))`; renders used unclamped for L1 (as in original 3DGS); batch = 4 frames cycling a random permutation of the 807 (64.4k image renders by step 16k ≈ 80 passes over the 807 frames).
- **Schedule:** `--max_steps 40000 --max_time 1650 --batch 4 --save_every 2000 --max_gaussians 1300000 --tag main`; checkpoints + 4-frame previews written every 2,000 steps; wall-clock stop at 1,650 s → step 16,088; then `model.pt` + final preview saved.
- **gsplat backend note:** the installed gsplat wheel is source-only. The first call JIT-compiles `gsplat/cuda/csrc` via `torch.utils.cpp_extension.load` (needs MSVC `cl.exe`); it was built once into `%LOCALAPPDATA%\torch_extensions\torch_extensions\Cache\py310_cu124\gsplat_cuda\gsplat_cuda.pyd` (~3 min, rebuilt at 18:32:35 with `TORCH_CUDA_ARCH_LIST=8.9`). Training was launched through `run_py.bat` (calls `vcvars64.bat`, sets `TORCH_CUDA_ARCH_LIST=8.9`) so ninja sees an up-to-date build. `render_views.py` loads that `.pyd` directly into `gsplat.csrc` at import (`_ensure_backend()`), so **plain `python.exe` can `import render_views` and render** without any MSVC environment (tested: startup 2.7 s incl. model load).

## API / HOW TO USE

```python
import sys, numpy as np
sys.path.insert(0, r"<repo>/temp/tum/splat")
from render_views import get_renderer, render_pose, GSRenderer, orbit_pose, slerp_pose

# one-call entry (keeps a module-level singleton on GPU; ~7 ms/render + PNG write ≈ 17 ms)
rgb_u8 = render_pose(pose4x4, out_png_path=r"...\x.png", bg=(0.5, 0.5, 0.5))   # pose = c2w 4x4 OpenCV, same as npz ->poses[i]; returns uint8 [480,640,3] RGB
rgb_u8, alpha_u8 = render_pose([poseA, poseB], out_png_path=r"...\x.png", bg=(0, 0, 0), return_alpha=True)  # list -> x_000.png, x_001.png

r = get_renderer()                       # GSRenderer(model_path=MODEL_PATH, device='cuda'); default model = temp/tum/splat/model.pt
rgb, alpha = r.render_tensors(poses[None], bg=(0, 0, 0))   # float tensors [C,H,W,3], [C,H,W,1] on GPU
rgb_u8 = r.render_pose(pose, bg=None, packed=True)          # packed=False is ~25% faster single-view; packed=True lower peak memory
```

- **Server reload command (lead's server, uses `GSRenderer` from this module):** `SPLAT_MODEL=temp/tum/splat/model.pt python Relight/splat_server.py --port 8792 --scale 2` (or `python Relight/splat_server.py --port 8792 --model temp/tum/splat/model.pt --scale 2`; its default `--model` already points at `temp/tum/splat/model.pt`). `--scale 2` renders 1280×960 by scaling `r.W/r.H/K` on a shallow copy (lead's code); the model itself is resolution-agnostic (Gaussians in 3D, pinhole K).
- `GSRenderer` attributes: `means, quats (normalised), scales (exp), opacities (sigmoid), colors [N,16,3], K (3×3 cuda), W, H, sh_degree, num_gaussians, ckpt` (metadata). `render_tensors(poses, bg=None, packed=True, sh_degree=None, return_alpha=True, chunk=8)`.
- `orbit_pose(P, yaw_deg, pitch_deg, radius=2.5, dolly, lateral, vertical, world_up=False)`, `slerp_pose(P0, P1, t)` are available for generating novel poses.
- Threading: gsplat ops are CUDA calls under `torch.no_grad()`; the lead's server serialises calls with a lock — keep doing that (one renderer per process; don't call from multiple threads concurrently).
- CLI: `python render_views.py eval|novel|bench|pose [--model path.pt] [--bg black|grey|white|r,g,b] [--pose-json ... --out ...]`; `both` = eval+novel+bench.

### Background / alpha compositing — verified

`rasterization(..., backgrounds=None)` returns `render_colors` **premultiplied over black** plus `render_alphas` [C,H,W,1]. Passing `backgrounds` of shape **[C,3]** (not [1,3] — that asserts) returns RGB already composited over that background and the same alpha. Checked numerically: `render(bg) ≈ render_over_black + (1−alpha)·bg`, max abs deviation 0.007–0.034 (float/uint8 kernel rounding) for bg = grey 0.5 / white 1.0.
`render_tensors(bg=None)` → raw over black + alpha; `bg=(r,g,b)` → composited in gsplat; `render_pose(bg=None)` → raw over black. **Held-out GT-pose renders (`gs_f*.png`) use black bg** (coverage 0.999 at f70/f300/f1020/f1300 so bg is practically invisible there); **novel views are composited over neutral grey 0.5** (`gs_novel_*.png`). For GT-pose evaluation, pixels with no Gaussian hit stay black (mean 1.6 % of pixels over the test set, worst frame 21 %).

## NOVEL VIEWS (`render_views.py novel`, final model; poses saved in `novel_views.json`)

| name | construction from f1020 (c2w OpenCV) | camera shift | alpha>0.5 coverage |
|---|---|---|---|
| `orbitL_7`, `orbitR_7` | yaw ∓7° about world +Y around look-at point at radius 2.5 m from f1020 | 0.300 m | 0.9987 / 1.0000 |
| `orbitL_14`, `orbitR_14` | yaw ∓14° same pivot | 0.598 m | 0.9996 / 0.9976 |
| `up_5`, `down_5` | pitch ∓5° about camera-local right axis around the same pivot | 0.218 m | 0.9988 / 0.9999 |
| `dolly_in_03`, `dolly_back_03` | translate along optical axis +0.30 m / −0.30 m | 0.300 m | 0.9986 / 0.9987 |
| `lateral_L_03`, `lateral_R_03` | translate along camera x −0.30 m / +0.30 m | 0.300 m | 0.9994 / 0.9988 |
| `interp_mid_f1020_f1030` | slerp(rot)+lerp(centre), t=0.5 between f1020 (held-out) and f1030 | 0.032 m | 0.9982 |
| `interp_mid_f0300_f0310` | same between f300 and f310 | 2.226 m | 1.0000 |
| `interp_mid_f0600_f0612` | same between f600 and f612 | 2.118 m | 0.9414 |

Visual assessment (final model): the **±7° orbit (0.30 m), ±5° pitch, dolly ±0.30 m, lateral ±0.30 m and interpolation** views are coherent photo-like views of the desk with only mild softness/ghosting around thin cables and window frames. The **±14° (0.598 m) orbits** remain structurally correct (monitors, laptop, desk, window visible in the right places) but show the expected 3DGS stretching/"cloudy" streaks on the cluttered desk surface and near the wall/monitor silhouettes, which is also where coverage is thinnest (look at `gs_novel_sheet_orbit.png` bottom row). Interp f600–f612 is the weakest interpolation (9 % uncovered/very low alpha, alpha over grey).

## CAVEATS / HONEST QUALITY NOTES

- **Photorealism vs. mesh baseline:** the 3DGS renders look like real (slightly soft) handheld photos of the desk scene — monitors, laptop screen, papers, books, keys, cables, window frames are all recognisable with correct colours and perspective — whereas the mesh `recon_test/final_f1020.png` is a melted, patchy vertex-colour surface with window holes. See `gs_vs_mesh_f0070/0300/1020/1300.png` and `gs_compare_sheet.png`. PSNR 20.70 dB / SSIM 0.738 vs mesh colour PSNR 15.8 dB (18-frame set, not identical frames, indicative only).
- **Softness is inherited from the data:** TUM fr1_room is handheld with pervasive motion blur and auto-exposure flicker; the model trains on 807 sharp-ish frames (Laplacian ≥ 32nd pct) and averages the rest. Renders are genuinely sharp in well-observed static regions (f1300 clutter) and noticeably soft where the source is blurred (f300, f1020 partially). The model has no blur kernel and no per-frame appearance/exposure latent, so exposure differences between frames are averaged; colours can look slightly warmer/flatter than any single GT frame.
- **PSNR vs blurry GT:** a *sharper* render than a motion-blurred held-out frame is penalised by PSNR; f1020 (19.8 dB) and the 5 worst frames (9–11 dB) are dominated by source blur and coverage holes, not by geometric failure. Sharp-half test frames reach 22.1 dB.
- **Floaters / fog:** no explicit floater removal was applied after training. Dataset-pose renders are clean; novel views beyond ±0.3 m or looking through thin structures show hazy/wispy Gaussians and stretched splats around the desk clutter and silhouette edges (most visible in orbitL_14 / orbitR_14 and interp f600–f612). Uncovered pixels in novel views fall back to the grey background (or black if `bg=(0,0,0)`).
- **Geometry** is not metric-accurate and not constrained to the mesh; depth was used only for init. Gaussians may exist outside the room (from far corridor/outside-window depth samples at 0.35–5.5 m). Thin cables/chair legs are fuzzy.
- **Coverage holes at GT poses:** mean 98.4 % of pixels have alpha>0.5; worst held-out frames (very blurry, fast-rotation f832/f488/f824/f592/f544) have 79–91 %. This produces dark speckles at the borders / windows in those frames.
- **Final step was wall-clock limited** (16,088 of nominal 40,000); LR had decayed only to ~16 %. Holdout was still slowly improving (+0.1 dB over the last ~4k steps), so more time would give a small further gain, not a qualitative jump.
- **Not done:** LPIPS (unavailable), exposure compensation, anti-aliased rasterisation, MCMC densification, resolution down-sampling (kept native 640×480 throughout), camera-pose refinement (GT mocap used as-is).

## REPRODUCE

```powershell
$py = "$env:USERPROFILE\anaconda3\envs\graduation-cu124-o3d\python.exe"
# 1) caches + init point cloud (~5 s) — plain python
& $py temp/tum/splat/prep.py
# 2) train (~27.5 min on RTX 4060 Laptop 8 GB; needs MSVC on PATH for gsplat's JIT loader check → run_py.bat)
cmd /c "temp\tum\splat\run_py.bat temp\tum\splat\train_gs.py --max_steps 40000 --max_time 1650 --batch 4 --refine_start 500 --refine_stop 15000 --refine_every 100 --reset_every 3000 --save_every 2000 --max_gaussians 1300000 --tag main"
# 3) evaluate + novel views + bench on final model (~20 s) — plain python works (render_views preloads the compiled gsplat extension)
& $py temp/tum/splat/render_views.py both --model temp/tum/splat/model.pt
# 4) aggregate numbers + labelled sheets
& $py temp/tum/splat/make_report_assets.py
```
Training is seeded (0) but not bit-reproducible (cuDNN/gsplat atomics, wall-clock stop); the final step count may vary by a few dozen. `ckpt_main.pt` and `model.pt` are identical copies (319 MB each); `smoke.pt`, `live_snapshot.pt` are the lead's snapshots of earlier `ckpt_main.pt` states and were only read for the comparison table above.
