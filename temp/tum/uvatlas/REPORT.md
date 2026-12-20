# Photo-texture atlas for TUM fr1_room fine reconstruction (`temp/tum/uvatlas/`)

Date: 2026-12-19. Author: subagent `uvatlas`. All scripts / logs / intermediates in `temp/tum/uvatlas/`; test renders in
`Relight/out/uvatlas_test/`. No camera opened; no files under `Relight/live*`, `Relight/live_viewer.html`, `Relight/live_scan.py` touched.

## DELIVERABLES (v2, regenerated in place after first viewer feedback)

| file | content |
|---|---|
| `temp/tum/uvatlas/room_uv.npz` | `V` f32 [965896,3], `F` u32 [1558432,3], `UV` f32 [965896,2] (three.js convention, v up / flipY=true), `C` u8 [965896,3] (copy of `room_fine.C` = C_blend), `N` f32 [965896,3], `atlas_file='room_atlas.jpg'`, `atlas_w=8192`, `atlas_h=4096`, `flipY=1`, `n_charts=4425`, `views_used` int32[263]. 52.5 MB |
| `temp/tum/uvatlas/room_atlas.jpg` | **primary atlas**, 8192×4096 RGB, JPEG q93 4:4:4, 8.40 MB |
| `temp/tum/uvatlas/room_atlas_4k.jpg` | half-res fallback 4096×2048, same UVs, JPEG q92, 2.46 MB |
| `temp/tum/uvatlas/room_atlas.png` | lossless PNG of the same atlas, 17.52 MB (optional, for exact colours) |
| `temp/tum/uvatlas/manifest.json` | sizes, counts, per-frame face counts, chart stats, trust/fallback stats, UV convention, texture settings |
| `temp/tum/uvatlas/chart_info.npz` | per-chart: view, nfaces, fallback faces, source rect, atlas position, pad/bleed, per-face chart id |
| `temp/tum/uvatlas/results_texf.json` | validation metrics (per-frame PSNR/sharpness, 18-frame aggregate, novel-view coverage, UV/atlas checks) |
| `Relight/out/uvatlas_test/texf_XXXX.png` | textured software renders at dataset frames 70, 300, 760, 1020, 1300 (640×480) |
| `Relight/out/uvatlas_test/basef_XXXX.png`, `cmpf_XXXX.jpg` | vertex-colour baseline and `[original | baseline | textured]` montages |
| `Relight/out/uvatlas_test/texf_novel_*.png`, `cmp_novel_*.jpg` | 7 novel poses (interp 300↔305, orbits around 70/300/1020) |
| `Relight/out/uvatlas_test/uvatlas_v2_sheet.jpg` | stacked montage of the 5 comparison frames (v2) |

Topology: source mesh 836,780 verts / 1,558,432 faces → seam-split **965,896 verts** (+129,116 duplicates, +15.4 %), **1,558,432 faces** (geometry unchanged, verified `V2[F2]==V[F]` max diff <1e-6).

### UV convention (three.js)
Source pixel centres are at integer `(u,v)` (OpenCV). For a face projected in its chart's source frame, atlas destination
texel centre = `(px+PAD) + (u-sx0)`, `(py+PAD) + (v-sy0)` (top-origin). Exported UV:
`u = dest_x_center / 8192`, `v = 1 - dest_y_center / 4096` — i.e. **GL/three.js v-up for `TextureLoader` default `flipY=true`**.
Sampling at a texel centre therefore corresponds to UV `(i+0.5)/W, 1-(j+0.5)/H`. Use `ClampToEdgeWrapping`, bilinear + mipmaps (anisotropy 4–8);
atlas has 8 px padding per rect + 8 px bleed, background texels filled with mean atlas colour `[124,109,111]` (no black/grey holes).

## PIPELINE (all reproducible, total ~45 s on RTX 4060 Laptop 8 GB)

1. **Keyframe unary scores** — `select_kf.py --kstride 5 --tag kf5` (14 s): 273 keyframes (0.17 s apart). For every one of the 1.56 M faces and every keyframe on GPU: project 3 verts + centroid + 3 inner barycentric points; depth test `|z-depth| <= 0.035 m` at all 7 samples → `vis ∈ {0..7}/7`, `inner ∈ {0..4}/4`; projected area px²; `|face normal · view dir|`; frame sharpness (`sharp_ten` percentile-normalised, squared) × local Sobel sharpness at centroid (bilinear); saturation penalty (centroid clipped → ×0.05; frame clipped-pixel fraction → `clip(1-2.5·sat, 0.08, 1)`; dark-frame mild penalty); border margin ≥2 px. Saved `scores_kf5.npy` float16 [273, 1558432] (851 MB).
2. **Graph-diffused view selection** — `smooth_select.py --tag kf5 --alpha 0.72 --iters 7 --min-faces 50 --save` (3 s): face adjacency from shared edges (4.55 M directed entries); 7 Jacobi iterations `S ← (1-α)S0 + α D⁻¹A S` per view on GPU; argmax → spatially coherent view labels; faces with no valid projection propagated from neighbours (0 left unresolved); connected components of equal-view faces = **charts**; tiny charts (<50 faces) merged into the dominant neighbouring chart (780 tiny charts remain, 10,220 faces, mostly already valid).
3. **Final-view metrics & trust** — `eval_views.py` (2.6 s) recomputes visibility/area/angle for the chosen view; `build_atlas.py` flags a face **trusted (photo texture)** iff raw unary > 0, vis ≥ 2/7, projected area ≥ 0.35 px², |cos| ≥ 0.10 and fully inside the source frame; otherwise **fallback (vertex colour C_blend)**. See "v2 fixes" below.
4. **Atlas build** — `build_atlas.py --atlas-w 8192 --atlas-h 4096 --pad 8 --bleed 8` (11 s): per-face projection into its chart's view; chart source rect = integer bbox; skyline packing sorted by rect height (4425 rects, used height 2515/4096 rows, padded area 20.07 M px² = 59.8 % of atlas); per-view **exposure/white-balance gain** (per-channel mean RGB over depth-valid pixels → global median `[138.9,124.7,128.0]`; gains 0.74–1.90, median 1.01); per chart: corrected source ROI placed in a local canvas, trusted triangles rasterised with `cv2.fillPoly(..., shift=4)` (sub-pixel), fallback triangles rasterised with flat per-face vertex colour; trusted photo overwrites fallback at shared edges; 8 rounds of 3×3 dilation bleed; remaining background filled with mean atlas colour; JPEG q93 4:4:4 + 4K half-res + PNG.
5. **Export** — seam vertex split on `(chart, original vertex)` keys; UV per unique pair; sanity asserts; `room_uv.npz`, `chart_info.npz`, `manifest.json`.
6. **Validation** — `validate_render.py` (≈35 s): loads only exported `room_uv.npz` + `room_atlas.jpg` from disk; Open3D `RaycastingScene` (Embree) from dataset poses, barycentric UV interpolation (perspective-correct 3-D barycentrics), bilinear atlas sampling; vertex-colour baseline from `C2`; 18-frame metrics; 7 novel poses; UV→atlas mapping audit.

## v2 CHANGES AFTER REAL-VIEWER FEEDBACK (lead screenshots `light5_g5c_t/r.png`)

Diagnosis of the reported "grey flat shards / dark slivers": the v1 atlas background was black and every UV triangle was covered by the mask,
so the flat patches were mostly **view-dependent appearance differences from far-away source views** (auto-exposure: frame mean luma 86–165, median-luma 75–195;
clipped-pixel fraction up to 37 % in keyframes 320/985/930; specular laptop/monitor screens) plus 4 px padding. v2 addresses both:
- **Every face is written in the atlas**: photo for trusted faces, flat per-face `C_blend` vertex colour for fallback faces. Atlas background outside charts is mean atlas colour (no black). Audit: bilinear 2×2 footprint of *all* 1,558,432 face centroids lies in written texels → **100.000 %**.
- **Larger padding/bleed**: 8 px + 8 px (was 4+4) → 16 px between neighbouring charts; mip levels up to ~3 are safe from bleed-in.
- **Exposure / white-balance normalisation** per used view to the global median mean RGB (removes flat grey/white walls caused by auto-exposure jumps).
- **Selection avoids blown-out frames**: frame clipped-fraction penalty (v2 chart used views changed; keyframes 985/320/930 no longer preferred for walls).
- **Fallback for unreliable faces** (raw unary = 0, vis < 2/7, area < 0.35 px², grazing < 0.10, clipped/outside): 519,845 faces (33.4 %) painted with vertex colour; these are thin/grazing/far faces — only **8.5 %** of the rendered pixels at f1020 and **6.3 %** at f70. This removes rainbow noise from occluded/edge-on views.
- Chart fix: isolated tiny charts no longer get label −1 (v1 had 2197 such singletons → now 0); charts 598,664 raw per-face → 4425.

## FINAL NUMBERS (v2)

- nV 836,780 → **965,896**; nF **1,558,432**; charts **4,425** (≥50 faces: 3,645 covering 99.3 % of faces; max 35,441 faces; median 160 faces among ≥50); 263 of 273 keyframes used as source views.
- Atlas **8192×4096** JPEG 8.40 MB; padded rect area 20.07 M px² (59.8 %); written texels after bleed 13.32 M (39.7 %); background 20.24 M px filled mean colour [124,109,111].
- Photo faces 1,038,587 (66.6 %); fallback vertex-colour faces 519,845 (33.4 %); projected triangles drawn 1,038,587 photo + 519,845 fallback; 0 charts with empty mask; faces fully inside source frame 99.76 % (clamped 0.24 %, mostly fallback).
- **Validation (18 dataset frames, hit pixels)**: coverage mean 0.929 (f70 0.994, f300 0.968, f760 0.773, f1020 0.990, f1300 0.999).
  - **Sharpness (mean Sobel magnitude on eroded hit region)**: textured **66.9** vs vertex-colour baseline **34.0** = **×1.96** (f1020: 81.6 vs 40.6 = ×2.01; original frame 45.0; f70 53.2 vs 28.2; f300 70.9 vs 36.7; f760 72.6 vs 37.7; f1300 70.9 vs 35.7). v1 was ×2.17 before fallback/exposure changes.
  - **PSNR vs original frame** (unlit): textured **13.92 dB** mean vs vertex baseline **15.81 dB** (f70 14.05 vs 15.99; f300 11.74 vs 13.10; f760 14.42 vs 17.61; f1020 11.80 vs 13.88; f1300 15.51 vs 17.48). PSNR is *not* a sharpness measure: the mesh is 1–2 cm smooth/offset vs depth, so pixel-exact photo texture at shifted geometry and exposure-normalised brightness is penalised. Where the source view is temporally close (|view−f1020| ≤ 10, 4.3 % of pixels) mean abs pixel error is 14.6 vs baseline 32.5; beyond 120 frames it is slightly worse (38 vs 34) → the atlas is a free-viewpoint texture whose consistency degrades when the viewer pose is far from all selected source views.
  - **UV→atlas audit**: from exported `UV` + reloaded JPEG: UV→atlas coordinate mapping median error 0.001 px (x and y); all face-centroid bilinear footprints in written texels; v1 raw-fidelity check (no gain): atlas(JPEG) vs source frame centroid MAD 2.91/255, median 1.6, 85 % within max-diff 8.
  - **Novel-view coverage** (textured): interp 300↔305 0.955; orbits f70 0.987/0.982; f300 0.933/0.950; f1020 0.936/0.988.

## CAVEATS / KNOWN LIMITATIONS
- **Free-viewpoint texture is not view-adaptive**: source views are chosen by sharpness, frontal angle, projected area and depth-tested visibility, not by temporal proximity to the viewer. At a dataset pose, a surface may be textured from a sharp view 200–800 frames away → local appearance mismatch (specular laptop/display reflections, subtle shading, seam steps) even though geometry is right. This is the residual of the "patchwork" look; it is inherent to a single static atlas without view-dependent blending.
- **Fallback faces** (33.4 % faces, ~6–9 % visible pixels at eval frames) show smooth vertex colour (C_blend) — less sharp, but chosen exactly where the chart's view is occluded/grazing/collapsed. Their atlas texels are flat per-triangle C_blend (adjacent values differ slightly, no holes).
- **Seams**: chart boundaries are hard edges between different source views; view-angle/exposure differ → visible discontinuities on strongly shaded/specular edges. 8 px bleed + mean background keeps them hole-free but no Poisson/gradient blending was done.
- **Motion blur / Kinect artefacts**: keyframes with fast rotation (f300 etc.) have directional blur; selection uses global Tenengrad² + local Sobel so sharper frames win where depth-consistent, but blurred source regions remain. Kinect depth holes (glass/window) and TSDF smoothness (14 mm voxel + Taubin) limit geometric alignment; thin structures at depth discontinuities can pick background colour from a source frame (e.g. bright window near frames/top wall).
- **Geometry unchanged** (no displacement, normals copied). `N` exported for convenience; viewer may compute normals.
- PNG/JPG colours: atlas is sRGB 8-bit; JPEG q93 4:4:4 adds small chroma ringing at chart borders (≤8 levels for 85 % texels in v1 check).
- Exposure normalisation means textured colours are globally white-balanced/exposure-matched, so the atlas will not match a particular raw frame's brightness exactly (~±5 %).

## SCRIPTS (all in `temp/tum/uvatlas/`)
`select_kf.py` (keyframe unary scores), `smooth_select.py` (graph diffusion + charts), `eval_views.py` (final-view metrics),
`build_atlas.py` (packing, rasterisation, bleed, exposure gains, vertex split, export), `validate_render.py` (software render + metrics),
plus earlier v1 scripts `select_views.py` (per-face single-best-view brute force, kept for reference), `smooth_select.py` intermediates (`scores_kf5.npy`, `view_final.npy`, `comp_final.npy`, `faces_final_metrics.npz`, `_raw_at_chosen.npy`, `frame_stats.npz`, `select_stats.json`).
Logs: `select_kf.log`, `build_atlas.log`, `validate_render.log`.

---

# v3 "SEAMLESS" (2026-12-19, in place: room_uv.npz / room_atlas.jpg / room_atlas_4k.jpg / room_atlas.png / manifest.json)
v2 backups kept as `room_uv_v2.npz`, `room_atlas_v2.jpg`, `room_atlas_4k_v2.jpg`, `room_atlas_v2.png`, `manifest_v2.json`, `results_texf_v2.json`, `build_atlas_v2.py`.
Geometry/UV layout identical to v2 (same 4,425 charts, same rects/packing, `UV` unchanged, nV 965,896, nF 1,558,432); only atlas texel colours + white balance changed.

## Why
Reviewer's #1 complaint on v2: "碎玻璃/三角拼贴" — hard per-chart view seams, far-view appearance patches, and 33.4 % fallback faces painted flat C_blend.

## Method (`blend_texels_v3.py` + `assemble_atlas_v3.py`, ~40 s total)
1. **Texel→3D**: numba barycentric rasteriser (`raster_chart`, eps=0.02) draws every chart triangle into its source-rect grid → per covered texel: face id + barycentrics → exact 3D point **P** on the smoothed mesh + face normal. **5,489,549 covered texels** (all 1,558,432 faces, including the former fallback faces — no flat-colour faces any more).
2. **Texel-wise multi-view photometric fusion on GPU**: all 273 keyframes scanned twice. A view contributes if P projects inside `[1,638]×[1,478]`, z∈[0.25,6] m and `|z-depth| ≤ 0.035 m`. Per-view colour = raw RGB × exposure/WB gain (per-frame mean RGB → median [138.9,124.7,128.0], gains 0.55–1.9 as v2). Weight:
   `w = [(0.04+q_frame²) · loc_sharp^1.3 · cos^1.5 · clamp(1.8/z,0.35,1.6) · frame_quality · luma_w]^β · clipw`, with β=2.2 (sharpness-peaked softmax-style weighting so the best view dominates but similar-quality views blend → crisp yet continuous), cos=(|n·(cam-P)|/dist−0.05)/0.95, frame_quality = clamp(1−sat_frac,0.25,1), clipw=0.04 for clipped samples.
   Pass 1: weighted mean & variance; pass 2: **Cauchy robust re-weighting** `gate²/(gate²+max_c(c−mean)²)`, `gate = max(20, 1.5σ)`.
   Because texel colour depends only on the 3D point P (not on the chart's primary view), neighbouring charts agree across boundaries — the hard chart seams of v2 disappear without a separate cross-chart feather step.
3. **No flat fallback / no unwritten texels**: 5,363,390 texels (97.70 %) have valid blended photo colour; the remaining 126,159 covered texels (2.30 %, no depth-consistent view: glass/window/flying pixels) plus all chart-rect gaps, the 8 px padding ring and the whole background are filled by **nearest written photo texel** (scipy `distance_transform_edt`, 28.19 M texels) and 2× 3×3 smoothing inside the filled regions. Written photo texels = 5,363,390 (15.98 % of atlas); non-written = 28,190,942 (84.02 %), all photo-derived. Zero flat C_blend polygons, zero black/grey background, zero unwritten-in-UV texels.
4. **White balance / colour cast**: blended mean over written texels before gain = **[132.11, 116.85, 118.85]**. Global per-channel gain with soft highlight shoulder (knee 224, `y=224+31·tanh((x−224)/31)` above knee; **0 texels hard-clipped at 255**, 25.4 % of texels touch the shoulder): **gains R ×1.1568, G ×1.2306, B ×1.1569** → atlas written-texel mean **[150.87, 140.74, 134.89]** (target atlas-space [151.0,141.0,135.0]).
   Calibration: dataset reference frame (f1020) mean is [143.2,135.9,137.3]; because only ~99 % of rendered pixels hit and coverage is not uniform over atlas texels, the atlas-space target was chosen so that the **rendered f1020 mean = [143.3,136.3,137.4] on hit pixels (all pixels [141.9,134.9,136.0]) vs original [142.5,135.3,136.8] hit / [143.1,135.9,137.5] all** — the pink cast of v2 (R+5, G−3.6) is removed (Δ ≤ +1.0/−0.6 at f1020).
5. Save `room_atlas.jpg` (8192×4096 RGB JPEG q93 4:4:4, **8.15 MB**), `room_atlas_4k.jpg` (4096×2048, 2.77 MB), `room_atlas.png` (lossless, 25.2 MB); `room_uv.npz` V,F,UV,C,N unchanged + version `v3-seamless-2026-12-19`; manifest updated (`v3_seamless`, `v3_validation`). JPEG reload fidelity on written texels: MAD 2.19/255, p95 7.0.

## v3 validation (software Embree render, reloaded exported files, same 18 frames)
- **Sharpness (Sobel mean, eroded hit region): textured 68.1 vs vertex-colour 34.0 = ×2.01** (v2 was 66.9 = ×1.96; v1 74.1 = ×2.17). Per saved frame: f70 60.0 vs 28.2 (×2.13), f300 70.2 vs 36.7 (×1.91), f760 74.7 vs 37.7 (×1.98), f1020 80.3 vs 40.6 (×1.98), f1300 67.3 vs 35.7 (×1.88).
- **PSNR vs original (unlit, hit pixels)**: 18-frame mean 13.38 dB (v2 13.92, baseline 15.81) — lower than v2 mainly because the globally balanced atlas is brighter than dark source frames (e.g. f70/f1300); at f300 13.14 vs baseline 13.10 (now ≥ baseline), f1020 12.36 vs 13.88, f70 13.35 vs 15.99, f760 14.07 vs 17.61, f1300 15.14 vs 17.48. PSNR is not a perceptual/seam metric.
- Coverage mean 0.929, unchanged; novel-view coverage 0.933–0.988; UV→atlas coordinate mapping median error 0.001 px (UVs unchanged).
- Rendered colour means at saved frames (hit / whole): f1020 [143.3,136.3,137.4]/[141.9,134.9,136.0] (orig [142.5,135.3,136.8]/[143.1,135.9,137.5]); f70 [140.8,129.9,127.3] vs orig [116.8,102.4,105.0] (dark source frame – atlas is exposure-normalised); f300 [145.2,135.1,128.6] vs [156.2,141.6,145.2]; f760 [151.7,139.5,130.8] vs [132.0,112.7,112.5]; f1300 [153.7,146.6,143.3] vs [132.3,122.4,126.5].
- Previews: `Relight/out/uvatlas_test/texf_XXXX.png`, `basef_XXXX.png`, `cmpf_XXXX.jpg`, `uvatlas_v3_sheet.jpg` (v3), `texf_novel_*`, `cmp_novel_*`; metrics `results_texf.json`.

## v3 caveats
- Multi-view fusion with sharpness-peaked weights (β=2.2) keeps Sobel sharpness at v2 level (×2.0), but blending several views under 1–2 cm geometry error produces soft halos/"double-exposure" edges around thin objects (monitor bezels, cables, door frames) and slight colour desaturation on clutter compared with the crisp-but-patchy v2 single view. β=2.2 was chosen after β=1.0 gave only ×1.53 sharpness (too soft/ghosty); larger β approaches v2's patchwork again.
- Brightness is globally normalised: dark source frames (f70, f1300) render brighter than their originals, bright frames (f300) slightly darker; fine detail in blown-out windows is still white/irregular (depth holes, EDT-filled).
- 2.30 % of covered texels had no depth-consistent view and are nearest-photo inpainted (no flat polygons; slightly smeared at large holes e.g. window panes).
- Face normals are geometric (winding-agnostic |cos|), geometry unchanged (14 mm voxel + Taubin).
- Scripts: `blend_texels_v3.py` (rasterise + GPU fusion → `_v3_blend_cache.npz`, 28 s), `assemble_atlas_v3.py` (white balance, EDT fill, save images/manifest, 14 s). Logs: `blend_texels_v3.log`, `assemble_atlas_v3.log`, `validate_render.log`; stats `_v3_blend_stats.json`, `_v3_atlas_stats.json`.

---

# v4 "ADAPTIVE" (2026-12-19, in place; version string `v4-adaptive-2026-12-19`)
v3 backups: `room_uv_v3.npz`, `room_atlas_v3.jpg`, `room_atlas_4k_v3.jpg`, `room_atlas_v3.png`, `manifest_v3.json`, `results_texf_v3.json`, `REPORT_v3.md`, `uvatlas_v3_sheet_backup.jpg`. v2 backups also kept.
`room_uv.npz` V/F/UV/C/N unchanged (same 4,425 charts, nV 965,896, nF 1,558,432, UV identical); only atlas image + metadata changed.

## Goal (from G5-D4 review)
v3 removed shards/seams/flat fallback and fixed WB, but reviewer's new #1 complaint was soft-focus / double-exposure halos / watercolour feel at edges (monitor bezel, cables, window frame, laptop keys/screen). v4 targets: **sharp like v2's best patches at edges, continuous like v3 on flats, no shards/seams/fallback**.

## Method (`blend_texels_v4.py --stage pre|final`, `assemble_atlas_v4.py`, ~45 s total)
1. **Per-texel geometry**: numba barycentric rasteriser → 5,489,549 covered texels with exact 3D point P + face normal (`_v4_geom.npz`).
2. **Pass A (broad, cached `_v4_passA.npz`, 15 s)**: all 273 keyframes, depth-test `|z−depth| ≤ 0.032 m`, **depth-residual Gaussian weight `exp(−(z−depth)²/σ_d²)`, σ_d = 0.012 m** (suppresses views where the measured depth disagrees with the texel's 3D point → reduces parallax ghosting); broad exponent 1 → weighted mean1, inter-view colour std **σ1** (disagreement), **top-view Sobel gradient magnitude** (sampled in the view that currently has the largest weight), top-weight share, robust gate `max(20,1.5σ1)`.
   Pass-A stats: σ1 p10/50/90/95 = 1.2/13.6/41.3/52.0; top-view gradient p10/50/90/95 = 5.1/19.0/127.3/204.9.
3. **Edge indicator** per texel: `edge = max(clamp((top_grad−14)/42,0,1), 0.9·clamp((σ1−10)/26,0,1))` → mean 0.468, 44.2 % texels >0.5, 34.9 % >0.75, 58.5 % >0.25 (edges/clutter get high γ; flat walls/desk stay at low γ).
4. **Pass B — adaptive exponent fusion (12 s/view-set)**: `γ(texel) = γ_flat + (γ_edge − γ_flat)·edge` (epow 1); weight `w_i = (8·base_score_i)^γ · clipw_i · exp(−(z−depth)²/σ_d²) · Cauchy_i(mean1, gate1)`, `base_score = (0.04+q²)·loc_sharp^1.3·cos^1.5·clamp(1.8/z,0.35,1.6)·frame_quality·luma_w`; colour = Σw c / Σw. At edges γ→12 → essentially the single strongest depth-consistent view (crisp like v2); on flats γ=2.2 → multi-view average (smooth like v3). Colour still depends only on 3D point P → continuous across chart boundaries. Valid 5,384,372 / 5,489,549 texels (98.08 %); 105,177 holes (1.92 %) filled by EDT nearest written photo texel together with chart-rect gaps, 8 px padding and background (28,170,060 non-written texels, 100 % photo-derived, no flat fallback faces).
5. **White balance preserved**: per-frame exposure gains (as v2/v3) + global per-channel gain with soft shoulder (>224; 0 hard-clipped texels): blended mean before `[132.01,116.79,118.45]` → gains **R ×1.1620, G ×1.2402, B ×1.1677** → atlas written-texel mean `[150.61,140.84,134.98]`; calibrated atlas-space target `[151,141,135]`. Rendered f1020 mean = **hit [143.94,137.31,138.63] / all [142.51,135.95,137.26]** vs original hit [142.50,135.25,136.75] / all [143.15,135.95,137.45] → WB/pink-cast fix retained (Δ ≤ ~1.9 R, ~2.1 G, ~1.9 B hit; ≤ 0.7 all).

## β / adaptive-γ sweep (quick_eval: 5 frames 70/300/760/1020/1300, reloaded JPEG atlas, Embree + bilinear UV)

| atlas | Sobel mean (×base) | edge grad on original top-10 % edge pixels (×base) | strong-edge grad (top-5 % rendered) | PSNR vs orig. |
|---|---|---|---|---|
| v2 (single view/chart) | 69.8 (×1.95) | 132.1 (×2.01) | 434.8 | 13.50 |
| v3 (uniform β=2.2) | 70.5 (×1.97) | 122.6 (×1.86) | 371.7 | 13.61 |
| A: flat 2.6 / edge 9.0 | 85.6 (×2.39) | 147.8 (×2.24) | 441.9 | 13.19 |
| B: flat 3.0 / edge 9.0 | 85.7 (×2.40) | 148.0 (×2.25) | 442.1 | 13.19 |
| C: flat 3.5 / edge 10.0 | 86.9 (×2.43) | 149.9 (×2.28) | 447.2 | 13.15 |
| **D: flat 2.2 / edge 12.0 (chosen)** | **88.2 (×2.46)** | **152.7 (×2.32)** | **455.5** | 13.10 |

All adaptive candidates beat v2/v3 on edge sharpness; the dominant gain comes from the depth-residual Gaussian (σ_d=12 mm) + high γ at edges. D is chosen: highest sharpness & edge acutance (exceeding v2 on both), lowest γ on flats (keeps v3 smoothness), PSNR cost 0.4 dB vs v2. A–D differ little; D's edge γ=12 makes edges single-view crisp while flats remain β=2.2 averaged.

## v4 full validation (validate_render.py: 18 dataset frames, reloaded room_uv.npz + room_atlas.jpg, Embree)
- **Sharpness (Sobel mean on eroded hit region): textured 84.8 vs vertex-colour 34.0 = ×2.50** (v3 68.1 = ×2.01; v2 ≈66.9 = ×1.96). Per saved frame: f70 79.4 vs 28.2 (×2.82), f300 88.2 vs 36.7 (×2.40), f760 83.1 vs 37.7 (×2.20), f1020 107.6 vs 40.6 (×2.65), f1300 82.6 vs 35.7 (×2.31). Original frames: 31.6/36.7/40.3/45.0/40.6.
- **PSNR vs original (unlit, hit pixels)**: 18-frame mean **12.94 dB** (v3 13.38, v2 13.92, baseline 15.81). Drops because sharpened texture/high-frequency detail does not pixel-align with original frames (geometry 1–2 cm smooth) and atlas is globally exposure-balanced; f300 12.73 (≈baseline 13.10), f1020 11.83 (v2 11.80, v3 12.36), f760 13.77 (v2 14.42), f1300 14.72 (v3 15.51), f70 12.48 (v3 13.35).
- Coverage mean 0.929 (f70 0.994, f300 0.968, f760 0.773, f1020 0.990, f1300 0.999); novel-view coverage unchanged 0.933–0.988; UV→atlas mapping median error 0.001 px (UVs unchanged); JPEG reload MAD 2.46/255 on written texels (p95 8.0).
- Rendered colour means (hit / all) vs original: f1020 [143.94,137.31,138.63]/[142.51,135.95,137.26] vs [142.50,135.25,136.75]/[143.15,135.95,137.45]; f70 [138.9,128.1,125.4] vs [116.8,102.4,105.0] (exposure normalised); f300 [144.9,135.3,128.7] vs [156.3,141.6,145.2]; f760 [151.4,139.1,130.3] vs [132.0,112.7,112.5]; f1300 [153.1,146.3,143.1] vs [132.3,122.4,126.5].
- Previews: `Relight/out/uvatlas_test/uvatlas_v4_sheet.jpg` (original | vertex baseline | v4 textured for f70/300/760/1020/1300), `uvatlas_v234_f1020.jpg` (v2 | v3 | v4 at f1020), `texf_XXXX.png`, `cmpf_XXXX.jpg`, novel `texf_novel_*`; metrics `results_texf.json`.

## v4 files / sizes
`room_uv.npz` 52.51 MB (V,F,UV,C,N unchanged + version `v4-adaptive-2026-12-19`), `room_atlas.jpg` 8192×4096 q93 4:4:4 **8.80 MB**, `room_atlas_4k.jpg` 2.94 MB, `room_atlas.png` 26.08 MB, `manifest.json` 0.04 MB (`v4_adaptive`, `v4_validation`, `sweep`). Scripts: `blend_texels_v4.py` (stages pre/final), `assemble_atlas_v4.py`, `quick_eval.py`, `validate_render.py`. Intermediate: `_v4_geom.npz` (P,N per texel), `_v4_passA.npz` (mean1, σ1, top_grad, share, edge, gate1), `_v4_blend_cache.npz` (= candidate D), logs `blend_texels_v4_pre.log`, `assemble_atlas_v4.log`, `validate_render.log`.

## v4 caveats
- Sharpness gain at edges relies on single-view dominance there: some thin occlusion edges can switch source view across adjacent texels (fine-grained rather than the old big chart patches); no large shards/seams observed in software renders or the f1020/novel previews.
- Ghosting/watercolour reduced but not zero on reflective/occluded surfaces (monitor/laptop screens, window frames, cables over busy background) where depth test & robust gate cannot disambiguate 1–2 cm geometry error; PSNR vs original decreased vs v3 because the result is crisper/higher-frequency and globally brighter than dark source frames.
- 1.92 % covered texels had no depth-consistent view (after tightened τ=0.032 + Gaussian σ_d=12 mm) and are nearest-photo EDT inpainted (winning texels rose from 15.98 % to 16.05 % of atlas).
- White balance: atlas written-texel mean is brighter than the dataset frame mean (by design of the render-calibrated target); rendered f1020 mean matches the original frame mean within ~1–2 levels.
