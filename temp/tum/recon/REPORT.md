# TUM RGB-D fr1_room — offline fine reconstruction report

Date: 2026-12-19.  All scripts/logs/intermediates are in `temp/tum/recon/`; test renders are in `Relight/out/recon_test/`.
No files under `Relight/live*`, `Relight/live_viewer.html`, `Relight/live_scan.py` were touched.

## FINAL DELIVERABLES

| file | content |
|---|---|
| `temp/tum/recon/room_fine.npz` (**recommended**) | `V` f32 [836780,3], `F` u32 [1558432,3], `C` u8 [836780,3] (blended albedo), `N` f32 [836780,3] (Taubin-4 area-weighted normals), plus extra keys `C_tsdf`, `C_best`, `C_mean` |
| `temp/tum/recon/room_fine.ply` | binary PLY of the same mesh: `double x y z`, `double nx ny nz`, `uchar r g b`, face `list uchar uint` (62.9 MB). Verified by importing `Relight/dataset_mesh_to_live.py:read_ply` → V/F/C identical to npz (max diff 0) |
| `temp/tum/recon/room_fine_smooth.npz` (+ `.ply`) | same topology, Taubin-8 smoothed geometry (cleanest normals), `C = C_tsdf` (smoothest albedo), keys V,F,C,N,C_blend,C_best |
| `temp/tum/recon/room_fine_sharp.npz` | Taubin-2 geometry, `C = C_best` (single highest-weight sharpest view per vertex), keys V,F,C,N,C_mean,C_tsdf |
| `temp/tum/recon/final_export.json` | sizes, bboxes, licence-free metadata |

Final mesh numbers (identical topology for the 3 variants):
- vertices **836,780**, faces **1,558,432** (all triangles, validated index range), 474 connected components (≥60 faces or ≥0.002 m² kept)
- surface area **105.41 m²**
- bbox **[-4.758, -2.417, -5.274] .. [5.119, 2.593, 3.704]** m (includes far corridor/stairwell surfaces seen through the open door; the main room is inside ≈[-2.2,2.5]×[-2.1,0.6]×[-3.5,2.2])
- file sizes: `room_fine.npz` 48.8 MB, `room_fine.ply` 62.9 MB, `room_fine_smooth.npz` 46.3 MB, `room_fine_smooth.ply` 62.9 MB, `room_fine_sharp.npz` 46.3 MB
- normals: area-weighted from triangle winding, unit length, 0 zero normals (smooth variant 4 degenerate fallback normals)
- normals roughness (mean angle between vertex normal and its triangle normal / mean angle between adjacent face normals, median): raw 18.4° / 17.7° (10.4°) → Taubin-2 15.4° / 14.8° (8.3°) → Taubin-4 14.3° / 14.0° (7.75°) → Taubin-8 13.6° / 13.5° (7.2°). Displacement from raw: Taubin-4 mean 1.48 mm (p95 3.87 mm), Taubin-8 mean 2.11 mm (p95 5.42 mm).
- colour: `C_blend = round(0.5*C_tsdf + 0.5*C_mean_top4)`; `C_mean_top4` = per-vertex weighted mean of the 4 best views (weight = frame_sharpness² · local Sobel-magnitude sharpness (7×7) · (|cos|−0.1)² · distance factor, with saturation penalty, depth-tested |z−d|≤3 cm, bilinear RGB). 21,954 vertices without any projection sample fall back to TSDF colour. `C_best` = top-1 view.

## COORDINATE FRAME — confirmed identical to `temp/tum/fr1_room_52full.npz`
`assoc.py` re-associated raw `rgb.txt/depth.txt/groundtruth.txt` exactly like `Relight/tum_to_scene.py` (nearest depth ≤0.02 s, GT slerp, gravity alignment to +Y, centring with `--voxel 1/52`). Verification output:
`rgb 1362 depth 1360 pairs 1362 with gt+files 1362`; `pre-center check max rot diff 0.0`; `VERIFY vs fr1_room_52full.npz: N 1362 vs 1362, max pose rot diff 0.00e+00, trans diff 1.02e-04` (float32 rounding in npz save). `npz rgb[70]` vs raw PNG: max diff 0. `npz depth[70]` vs raw: max diff 0.8 mm (uint16 → float16 store). **T_lead_from_our_world = identity (4×4)**. The larger bbox than the 4.67×2.63×5.70 m p1–p99 extent is due to real stray/distant surfaces (door corridor, outside windows) and leftover far TSDF sheets, not a frame difference.
K = [517.3, 516.5, 318.6, 255.3], 640×480; depth m = raw PNG / 5000.

## PIPELINE (final path, timings on RTX 4060 Laptop 8 GB + 32 CPUs)
1. `assoc.py` — raw-PNG re-association & frame verification (0.7 s). `diag.py` — per-frame sharpness (Sobel/Laplacian), depth validity, camera speed; contact sheets in `Relight/out/recon_test/diag_*.jpg` (24.6 s).
2. `mv_filter.py --name mv6_a --voxel 0.006 --rule A` (91 s): multi-view depth consistency filter. Preloads all 1362 raw depth maps (float32, 0.25–5 m), for each pixel of frame i projects its 3D point into 8 reference frames (nearest cameras by pos+0.9·angle, excluding ±1) and counts agreement |d_j−z_c|≤2.5 cm and free-space contradictions d_j−z_c>5 cm. Rule A = keep (valid & support≥1 & contradiction==0): mean valid 0.757, kept 0.663 of image (87.6 % of valid pixels). Masks written to `mask_mv6_a.npy` (deleted after use; regenerate with mv_filter).
3. `run_tsdf.py --name mv14_a --voxel 0.014 --trunc-vox 4 --depth-trunc 5.0 --mask-npy mask_mv6_a.npy` (35 s): Open3D `ScalableTSDFVolume` RGB8, 1362 GT poses, extrinsic = inv(T_wc from assoc = fr1_room_52full frame), depth_scale 1000, sampling stride 4, unit 16; mesh extract 1 s → **927,524 verts / 1,676,719 faces, area 111.7 m²**.
4. `carve_color.py --mesh meshes/mv14_a.npz --name mv14_a --topk 4` (35 s, GPU): per-vertex multi-view depth test and top-4 sharpest-view colour accumulation; gives `C_mean`, `C_best`, support/violation counts.
5. `deliver.py` (11 s): drop unsupported vertices (28,248), remove degenerate faces, keep components ≥60 faces or ≥0.002 m² (10,488 → 474 comps), → **836,780 verts / 1,558,432 faces**; Taubin smoothing (λ=0.5, μ=−0.53) 2/4/8 iterations; normals; colour variants. Candidates in `cand/t{0,2,4,8}.npz`.
6. `export_final.py` (0.8 s): writes npz variants + binary PLY and validates PLY with `dataset_mesh_to_live.read_ply`.
7. `render_mesh.py` / `eval_mesh.py`: Embree `RaycastingScene` renders at dataset and novel poses, metrics vs original RGB/depth.

## EXPERIMENTS TRIED (why the final path was chosen)
- Naive full TSDF at 6 mm, raw depth, trunc 6 m: 11.89 M verts / 21.48 M faces, 244.9 m² (≈2× too much surface), 187 k components → very noisy. Render at f70/f300/f760/f1020: coverage 94.2–98.8 %, PSNR 13–17 dB, depth median error 2.2–4.0 cm, p90 16–54 cm.
- Frame-count test (`exp_range.py`, 6 mm): 1 frame → PSNR 32.8 dB, dz med 1.0 mm; 9 frames (66–75) → 28.3 dB, 3 mm; 30 frames → 24.0 dB, 6 mm; 150 frames → 21.2 dB, 11 mm; 1362 frames → 15.0 dB, 22 mm. Single-frame TSDF at f200/f900 is exact (39.1/35.3 dB, dz 0.8/1.2 mm) so integration/pose convention is correct; multi-view fusion degrades due to Kinect depth noise/flying pixels (edges) and motion artefacts, not pose convention. Worst views are f200/f300/f900/f1000 (fast rotation, window/ceiling/door regions).
- Depth filters `bilat`/`fly`/`bilat_fly` (joint bilateral + fly-pixel rejection, `run_tsdf.py`): small effect (med |Δ|≈1.1 mm, rejects <1 % pixels). Voxels 8/10/12 mm with filter: 4.19 M / 3.20 M / area 166–190 m² → still fat; 12 mm bilat_fly 130 s.
- Sharp-frame-only TSDF (`--min-ten 8000`: 554 frames; 11000: 204 frames) at 8/10 mm: worse (coverage 0.70–0.82, dz med 2.1–2.8 cm, PSNR 13.9–15.0 dB) → not used.
- Post-hoc visibility carving (`carve_color.py` + `finalize.py`, rules supp≥2 & violation ratio): after fixing the violation sign (free-space violation = measured depth BEHIND vertex = camera looked through), carving base6_raw kept 6.6–71 % of vertices depending on rule, but on the 10 mm mesh it removes the front half of the fat TSDF slab → biased back / patchy (rule r=0.0: coverage 0.66, dz med 6.1 cm, PSNR 12.5 dB; r=0.2: coverage 0.91, dz 1.78 cm, PSNR 14.5 dB) → **carving not used for the final variant** (left lead's earlier `final_mv10_r0.2` was this path; it is superseded by `room_fine.npz`).
- Multi-view depth filtering + voxel sweep (`mv_filter.py` masks, all 1362 frames): 6 mm → 7.66 M verts, 159 m²; 10 mm → 2.07 M verts, 3.75 M faces, 124.4 m²; 12 mm → 1.34 M verts, 2.41 M faces, 116.9 m²; **14 mm → 0.928 M verts, 1.68 M faces, 111.7 m²** (chosen; best size/accuracy balance, smooth). Metrics (15 frames evenly over trajectory, before final cleanup): dz med 1.63–1.64 cm, p90 9.0–9.9 cm, inlier<2 cm 0.60–0.62, <5 cm 0.82–0.84, coverage 93.6 %, coverage of depth-valid pixels 97.2 %. 10 mm was 16.3 mm / 98.5 cm; 10 mm + mask+carve worse. TSDF colour PSNR ~16.1–16.2 dB across these.
- Colour variants on the final cleaned mesh (18-frame eval: 30,70,100,200,300,400,500,600,700,760,800,900,1000,1020,1100,1200,1300,1355): `C_tsdf` 16.14 dB, `C_blend` 15.80 dB, `C_mean_top4` 14.82 dB, `C_best` 14.24 dB. PSNR is computed against the original (often motion-blurred / auto-exposed) frames, so sharper colour scores lower; visual inspection: `C_best`/`C_mean` look patchy/noisy on the bumpy surface (per-vertex frame switching + exposure differences), `C_tsdf` smooth/milky, `C_blend` keeps the clean base plus visible sharp detail (cables, papers, laptop screen) → chosen for `room_fine.npz`.

## FINAL VALIDATION (18-frame set; `eval_mesh.py` on room_fine.npz)
- coverage: mean 0.931 of all pixels; 0.969 of pixels with valid depth. Per-frame 0.575 (f200, window/ceiling holes) .. 0.999 (f1300); typical 0.92–0.99.
- colour PSNR (unlit vertex-colour raycast vs original RGB on hit pixels): mean 15.80 dB (f500 21.3, f700 18.4, f400 18.0, f800 17.9, f1300 17.4 dB; low f760 17.6 / f1200 13.0 / f300 13.1 / f1000 14.2 because those source frames are motion-blurred or missed). Smooth variant (TSDF colour): 16.14 dB.
- depth agreement at hit & depth-valid pixels: median |Δz| 1.64 cm, p90 9.1 cm, inlier<2 cm 0.607, <5 cm 0.841. Per-frame examples: f70 med 1.25 cm / p90 7.35 cm / PSNR 15.99 dB / coverage 0.994; f300 2.37 cm / 12.7 cm / 13.10 dB / 0.968; f760 2.11 cm / 31.8 cm / 17.61 dB / 0.773; f1020 1.67 cm / 13.3 cm / 13.88 dB / 0.990. Best frames: f400 (1.01 cm, PSNR 17.97), f1100 (0.78 cm), f1300 (0.98 cm), f500 (1.16 cm, PSNR 21.28).
- Novel views (`render_mesh.py --novel`, coverage of rendered pixels): midpoint pose 300↔305 0.955; orbits around f70 ±0.35 m 0.987/0.982; f300 0.933/0.950; f1020 0.936/0.988. Renders coherent.
- Renders in `Relight/out/recon_test/`: `final_f0070.png`, `final_f0300.png`, `final_f0760.png`, `final_f1020.png`, `final_novel_*.png` (7 novel views), `final_shade_f0070.png`, `final_shade_f1020.png`, depth maps `final_depth_f*.png`, `final_smooth_f*.png`, `final_smooth_novel_*.png`; originals/diagnostics `orig_f*.png`, `diag_*.jpg`, `depth_f*.png`, `mvfilter_f*.png`.

## KNOWN ISSUES / LIMITATIONS
- Colours are still soft (vertex colours of a 14 mm mesh, TUM RGB has heavy motion blur and exposure flicker). Sharpest-view colours are patchy because of per-frame exposure differences and sub-cm geometry offsets; proper fix would be per-frame exposure/white balance normalisation + texture atlas baking.
- Geometry is smooth but not photo-accurate: micro-relief on the desk is lost by 14 mm voxel + Taubin; large surfaces are slightly offset (median 0.9–1.6 cm on good frames); f200/f900/f1000 have 2–4 cm systematic offsets and p90 10–24 cm (ceiling/window/door regions, few or motion-blurred observations, GT/scan inconsistencies between passes).
- Holes: windows (depth sensor returns nothing/garbage on glass and overexposed panes) are open or ragged; f200 shows only 57 % coverage; f760 corridor partly missing; thin clutter / cables / monitor stands have holes and ragged silhouettes. 8,000+ small TSDF floaters removed; far corridor/stairwell surfaces extend bbox.
- Normals: computed from face winding via area-weighted accumulation; face winding from Open3D marching cubes was found partly inconsistent on the raw fat meshes (only ~62 % of vertices facing the camera at f70, 43 % at f760 before cleanup); after cleanup/Taubin, mean vertex-normal vs own-face-normal angle is ~14°, so if the viewer computes normals itself or uses two-sided lighting, good; `N` in npz is geometric, not TSDF-gradient normals.
- Runtime: final path re-runnable in ~2.5 min (mv_filter 91 s + run_tsdf 35 s + carve_color 35 s + deliver 11 s + export 1 s) plus diagnostics 25 s.

## SCRIPTS
`assoc.py`, `diag.py`, `run_tsdf.py`, `exp_range.py`, `consec.py`, `analyze.py`, `carve_color.py`, `finalize.py`, `mv_filter.py`, `deliver.py`, `export_final.py`, `render_mesh.py`, `eval_mesh.py` (all in `temp/tum/recon/`).
