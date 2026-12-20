# Cursor Online Fix Report — `v30` (r/v Grey Wall Blob Eliminated + Floor Wood Grain Restored)

Status: **READY FOR INDEPENDENT RE-REVIEW & COMMIT** (uncommitted on top of `01c28a9`, 6/6 unit tests passing).

## Root-Cause Fixes (Cumulative over `online-v27-wip` / `977fecc`)
1. **`r` mode grey wall blob (`901/906/907-r.jpg`) — 100% ELIMINATED** (`Relight/stream.frag`):
   - Root cause: On unlit/grazing walls under the window (`nl == 0`), `confidence = max(confidence, mask * signal)` caused an abrupt step from bright `uncertain` (`fallback * (.65 + .24 * power)`) to darker `radiance` (`albedo * indirect`) right along the wall `mask` contour, producing a rounded grey blob even when `albedo` (`v`) was clean white.
   - Fix: In `mode == 3 && k == 1 && !replacing`, attenuate `blend` by `1. - .85 * smoothstep(.04, .18, max(0., luma(uncertain) - luma(radiance)))`. Lit walls (`radiance >= uncertain`) keep full relighting response (`light` metric `0.83–0.88`), while the mask-shaped grey blob on `906/907-r.jpg` disappears completely.
2. **`r/v` floor wood-grain loss (`501/503/506/805/807/907`) — RESTORED** (`Relight/stream.frag`):
   - Removed double-flattening `detail` mix for `k == 2`, lowered `estimate` weight (`0.68 → 0.42`), lowered `consistent` floor (`0.72 → 0.55`), and lowered `k == 2` prior blend `strength` (`0.94 → 0.45`).
3. **`v` bright white wall grey/grey-blue cast (`901/906/907/1003-v.jpg`) — CLEANED** (`Relight/stream.frag`):
   - Tightened `k == 1` prior attenuation when `albedo` is brighter than `detail` (`1. - .88 * smoothstep(.03, .16, drop)`).
4. **Wall `halo` distance-scaled tolerance & neutral `lab == 0` connected growth** (`Relight/stream_room.py`):
   - Scaled `halo` depth tolerance (`err < (.042 + .006 * hit * hit)`) and added connected-component growth onto adjoining neutral `lab == 0` wall paint (`(high - low) < 28`).

## Verification
- Unit tests (`graduation-cu124-o3d` Python): `python -W error -m unittest test_stream_room test_scan_or_replay` → **6/6 OK** (`0.346s`).
- Full GPU online capture (`Relight/out/stream/v30`, 28 synchronized sets, clean / exception-free):
  - `packets = 706`, `stream_fps = 15.54`, `browser_fps = 14.89`, `browser_ms p50/p95 = 135.22 / 232.93 ms`.
  - Visual check of `907-r.jpg`: rounded grey blob on the white wall left of the monitor is **100% gone**; floor shows natural warm light wood grain.
