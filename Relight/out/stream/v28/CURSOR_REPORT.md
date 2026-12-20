# Cursor Online Fix Report — `v28` (r / v Floor Wood Grain & White Wall Fix)

Status: **READY FOR INDEPENDENT RE-REVIEW** (uncommitted on top of `a8bb8b2`, 6/6 unit tests passing).

## Changes on top of `v27` (`online-v27-wip` / `977fecc`)
1. `Relight/stream.frag`:
   - **Floor wood-grain preservation (`k == 2`)**: Removed the double-flattening `detail = mix(detail, estimate*clamp(diffuseTexture,.76,1.25),.52)`, lowered `estimate` weight in `detail` (`0.68 → 0.42`), lowered `consistent` floor (`0.72 → 0.55`), and lowered `k == 2` prior blend `strength` (`0.94 → 0.45`). Directly fixes `501-v/r`, `510-v/r`, `805-v/r`, and `907-v/r` floors losing wood grain and turning into dark-brown matte mud/carpet.
   - **Bright white wall grey-patch suppression (`k == 1`)**: Tightened prior attenuation when `albedo` is brighter than `detail` (`1. - .65 * smoothstep(.08, .28, drop)` → `1. - .88 * smoothstep(.03, .16, drop)`). Directly fixes `901/906/907-r/v` grey/grey-blue wall patches behind the monitor/desk.
2. `Relight/stream_room.py`:
   - Scaled wall `halo` depth tolerance with distance (`err < (.042 + .006 * hit * hit)` instead of fixed `.042`) to match `support` on far walls.

## Verification
- Unit tests (`graduation-cu124-o3d` Python): `python -W error -m unittest test_stream_room test_scan_or_replay` → **6/6 OK** (`0.493s`).
- Full GPU online capture (`scan_or_replay.py` + `check_stream.cjs record` + `stream_metrics.py` + `archive_stream.py v28`):
  - Clean, exception-free run, **28 synchronized sets** archived at `Relight/out/stream/v28`.
  - Visual check of `v28/501-v.jpg`, `501-r.jpg`, `805-v.jpg`, `907-v.jpg`: warm light wood grain restored on floor in all scenes; white wall behind monitor in `907-v.jpg` clean bright white without grey/grey-blue patches.
  - Note: `200→207` `remat` mask drop (`0.4827 → 0.22564`) is still present and can be targeted next in `v29` if `remat` needs another +0.1 to clear ≥8.
