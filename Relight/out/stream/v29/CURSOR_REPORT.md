# Cursor Online Fix Report — `v29` (r / v Floor Wood Grain + White Wall + Neutral Wall Growth)

Status: **READY FOR INDEPENDENT RE-REVIEW** (uncommitted on top of `a8bb8b2`, 6/6 unit tests passing).

## Changes on top of `v27` (`online-v27-wip` / `977fecc`)
1. `Relight/stream.frag`:
   - **Floor wood-grain preservation (`k == 2`)**: Removed double-flattening `detail` mix, lowered `estimate` weight (`0.68 → 0.42`), lowered `consistent` floor (`0.72 → 0.55`), and lowered `k == 2` prior blend `strength` (`0.94 → 0.45`). Restores real light wood grain in `501/503/509/805/806/906/907` `r/v`.
   - **Bright white wall grey-patch suppression (`k == 1`)**: Tightened prior attenuation when `albedo` is brighter than `detail` (`1. - .88 * smoothstep(.03, .16, drop)`). Cleans up grey/grey-blue wall patches in `901/906/907/1003` `r/v`.
2. `Relight/stream_room.py`:
   - Scaled wall `halo` depth tolerance with distance (`err < (.042 + .006 * hit * hit)`) and added connected-component growth onto adjoining neutral `lab == 0` wall paint (`(high - low) < 28`) on the same fitted wall plane.

## Verification
- Unit tests (`graduation-cu124-o3d` Python): `python -W error -m unittest test_stream_room test_scan_or_replay` → **6/6 OK** (`0.484s`).
- Full GPU online capture (`Relight/out/stream/v29`, 28 synchronized sets, clean / exception-free):
  - `206` mask `0.22564 → 0.27435` (`material 0.2191 → 0.2678`), `503/509` `0.6420 / 0.6599`, `701/709` `0.0971 / 0.0911`, `1001/1006` `0.2267 / 0.2155`, `1201/1207` `0.1429 / 0.1357`.
  - Visual check: `v28/v29` floors restore warm light wood grain in `r/v`, `906/907` white wall is clean bright white, `906-remat` brick wall + wood floor is coherent.
