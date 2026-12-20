# v27 issue-frame RGB-D clips (from temp/tum/fr1_room_52full.npz, export_object_clip.py format)

Each clip: idx, rgb (RGB uint8 N,480,640,3), depth (uint16 mm), poses (c2w OpenCV), K, split. Public TUM fr1_room frames, for reproducing / inspecting the online v27 issues:
- online_195_215.npz: frames 195-215 (contains 200 and 206: remat 206 half-baked brick wall, 200->206 remat IoU 0.4725 / p95 74.33)
- online_495_515.npz: frames 495-515 (contains 501/510: wire bright edges fixed; r/v floor loses wood texture -> mud)
- online_800_812.npz: frames 800-812 (contains 806: r/v floor)
- online_896_910.npz: frames 896-910 (contains 901/906: grey wall blocks in r/v; remat brick left edge/cabinet side gap)
- online_1195_1210.npz: frames 1195-1210 (contains 1200/1203: temporal jumps)
The online pipeline is a full replay (scan_or_replay.py -> check_stream.cjs record); these clips are for inspecting raw RGB-D / local tests, not a drop-in input to scan_or_replay.
