"""快速批量 STL 查看器：扫描目录下所有 mesh.stl，生成单页 HTML 网格（缩略图+指标）+ 点击 Three.js 3D 查看。

用法:
  python make_viewer.py [--root <目录>]        # 生成 viewer.html
  run_viewer.bat                                # 启动本地 http server + 打开浏览器
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

HTML_TMPL = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>STL 批量查看器</title>
<style>
  * { box-sizing: border-box; }
  body { margin:0; background:#14161a; color:#ddd; font-family:system-ui,-apple-system,"Segoe UI",sans-serif; }
  header { padding:14px 20px; background:#1d2026; border-bottom:1px solid #2c3038; position:sticky; top:0; z-index:10;
           display:flex; align-items:center; gap:16px; flex-wrap:wrap; }
  header h1 { font-size:17px; margin:0; font-weight:600; }
  header .meta { color:#8a93a3; font-size:13px; }
  header input { background:#252a32; border:1px solid #363d48; color:#ddd; padding:6px 10px; border-radius:6px; min-width:220px; }
  header select { background:#252a32; border:1px solid #363d48; color:#ddd; padding:6px; border-radius:6px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:14px; padding:16px; }
  .card { background:#1b1e24; border:1px solid #2a2f38; border-radius:10px; overflow:hidden; cursor:pointer;
          transition:transform .12s, border-color .12s; }
  .card:hover { transform:translateY(-2px); border-color:#4a90d9; }
  .card .thumb { width:100%; height:180px; object-fit:contain; background:#0d0f12; display:block; padding:6px; }
  .card .info { padding:9px 12px; }
  .card .name { font-size:13px; font-weight:600; color:#dbe4f0; word-break:break-all; }
  .card .stats { font-size:11.5px; color:#8a93a3; margin-top:4px; display:flex; gap:10px; flex-wrap:wrap; }
  .card .stats b { color:#b8c6da; font-weight:600; }
  .card .vote { display:flex; gap:8px; padding:0 12px 10px; }
  .card .vote button { flex:1; border:1px solid #363d48; background:#232830; color:#b8c6da; padding:6px 0;
                       border-radius:6px; cursor:pointer; font-size:13px; transition:all .12s; }
  .card .vote button:hover { border-color:#4a90d9; color:#fff; }
  .card.vote-good { border-color:#3aa85a; box-shadow:0 0 0 1px #3aa85a inset; }
  .card.vote-good .vote .good { background:#2a7a42; color:#fff; border-color:#3aa85a; }
  .card.vote-bad { border-color:#c04a4a; box-shadow:0 0 0 1px #c04a4a inset; }
  .card.vote-bad .vote .bad { background:#8a2a2a; color:#fff; border-color:#c04a4a; }
  header button { background:#2a5a8a; border:none; color:#fff; padding:7px 14px; border-radius:6px; cursor:pointer; font-size:13px; }
  header button:hover { background:#3570a8; }
  #modal { display:none; position:fixed; inset:0; background:rgba(0,0,0,.85); z-index:100;
           flex-direction:column; align-items:stretch; }
  #modal.show { display:flex; }
  #modal .bar { display:flex; align-items:center; gap:14px; padding:10px 16px; background:#1d2026; border-bottom:1px solid #2c3038; }
  #modal .bar .title { font-size:14px; font-weight:600; flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  #modal .bar button { background:#2a5a8a; border:none; color:#fff; padding:6px 14px; border-radius:6px; cursor:pointer; font-size:13px; }
  #modal .bar button:hover { background:#3570a8; }
  #modal .bar .hint { font-size:12px; color:#8a93a3; }
  #cv { flex:1; width:100%; display:block; }
  .empty { padding:60px; text-align:center; color:#8a93a3; }
</style>
</head>
<body>
<header>
  <h1>STL 批量查看器</h1>
  <span class="meta" id="meta"></span>
  <input id="search" placeholder="搜索组合名 / 标签..." />
  <select id="sort">
    <option value="name">按名称</option>
    <option value="tris">按三角数</option>
    <option value="rough">按粗糙度</option>
    <option value="speed">按耗时</option>
  </select>
  <select id="voteFilter">
    <option value="all">全部</option>
    <option value="good">👍 好</option>
    <option value="bad">👎 不好</option>
    <option value="none">未标记</option>
  </select>
  <span class="meta" id="voteCount"></span>
  <button id="exportGood">导出好模型</button>
</header>
<div id="grid" class="grid"></div>
<div id="modal">
  <div class="bar">
    <span class="title" id="mtitle"></span>
    <span class="hint">拖拽旋转 · 滚轮缩放 · 右键平移</span>
    <button id="mclose">关闭 (Esc)</button>
  </div>
  <canvas id="cv"></canvas>
</div>
<script src="lib/three.min.js"></script>
<script src="lib/STLLoader.js"></script>
<script>
const DATA = __DATA__;
// ===== 投票（好/不好）=====
const VOTE_KEY = 'stl_viewer_votes';
let votes = {};
try { votes = JSON.parse(localStorage.getItem(VOTE_KEY) || '{}'); } catch (e) { votes = {}; }
function saveVotes() { try { localStorage.setItem(VOTE_KEY, JSON.stringify(votes)); } catch (e) {} }
function setVote(name, v) {
  if (votes[name] === v) delete votes[name]; else votes[name] = v;
  saveVotes();
  render();
  updateVoteCount();
}
function updateVoteCount() {
  const g = Object.values(votes).filter(v => v === 'good').length;
  const b = Object.values(votes).filter(v => v === 'bad').length;
  document.getElementById('voteCount').textContent = '👍 ' + g + ' / 👎 ' + b;
}
const grid = document.getElementById('grid');
const search = document.getElementById('search');
const sortSel = document.getElementById('sort');
document.getElementById('meta').textContent = DATA.length + ' 个 STL';

let items = DATA.slice();
function render() {
  const q = search.value.trim().toLowerCase();
  const vf = document.getElementById('voteFilter').value;
  grid.innerHTML = '';
  items.forEach((d) => {
    if (q && !(d.name + ' ' + d.desc).toLowerCase().includes(q)) return;
    const v = votes[d.name];
    if (vf === 'good' && v !== 'good') return;
    if (vf === 'bad' && v !== 'bad') return;
    if (vf === 'none' && v) return;
    const card = document.createElement('div');
    card.className = 'card';
    const thumb = d.preview ? `<img class="thumb" loading="lazy" src="${d.preview}" alt="${d.name}">` :
      `<div class="thumb" style="display:flex;align-items:center;justify-content:center;color:#5a6270;font-size:12px">无预览图</div>`;
    card.innerHTML = `${thumb}<div class="info">
      <div class="name">${d.name}</div>
      <div class="stats">${d.desc ? '<span>'+d.desc+'</span>' : ''}
        <span>三角 <b>${d.tris ? d.tris.toLocaleString() : '?'}</b></span>
        <span>粗糙 <b>${d.rough !== undefined ? d.rough.toFixed(4) : '?'}</b></span>
        <span>耗时 <b>${d.speed !== undefined ? d.speed.toFixed(2)+'s' : '?'}</b></span>
        <span>体积 <b>${d.sizeKB ? d.sizeKB.toFixed(0)+'KB' : '?'}</b></span>
      </div>
      <div class="vote">
        <button class="good">👍 好</button>
        <button class="bad">👎 不好</button>
      </div></div>`;
    if (v === 'good') card.classList.add('vote-good');
    if (v === 'bad') card.classList.add('vote-bad');
    card.querySelector('.vote .good').onclick = (e) => { e.stopPropagation(); setVote(d.name, 'good'); };
    card.querySelector('.vote .bad').onclick = (e) => { e.stopPropagation(); setVote(d.name, 'bad'); };
    card.onclick = () => openViewer(d);
    grid.appendChild(card);
  });
  if (!grid.children.length) grid.innerHTML = '<div class="empty">没有匹配的 STL</div>';
}
search.oninput = render;
document.getElementById('voteFilter').onchange = render;
document.getElementById('exportGood').onclick = () => {
  const good = items.filter(d => votes[d.name] === 'good').map(d => ({
    name: d.name, tris: d.tris, rough: d.rough, speed: d.speed, path: d.path,
    desc: d.desc, sizeKB: d.sizeKB
  }));
  const blob = new Blob([JSON.stringify({ exportedAt: new Date().toISOString(), good }, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'good_models.json';
  a.click();
  URL.revokeObjectURL(a.href);
};
updateVoteCount();
sortSel.onchange = () => {
  const k = sortSel.value;
  items.sort((a, b) => {
    if (k === 'name') return a.name.localeCompare(b.name);
    const av = a[k] ?? 1e18, bv = b[k] ?? 1e18;
    return av - bv;
  });
  render();
};
render();

// ===== Three.js 3D 查看器 =====
let renderer, scene, camera, mesh, animId, resizeObs;
function openViewer(d) {
  const modal = document.getElementById('modal');
  modal.classList.add('show');
  document.getElementById('mtitle').textContent = d.name + '  |  ' + d.path;
  const canvas = document.getElementById('cv');
  if (renderer) { renderer.dispose(); }
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(window.devicePixelRatio || 1);
  const w = canvas.clientWidth || 1000, h = canvas.clientHeight || 700;
  renderer.setSize(w, h, false);
  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x14161a);
  camera = new THREE.PerspectiveCamera(45, w / h, 0.01, 100);
  scene.add(new THREE.AmbientLight(0xffffff, 0.65));
  const dl = new THREE.DirectionalLight(0xffffff, 1.2); dl.position.set(1, -2, 1); scene.add(dl);
  const dl2 = new THREE.DirectionalLight(0xffffff, 0.6); dl2.position.set(-1, 2, -1); scene.add(dl2);
  const loader = new THREE.STLLoader();
  loader.load(d.path, (geom) => {
    const mat = new THREE.MeshStandardMaterial({ color: 0xbfc7d4, roughness: 0.85, metalness: 0.05, side: THREE.DoubleSide });
    mesh = new THREE.Mesh(geom, mat);
    geom.computeBoundingBox();
    const bb = geom.boundingBox;
    const c = new THREE.Vector3(); bb.getCenter(c);
    const size = new THREE.Vector3(); bb.getSize(size);
    const maxd = Math.max(size.x, size.y, size.z) || 1;
    mesh.position.sub(c);
    scene.add(mesh);
    camera.position.set(maxd * 1.6, maxd * 1.1, maxd * 1.6);
    camera.lookAt(0, 0, 0);
    // 网格地面
    const grid = new THREE.GridHelper(maxd * 3, 20, 0x3a4250, 0x262c36);
    grid.position.y = -size.y / 2;
    scene.add(grid);
    animate();
  }, undefined, (e) => { alert('加载失败: ' + d.path + String.fromCharCode(10) + e); });
  const animate = () => {
    animId = requestAnimationFrame(animate);
    renderer.render(scene, camera);
  };
}

// 拖拽旋转
let dragging = false, last = null, rot = { x: 0, y: 0 };
document.getElementById('cv').addEventListener('mousedown', (e) => {
  if (!mesh) return;
  dragging = true; last = { x: e.clientX, y: e.clientY };
});
window.addEventListener('mousemove', (e) => {
  if (!dragging || !mesh) return;
  const dx = e.clientX - last.x, dy = e.clientY - last.y;
  last = { x: e.clientX, y: e.clientY };
  mesh.rotation.y += dx * 0.008;
  mesh.rotation.x += dy * 0.008;
});
window.addEventListener('mouseup', () => { dragging = false; });
document.getElementById('cv').addEventListener('wheel', (e) => {
  e.preventDefault();
  if (!camera) return;
  const s = 1 + Math.sign(e.deltaY) * 0.08;
  camera.position.multiplyScalar(s);
}, { passive: false });

function closeModal() {
  document.getElementById('modal').classList.remove('show');
  if (animId) cancelAnimationFrame(animId);
  animId = null; mesh = null;
}
document.getElementById('mclose').onclick = closeModal;
window.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeModal(); });
window.addEventListener('resize', () => {
  if (!renderer) return;
  const c = document.getElementById('cv');
  renderer.setSize(c.clientWidth, c.clientHeight, false);
  if (camera) { camera.aspect = c.clientWidth / c.clientHeight; camera.updateProjectionMatrix(); }
});
</script>
</body>
</html>
"""


def scan(root: Path):
    items = []
    for stl in sorted(root.rglob("mesh.stl")):
        d = stl.parent
        rel = d.relative_to(root).as_posix()
        item = dict(name=d.name, path=rel + "/mesh.stl", desc="", tris=None,
                    rough=None, speed=None, sizeKB=round(stl.stat().st_size / 1024, 1), preview=None)
        # 预览图
        for pn in ("mesh_preview.jpg", "mesh_preview.png"):
            if (d / pn).exists():
                item["preview"] = rel + "/" + pn
                break
        res = d / "result.json"
        if res.exists():
            try:
                j = json.loads(res.read_text(encoding="utf-8"))
                item.update(dict(tris=j.get("tris"), rough=j.get("roughness"),
                                 speed=j.get("t_calc_s", j.get("t_total_s")),
                                 desc=j.get("desc", "")))
            except Exception:
                pass
        items.append(item)
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE))
    args = ap.parse_args()
    root = Path(args.root)
    if not root.exists():
        root = HERE
    items = scan(root)
    print(f"[viewer] 找到 {len(items)} 个 mesh.stl（{root}）", flush=True)
    html = HTML_TMPL.replace("__DATA__", json.dumps(items, ensure_ascii=False))
    out = root / "viewer.html"
    out.write_text(html, encoding="utf-8")
    print(f"[viewer] 生成: {out}", flush=True)
    # 生成启动 bat
    bat = root.parent / "run_viewer.bat"
    bat.write_text(
        "@echo off\r\nsetlocal\r\ncd /d \"%~dp0\"\r\n"
        "echo ============================================================\r\n"
        "echo   STL BATCH VIEWER  -^> http://localhost:8123/viewer.html\r\n"
        "echo   Close this window to stop the server.\r\n"
        "echo ============================================================\r\n"
        "start \"\" http://localhost:8123/viewer.html\r\n"
        "\"C:\\Users\\Bobby2003\\anaconda3\\envs\\graduation-cu124-o3d\\python.exe\" -m http.server 8123\r\n"
        "pause\r\n", encoding="ascii")
    print(f"[viewer] 启动脚本: {bat}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
