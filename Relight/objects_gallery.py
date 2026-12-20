"""Build objects_gallery.html: an interactive before/after gallery for the offline
object & material replacement previews under Relight/outputs/accept_*.

Run from the repo root (or Relight/):  python Relight/objects_gallery.py
The previews themselves are produced by window_preview.py / chair_preview.py /
cup_preview.py / desk_preview.py (see OBJECT_REPLACEMENTS.md); outputs/ is gitignored,
so re-run those scripts before opening the gallery on a fresh checkout.
"""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
OUT = HERE / 'outputs'

# (category id, title, description, [(output dir, button label, optional key frames)])
CATEGORIES = [
    ('window', '窗户 · 窗框改装 / 窗内百叶与罗马帘', 'window_preview：v3 窗扇平面由实测木框深度拟合——暖象牙白/石墨色包覆窗套 + 十字格/上亮窗（ivory cross 8/10 直觉 8、graphite transom 9/10 直觉 8 PASS）；v2 窗内帘（压线 PASS）：`--style single --blind walnut` 18 片倾斜胡桃木百叶（受光斜面/深下沿/亮缝透光/织带阴影）8.6/10 直觉 8、`--blind linen` 六折亚麻罗马帘（固定曲面织线/折痕/透光渐变、灰米色不过亮）8.5/10 直觉 8；两者共用 v3 刚性直边窗套（128 mm）、旧木横档被遮净、框&帘一起不透明切换（1182–1206 共 25 帧完整显示，其余 36 帧原图不变；切换为硬切无过渡）。strict 为保守诊断（不单独 PASS）。',
     [('accept_window_v3', '十字窗 · 象牙白（默认）', ['1185', '1190', '1196', '1198', '1200', '1203', '1208', '1210']),
      ('accept_window_v3_graphite', '上亮窗 · 石墨色', ['1185', '1196', '1198', '1200', '1203', '1208']),
      ('accept_window_v3_strict', '严格 --require-depth（保守诊断）', ['1190', '1191', '1196', '1198', '1200']),
      ('accept_window_blinds_v2_walnut', '窗内帘 · 胡桃木百叶 walnut v2（单扇窗·象牙白框）', ['1182', '1186', '1196', '1198', '1200', '1203', '1206', '1207']),
      ('accept_window_blinds_v2_linen', '窗内帘 · 亚麻罗马帘 linen v2（单扇窗·石墨框）', ['1182', '1186', '1196', '1198', '1200', '1203', '1206', '1207']),
      ('accept_window_blinds_v2_walnut_strict', '胡桃木百叶 · 严格诊断 v2（无帘面）', ['1191', '1196', '1198'])]),
    ('chair', '转椅 · 软包换面料 / 整椅三维模型', '软包 chair_preview v3：靠背 + 坐垫两段 clip 联合定位，青绿格纹 plaid / 铁锈斜纹 rust（降饱和、双尺度斜纹、渐暗滚边、相邻帧权重差 ≤0.2）；覆盖不足保留原椅；strict 不改进推断区。整椅 chair_model v1（压线 PASS）：程序化三维转椅——弧形竖槽靠背、坐垫、包覆扶手、底盘气杆、五爪腿+脚轮，棕色 saddle / 苔绿 moss 皮面，深度遮挡与地面接触；较大新椅覆盖旧椅（原场景旧椅仍在；渐出 560–563/688–690 有轻微叠影）。',
     [('accept_chair_v3_plaid', '青绿格纹 plaid v3（软包·默认）', ['540', '546', '552', '660', '666', '672', '684']),
      ('accept_chair_v3_rust', '铁锈斜纹 rust v3（软包·默认）', ['540', '546', '552', '660', '666', '672', '684']),
      ('accept_chair_v3_strict', '铁锈斜纹 · 严格 v3（软包·渐入）', ['534', '540', '545', '546', '548', '552', '666', '684']),
      ('accept_chair_v3_teal_strict', '青绿格纹 · 严格 v3（软包）', ['534', '540', '545', '546', '548', '666', '684']),
      ('accept_chair_model_saddle', '整椅 3D · 棕色皮面 saddle（整椅模型 v1）', ['540', '546', '552', '562', '666', '672', '688', '690']),
      ('accept_chair_model_moss', '整椅 3D · 苔绿皮面 moss（整椅模型 v1）', ['540', '546', '552', '562', '666', '672', '688', '690']),
      ('accept_chair_model_strict', '整椅 3D · 严格诊断（仅 556–563 局部靠背）', ['556', '558', '560', '563'])]),
    ('cup', '陶瓷杯 · 饮料罐 → 三维陶瓷杯', 'cup_preview v2：把黄色花盆左侧的蓝银饮料罐换成程序化陶瓷杯（杯沿/咖啡液面/可选环形把手/接触阴影），逐帧蓝色标签配准；strict 在缺测过多时整帧保留原物（640–649）。',
     [('accept_cup_v2_jade', '青釉 jade · 带把手（默认）', ['640', '646', '650', '660', '664', '666', '672', '684', '690', '700']),
      ('accept_cup_v2_coral', '珊瑚 coral · 无把手', ['640', '646', '660', '666', '672', '700']),
      ('accept_cup_v2_strict', '青釉 · 严格（640–649 保留原罐）', ['640', '646', '650', '666', '690', '700'])]),
    ('desk', '键盘桌面 · 木纹 oak / 灰石 slate / 三件同屏 / 整桌三维模型', 'desk_preview v4（压线 PASS）：世界平面锚定；oak 低饱和灰棕木纹+细纤维、slate 多尺度灰石颗粒+低反差矿脉与弱光泽；31 训练视角 5 mm 网格校正键盘/鼠标/纸张邻域；v4 用 3 px 邻域估算旧白桌面与深色物体混合，柔化键鼠亮边（轮廓混合推断 mixed_changes RGB 0,0,64），沿桌面法向镜像实测物件生成近似倒影（灰石略强），调整接触阴影/后缘倒角。oak/slate 默认与 scene（桌面 oak v4 + 椅 plaid v2 + 杯 jade v2）均 8.5/10、直觉 8 压线 PASS；strict 诊断档仅 679–689 改。整桌 desk_model v2（压线偏稳 PASS，基于桌面 v4）：55 mm 厚板 + 三抽柜（11–12 mm 暗缝、竖向染色木纹、黄铜/银灰圆柱支座拉手）+ 另一端落地侧板 + 内收底座与地面软接触阴影；oak/slate 均 8.9/10、直觉 8；较大新桌覆盖旧桌（原场景旧桌仍在、右侧板基本出画）；strict 诊断档不加结构。',
     [('accept_desk_v4_oak', '木纹 oak v4（默认）', ['640', '646', '650', '660', '666', '672', '684', '690', '700']),
      ('accept_desk_v4_slate', '灰石 slate v4（默认，低反差矿脉）', ['640', '646', '650', '666', '672', '684', '690', '700']),
      ('accept_desk_v4_scene', '同屏 scene：桌面 oak v4 + 椅 v2 + 杯 v2', ['640', '646', '660', '666', '672', '690', '700']),
      ('accept_desk_v4_slate_strict', '灰石 · 严格 v4（仅 679–689 改，诊断档）', ['678', '679', '684', '689', '690']),
      ('accept_desk_model_v2_oak', '整桌 3D · 木纹 oak（整桌模型 v2：三抽柜+侧板）', ['640', '646', '650', '652', '660', '666', '690', '700']),
      ('accept_desk_model_v2_slate', '整桌 3D · 灰石 slate（整桌模型 v2：三抽柜+侧板）', ['640', '646', '650', '652', '660', '666', '690', '700']),
      ('accept_desk_model_v2_strict', '整桌 3D · 严格诊断 v2（无新结构）', ['679', '684', '689', '690'])]),
]


def scan(directory: Path):
    rows = []
    for p in sorted(directory.glob('*-compare.png')):
        name = p.name[: -len('-compare.png')]
        frame = name.split('-')[0]
        rows.append((int(frame) if frame.isdigit() else 0, name))
    rows.sort()
    return [name for _, name in rows]


def main():
    cats = []
    for cid, title, desc, sets in CATEGORIES:
        out_sets = []
        for dirname, label, keys in sets:
            d = OUT / dirname
            names = scan(d) if d.is_dir() else []
            if not names:
                continue
            have = {n.split('-')[0] for n in names}
            frames = [{'name': n, 'frame': n.split('-')[0]} for n in names]
            out_sets.append({'id': dirname, 'label': label, 'frames': frames,
                             'keys': [k for k in keys if k in have]})
        if out_sets:
            cats.append({'id': cid, 'title': title, 'desc': desc, 'sets': out_sets})
    manifest = {'generated_from': 'Relight/outputs', 'categories': cats}
    html = HTML_TEMPLATE.replace('__MANIFEST__', json.dumps(manifest, ensure_ascii=False, separators=(',', ':')))
    (HERE / 'objects_gallery.html').write_bytes(html.encode('utf8'))
    print('wrote', HERE / 'objects_gallery.html', 'categories:', [(c['id'], len(c['sets']), sum(len(s['frames']) for s in c['sets'])) for c in cats])


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AR-REALM · Relight — 物品与材质替换画廊</title>
<style>
:root{--bg:#0d1115;--panel:#151b22;--panel2:#1c242e;--line:#2a3440;--txt:#e8edf2;--muted:#93a1af;--accent:#4fd1c5;--accent2:#f6ad55;--bad:#fc8181;--ok:#68d391}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.55 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
header{padding:22px 26px 10px;border-bottom:1px solid var(--line);background:linear-gradient(180deg,#121a22,#0d1115)}
h1{margin:0 0 6px;font-size:22px;letter-spacing:.3px}
h1 span{color:var(--accent)}
.sub{color:var(--muted);max-width:1050px;font-size:13px}
.wrap{max-width:1500px;margin:0 auto;padding:0 22px 40px}
.tabs{display:flex;flex-wrap:wrap;gap:8px;padding:16px 0 10px}
.tab{border:1px solid var(--line);background:var(--panel);color:var(--txt);padding:9px 15px;border-radius:999px;cursor:pointer;font-size:14px}
.tab:hover{border-color:var(--accent)}
.tab.on{background:var(--accent);color:#08201d;border-color:var(--accent);font-weight:650}
.desc{color:var(--muted);font-size:13px;margin:2px 0 12px;max-width:1250px}
.variants{display:flex;flex-wrap:wrap;gap:8px;margin:6px 0 10px}
.var{border:1px solid var(--line);background:var(--panel2);color:var(--txt);padding:7px 12px;border-radius:9px;cursor:pointer;font-size:13px}
.var:hover{border-color:var(--accent2)}
.var.on{background:#2b3a2f;border-color:var(--accent);color:#c6f6d5;font-weight:600}
.bar{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin:8px 0 12px}
.bar button{border:1px solid var(--line);background:var(--panel2);color:var(--txt);padding:6px 11px;border-radius:8px;cursor:pointer}
.bar button:hover{border-color:var(--accent)}
.bar input[type=range]{flex:1;min-width:200px;accent-color:var(--accent)}
.pos{font-variant-numeric:tabular-nums;color:var(--accent2);min-width:150px}
.chip{border:1px solid var(--line);background:#101820;color:var(--muted);padding:3px 9px;border-radius:999px;font-size:12px;cursor:pointer}
.chip.on{border-color:var(--accent2);color:var(--accent2)}
.stage{background:#05080b;border:1px solid var(--line);border-radius:14px;padding:10px;display:flex;justify-content:center;overflow:auto}
.stage img{max-width:100%;height:auto;border-radius:8px;image-rendering:auto}
.caption{display:flex;flex-wrap:wrap;gap:14px;align-items:center;margin:10px 0 4px;color:var(--muted);font-size:12.5px}
.badge{display:inline-block;padding:2px 8px;border-radius:6px;font-size:12px;border:1px solid var(--line);color:var(--muted)}
.note{margin-top:18px;padding:14px 16px;border:1px solid var(--line);border-radius:12px;background:var(--panel);color:var(--muted);font-size:12.8px}
.note b{color:var(--txt)}
.note a{color:var(--accent)}
.err{color:var(--bad);margin-left:8px}
kbd{border:1px solid var(--line);border-bottom-width:2px;border-radius:5px;padding:0 5px;background:#0b1117;font-size:11.5px;color:var(--txt)}
</style>
</head>
<body>
<header>
  <h1>AR-REALM · <span>Relight</span> — 物品与材质替换画廊</h1>
  <div class="sub">TUM RGB-D <code>freiburg1_room</code> 真实片段上的离线相机视角预览（<b>非在线流、非 3DGS 任意视角</b>；公开开发样本，非盲测）。并排对照图统一为 <b>左＝原始照片</b>，<b>右＝换装/替换结果</b>。</div>
</header>
<div class="wrap">
  <div class="tabs" id="tabs"></div>
  <div class="desc" id="desc"></div>
  <div class="variants" id="variants"></div>
  <div class="bar">
    <button id="prev">◀ 上一帧</button>
    <input type="range" id="slider" min="0" max="0" value="0">
    <button id="next">下一帧 ▶</button>
    <span class="pos" id="pos">—</span>
  </div>
  <div class="bar" id="keys"></div>
  <div class="bar">
    <button id="m-compare" class="mbtn">并排对照</button>
    <button id="m-rgb" class="mbtn">仅结果</button>
    <button id="m-mask" class="mbtn">掩码</button>
    <span class="err" id="err"></span>
  </div>
  <div class="stage"><img id="view" alt="preview"></div>
  <div class="caption"><span id="cap"></span><span class="badge">键盘：← → 换帧 · [ ] 换变体 · 1/2/3 切对照/结果/掩码 · G 跳下一组</span></div>
  <div class="note">
    <b>怎么来的：</b>窗框与窗内帘 <code>Relight/window_preview.py</code>；转椅软包 <code>Relight/chair_preview.py</code>、整椅三维模型 <code>Relight/chair_model.py</code>；饮料罐→陶瓷杯 <code>Relight/cup_preview.py</code>；键盘桌面 oak/slate v4 与三件同屏 <code>Relight/desk_preview.py</code>、整桌三维模型 <code>Relight/desk_model.py</code>。数据样本在 <code>temp/tum/samples/</code>，脚本与命令见 <a href="OBJECT_REPLACEMENTS.md">OBJECT_REPLACEMENTS.md</a>、<a href="WINDOW_PREVIEW.md">WINDOW_PREVIEW.md</a>、<a href="CHAIR_PREVIEW.md">CHAIR_PREVIEW.md</a>、<a href="CUP_PREVIEW.md">CUP_PREVIEW.md</a>、<a href="DESK_PREVIEW.md">DESK_PREVIEW.md</a>。<br>
    <b>局限：</b>这些是近似 3D/平面模型的<b>覆盖式</b>替换或换装（未补旧物后方背景、未接入在线流或 3DGS 查看器，光照/接触阴影为近似）；各档独立验收分数与逐项问题见 GitHub issue #1 与 <a href="OBJECT_REPLACEMENTS.md">OBJECT_REPLACEMENTS.md</a>（当前：窗框 v3 ivory 8/10 直觉 8、graphite 9/10 直觉 8；窗内帘 v2 胡桃木百叶 8.6/10 直觉 8、亚麻罗马帘 8.5/10 直觉 8；转椅软包 plaid v3 9/10 直觉 8、rust 默认/strict 8/10 直觉 8；整椅三维模型 saddle/moss 8.5/10 直觉 8；陶瓷杯 jade v2/coral v2 9/10 直觉 8；桌面 v4 oak/slate/scene 8.5/10 直觉 8；整桌三维模型 v2 oak/slate 8.9/10 直觉 8 —— 以上普通款均独立复评 PASS（多数压线）；各 strict 变体为保守诊断档（不单独 PASS）；范围/已知限制见 OBJECT_REPLACEMENTS.md（硬切过渡、渐出叠影、后沿白边、右侧板出画等）；桌面/窗框/杯各 strict 变体为保守诊断档（不单独 PASS）；整椅模型会遮挡更多背景、窗内帘与整桌模型待修未入画廊。<br>
    <b>提示：</b><code>outputs/</code> 不入库；新检出仓库请先按 OBJECT_REPLACEMENTS.md 运行对应脚本生成 <code>Relight/outputs/accept_*</code>，再运行 <code>python Relight/objects_gallery.py</code> 重建本页清单；经 <code>python Relight/serve.py</code> 打开 <code>http://127.0.0.1:8791/objects_gallery.html</code>。
  </div>
</div>
<script>
const MANIFEST = __MANIFEST__;
const $ = s => document.querySelector(s);
const state = {c:0,s:0,f:0,mode:'compare'};
function cat(){return MANIFEST.categories[state.c]}
function set(){return cat().sets[state.s]}
function frame(){return set().frames[state.f]}
function buildTabs(){
  const el=$('#tabs'); el.innerHTML='';
  MANIFEST.categories.forEach((c,i)=>{
    const b=document.createElement('button'); b.className='tab'+(i===state.c?' on':''); b.textContent=c.title;
    b.onclick=()=>{state.c=i;state.s=0;state.f=0;state.mode='compare';buildAll()}; el.appendChild(b);
  });
}
function buildVariants(){
  const el=$('#variants'); el.innerHTML='';
  cat().sets.forEach((s,i)=>{
    const b=document.createElement('button'); b.className='var'+(i===state.s?' on':''); b.textContent=s.label+(s.frames.length?' ('+s.frames[0].frame+'–'+s.frames[s.frames.length-1].frame+')':'');
    b.onclick=()=>{state.s=i;state.f=0;buildAll()}; el.appendChild(b);
  });
}
function buildFrameCtl(){
  const s=set(); const sl=$('#slider'); sl.max=Math.max(0,s.frames.length-1); sl.value=state.f;
  sl.oninput=()=>{state.f=+sl.value;update()};
  $('#prev').onclick=()=>{state.f=(state.f-1+s.frames.length)%s.frames.length;update()};
  $('#next').onclick=()=>{state.f=(state.f+1)%s.frames.length;update()};
  const k=$('#keys'); k.innerHTML='';
  s.keys.forEach(kk=>{
    let idx=s.frames.findIndex(x=>x.frame===kk); if(idx<0)return;
    const b=document.createElement('button'); b.className='chip'+(idx===state.f?' on':''); b.textContent='★ '+kk;
    b.onclick=()=>{state.f=idx;update()}; k.appendChild(b);
  });
  ['compare','rgb','mask'].forEach(m=>{
    const b=$('#m-'+m); b.onclick=()=>{state.mode=m;update()};
  });
}
function url(mode){
  const f=frame().name, id=set().id;
  return 'outputs/'+id+'/'+f+'-'+(mode==='mask'?'mask':mode==='rgb'?'rgb':'compare')+'.png';
}
function update(){
  const s=set(), f=frame(); const sl=$('#slider'); sl.max=s.frames.length-1; sl.value=state.f;
  $('#pos').textContent='帧 '+f.frame+'  ('+(state.f+1)+' / '+s.frames.length+')';
  const img=$('#view'); $('#err').textContent='';
  img.onerror=()=>{$('#err').textContent=' 图片未找到：'+url(state.mode)+'（请先生成 outputs/ 预览）'};
  img.src=url(state.mode);
  img.alt=s.label+' '+f.name+' '+state.mode;
  document.querySelectorAll('.mbtn').forEach(b=>b.style.borderColor='');
  $('#m-'+state.mode).style.borderColor='var(--accent)';
  document.querySelectorAll('#keys .chip').forEach((b)=>b.classList.toggle('on', b.textContent==='★ '+f.frame));
  $('#cap').innerHTML='<b style="color:var(--txt)">'+s.label+'</b> · '+f.name+' · '+(state.mode==='compare'?'左原图 / 右结果并排对照':state.mode==='rgb'?'仅结果（640×480）':'掩码：绿=有实测深度支持 · 蓝=缺测推断 · 红=前景保留（各脚本语义见对应 md）');
  syncHash();
}
function applyHash(){
  const q=new URLSearchParams(location.hash.replace(/^#/,''));
  if(q.get('cat')){const i=MANIFEST.categories.findIndex(c=>c.id===q.get('cat')); if(i>=0)state.c=i;}
  const co=MANIFEST.categories[state.c];
  if(q.get('set') && /^\d+$/.test(q.get('set')) && +q.get('set')<co.sets.length) state.s=+q.get('set');
  if(q.get('mode') && ['compare','rgb','mask'].includes(q.get('mode'))) state.mode=q.get('mode');
  if(q.get('f')){const k=co.sets[state.s].frames.findIndex(x=>x.frame===q.get('f')); if(k>=0)state.f=k;}
}
function syncHash(){
  try{history.replaceState(null,'','#cat='+cat().id+'&set='+state.s+'&f='+frame().frame+'&mode='+state.mode);}catch(e){}
}
function buildAll(){
  $('#desc').textContent=cat().desc;
  // Prefer the first highlighted key frame when entering a category/variant.
  const k0=set().keys && set().keys[0];
  if(k0 && state.f===0){const ki=set().frames.findIndex(x=>x.frame===k0); if(ki>=0)state.f=ki;}
  buildTabs(); buildVariants(); buildFrameCtl(); update(); syncHash();
}
window.addEventListener('keydown',e=>{
  if(e.target && e.target.tagName==='INPUT')return;
  const n=set().frames.length;
  if(e.key==='ArrowLeft'){state.f=(state.f-1+n)%n;update()}
  else if(e.key==='ArrowRight'){state.f=(state.f+1)%n;update()}
  else if(e.key==='['){state.s=(state.s-1+cat().sets.length)%cat().sets.length;state.f=0;buildAll()}
  else if(e.key===']'){state.s=(state.s+1)%cat().sets.length;state.f=0;buildAll()}
  else if(e.key==='1'){state.mode='compare';update()}
  else if(e.key==='2'){state.mode='rgb';update()}
  else if(e.key==='3'){state.mode='mask';update()}
  else if(e.key==='g'||e.key==='G'){state.c=(state.c+1)%MANIFEST.categories.length;state.s=0;state.f=0;state.mode='compare';buildAll()}
});
applyHash(); buildAll();
window.addEventListener('hashchange',()=>{applyHash(); buildAll();});
</script>
</body>
</html>
"""

if __name__ == '__main__':
    main()
