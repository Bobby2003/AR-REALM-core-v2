const $=s=>document.querySelector(s), canvas=$('canvas'), status=$('aside'), mode=$('#mode'), power=$('#power');
const params=new URLSearchParams(location.search), modes=['c','t','v','r','remat','mask'];
if(modes.includes(params.get('mode')))mode.value=params.get('mode');
const gl=canvas.getContext('webgl2',{antialias:false,preserveDrawingBuffer:true});
if(!gl)throw Error(status.textContent='浏览器未启用 WebGL 2');
const program=gl.createProgram();
function shader(type,source,target=program){
  const s=gl.createShader(type);
  gl.shaderSource(s,source);gl.compileShader(s);
  if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(status.textContent=gl.getShaderInfoLog(s));
  gl.attachShader(target,s);
}
shader(gl.VERTEX_SHADER,`#version 300 es
void main(){gl_Position=vec4(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.,0.,1.);}`);
shader(gl.FRAGMENT_SHADER,await fetch('stream.frag',{cache:'no-store'}).then(r=>r.text()));
gl.linkProgram(program);
if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(status.textContent=gl.getProgramInfoLog(program));
gl.useProgram(program);
const loc=k=>gl.getUniformLocation(program,k);
const textures=[];
for(const [i,name] of ['photo','dataMap','brick','wood','past','pastDepth'].entries()){
  textures[i]=gl.createTexture();
  gl.activeTexture(gl.TEXTURE0+i); gl.bindTexture(gl.TEXTURE_2D,textures[i]);
  gl.uniform1i(loc(name),i);
  if(i<2||i>=4){
    for(const filter of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,filter,gl.NEAREST);
    for(const ax of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,ax,gl.CLAMP_TO_EDGE);
    if(i>=4)gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,null);
  }else{
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
    const img=await createImageBitmap(await fetch('tex_'+name+'.png').then(r=>r.blob()));
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,img);
    gl.generateMipmap(gl.TEXTURE_2D);img.close();
  }
}
// The photo textures swap every frame. Only the history slot interpolates.
const historySampler=gl.createSampler();
for(const filter of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.samplerParameteri(historySampler,filter,gl.LINEAR);
for(const ax of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.samplerParameteri(historySampler,ax,gl.CLAMP_TO_EDGE);
gl.bindSampler(4,historySampler);
// Read bit 7 from the same R8 texture as the object pass. A packet without
// labels must never inherit the last frame's wall, including after a reset.
gl.activeTexture(gl.TEXTURE9);gl.bindTexture(gl.TEXTURE_2D,gl.createTexture());
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
gl.texImage2D(gl.TEXTURE_2D,0,gl.R8,1,1,0,gl.RED,gl.UNSIGNED_BYTE,new Uint8Array([0]));
gl.uniform1i(loc('wallMask'),9);
// Local visibility volume. Integrate only the current and previous measurements.
const volume=new Uint8Array(128*80*128), voxel=.085;
let origin=null;
gl.activeTexture(gl.TEXTURE6);
gl.bindTexture(gl.TEXTURE_3D,gl.createTexture());
gl.texStorage3D(gl.TEXTURE_3D,1,gl.R8,128,80,128);
gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
gl.uniform1i(loc('occupancy'),6);
// Filter only the change introduced by rendering, guided by sensor colours.
const resolve=gl.createProgram(), buffer=gl.createFramebuffer();
gl.attachShader(resolve,gl.getAttachedShaders(program).find(s=>gl.getShaderParameter(s,gl.SHADER_TYPE)===gl.VERTEX_SHADER));
shader(gl.FRAGMENT_SHADER,await fetch('stream_resolve.frag',{cache:'no-store'}).then(r=>r.text()),resolve);
gl.linkProgram(resolve);
if(!gl.getProgramParameter(resolve,gl.LINK_STATUS))throw Error(status.textContent=gl.getProgramInfoLog(resolve));
gl.useProgram(resolve);
gl.uniform1i(gl.getUniformLocation(resolve,'lit'),7);
gl.activeTexture(gl.TEXTURE7);
gl.bindTexture(gl.TEXTURE_2D,gl.createTexture());
gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
gl.bindFramebuffer(gl.FRAMEBUFFER,buffer);
gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,gl.getParameter(gl.TEXTURE_BINDING_2D),0);
gl.bindFramebuffer(gl.FRAMEBUFFER,null);
gl.useProgram(program);
let bufferSize='';
function integrate(f,data,reset){
  const [a,b,c]=f.T,[fx,fy,cx,cy,w,h]=f.intr;
  if(reset||!origin||Math.abs(a[3]-origin[0]-64*voxel)>4||Math.abs(c[3]-origin[2]-64*voxel)>4){
    origin=[a[3]-64*voxel,b[3]-40*voxel,c[3]-64*voxel];volume.fill(0);
  }
  const ox=a[3]-origin[0],oy=b[3]-origin[1],oz=c[3]-origin[2];
  for(let i=0;i<volume.length;i++)if(volume[i])volume[i]--;
  if(f.good)for(let j=1;j<h;j+=5)for(let i=1;i<w;i+=5){
    const idx=(j*w+i)*4,z=(data[idx]+256*data[idx+1])*.001;
    if(z<.24||z>5.5)continue;
    const x=(i-cx)*z/fx,y=(j-cy)*z/fy;
    const X=Math.floor((a[0]*x+a[1]*y+a[2]*z+ox)/voxel);
    const Y=Math.floor((b[0]*x+b[1]*y+b[2]*z+oy)/voxel);
    const Z=Math.floor((c[0]*x+c[1]*y+c[2]*z+oz)/voxel);
    if(X>=0&&X<128&&Y>=0&&Y<80&&Z>=0&&Z<128){
      const at=X+128*(Y+80*Z);
      volume[at]=Math.min(255,volume[at]+38);
    }
  }
  gl.activeTexture(gl.TEXTURE6);
  gl.texSubImage3D(gl.TEXTURE_3D,0,0,0,0,128,80,128,gl.RED,gl.UNSIGNED_BYTE,volume);
  gl.uniform3fv(loc('origin'),origin);
}
const objects=$('#options')?await (await import('./objects_rt.js')).createObjects(gl,shader,draw):null;
let frame=null,paused=false,history=[],last=0;
function draw(){
  $('fieldset').hidden=mode.value!=='remat';
  power.disabled=!['remat','r'].includes(mode.value);
  if(!frame)return;
  gl.uniform3iv(loc('surfaces'),Array.from(document.querySelectorAll('fieldset input'),x=>Number(x.checked)));
  gl.uniform1i(loc('mode'),modes.indexOf(mode.value));
  gl.uniform1f(loc('power'),+power.value);
  const filter=['r','v','remat'].includes(mode.value);
  if(filter){
    const key=canvas.width+'x'+canvas.height;
    if(bufferSize!==key){
      gl.activeTexture(gl.TEXTURE7);
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,canvas.width,canvas.height,0,gl.RGBA,gl.UNSIGNED_BYTE,null);
      bufferSize=key;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER,buffer);
  }
  gl.drawArrays(gl.TRIANGLES,0,3);
  if(filter){
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);
    gl.useProgram(resolve);
    gl.drawArrays(gl.TRIANGLES,0,3);
    gl.useProgram(program);
  }
  if(objects){
    objects.render(frame,mode.value,+power.value);
    gl.useProgram(program);
  }
}
function report(){
  if(!frame)return;
  const age=Date.now()-frame.stamp, fps=history.length<2?0:(history.length-1)*1000/(history.at(-1)-history[0]);
  status.textContent=[frame.replay?'TUM 回放':'相机', '#'+frame.seq,paused?'已定格':age>1500?'输入停止 · 末帧':fps.toFixed(1)+' fps',frame.good?'':'跟踪丢失'].filter(Boolean).join('  ·  ');
}
async function read(url){
  const response=await fetch(url,{cache:'no-store'});
  if(!response.ok)throw Error('等待 RGB-D 数据');
  await readPacket(await response.arrayBuffer());
}
async function readPacket(buf){
  const len=new DataView(buf).getUint32(0,true);
  const f=JSON.parse(new TextDecoder().decode(new Uint8Array(buf,4,len)));
  if(frame?.stamp===f.stamp)return;
  const [fx,fy,cx,cy,w,h]=f.intr;
  const jpg=4+len+w*h*4,end=buf.byteLength-(f.objectBytes||0);
  const img=await createImageBitmap(new Blob([new Uint8Array(buf,jpg,end-jpg)],{type:'image/jpeg'}));
  if(objects){
    if(f.objectBytes)objects.upload(w,h,new Uint8Array(buf,end));
    gl.uniform1i(loc('wallMask'),f.objectBytes?8:9);
  }
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;gl.viewport(0,0,w,h);}
  const reuse=frame && !f.reset && frame.good && f.good && frame.replay===f.replay &&
    f.intr.every((x,i)=>x===frame.intr[i]) && f.seq>frame.seq && f.seq-frame.seq<12 &&
    f.stamp>frame.stamp && f.stamp-frame.stamp<350;
  gl.uniform1i(loc('reuse'),reuse?1:0);
  if(reuse){
    gl.uniform4iv(loc('previousKind'),Array.from({length:4},(_,i)=>frame.planes[i]?.[0]||0));
    gl.uniform3fv(loc('prevEye'),frame.T.slice(0,3).map(r=>r[3]));
    gl.uniformMatrix3fv(loc('prevRot'),false,[0,1,2].flatMap(i=>frame.T.slice(0,3).map(r=>r[i])));
  }
  for(let i=0;i<2;i++){
    [textures[i],textures[i+4]]=[textures[i+4],textures[i]];
    gl.activeTexture(gl.TEXTURE0+i+4);gl.bindTexture(gl.TEXTURE_2D,textures[i+4]);
    gl.activeTexture(gl.TEXTURE0+i);gl.bindTexture(gl.TEXTURE_2D,textures[i]);
  }
  gl.activeTexture(gl.TEXTURE0);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,img);img.close();
  gl.activeTexture(gl.TEXTURE1);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,w,h,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array(buf,4+len,w*h*4));
  gl.uniform4f(loc('intr'),fx,fy,cx,cy);
  gl.uniform3fv(loc('eye'),f.T.slice(0,3).map(r=>r[3]));
  gl.uniformMatrix3fv(loc('rot'),false,[0,1,2].flatMap(i=>f.T.slice(0,3).map(r=>r[i])));
  // The room fitter may still have its initial Y axis after a SLAM
  // reset. Use the measured floor for brick courses in that case.
  const up=f.objects?.up;
  const stale=f.objects?.floor&&up&&up.reduce((sum,v,i)=>sum+v*f.down[i],0)>-.94;
  gl.uniform3fv(loc('down'),stale?up.map(v=>-v):f.down);
  gl.uniform3fv(loc('lamp'),f.light);
  gl.uniform3fv(loc('env[0]'),f.env.flat());
  const planes=Array.from({length:4},(_,i)=>f.planes[i]||[0,0,0,0,0]);
  gl.uniform4fv(loc('eq[0]'),planes.flatMap(r=>r.slice(1)));
  gl.uniform4fv(loc('basis[0]'),planes.flatMap((r,i)=>f.basis?.[i]||r.slice(1)));
  gl.uniform3fv(loc('prior[0]'),planes.flatMap((r,i)=>f.reflectance?.[i]||[.34,.34,.34]));
  gl.uniform1f(loc('motion'),f.motion||0);
  gl.uniform4iv(loc('kind'),planes.map(r=>r[0]));
  integrate(f,new Uint8Array(buf,4+len,w*h*4),!frame||f.seq<=frame.seq||frame.replay!==f.replay||f.reset);
  frame=f;draw();
  if(objects&&window.objectCapture&&f.objects&&f.stamp>=performance.timeOrigin-1000){
    const keys=Object.keys(f.objects.anchors);
    if(keys.length&&(!window.lastObjectShot||f.seq-window.lastObjectShot>=17||
       keys.some(k=>!window.lastKeys.includes(k)))){
      window.lastKeys=keys;window.lastObjectShot=f.seq;
      const images={},snap=k=>{draw();images[k]=canvas.toDataURL('image/jpeg',.94).split(',')[1]};
      snap('materials');
      $('#seat').value=$('#table').value=1;snap('models');
      $('#seat').value=$('#table').value=0;
      $('#debug').checked=true;snap('mask');$('#debug').checked=false;
      mode.value='c';snap('c');mode.value='remat';draw();
      const controls=[...document.querySelectorAll('#options select')];
      const saved=controls.map(c=>c.value);
      window.tested??=new Set();
      const check=controls.filter(c=>!c.disabled&&!window.tested.has(c.id));
      if(check.length){
        controls.forEach(c=>c.value=0);snap('off');
        for(const c of check){
          c.value=1;snap(c.id);c.value=2;snap(c.id+'2');c.value=0;
          if(images[c.id]!==images.off&&images[c.id+'2']!==images[c.id])window.tested.add(c.id);
        }
        controls.forEach((c,i)=>c.value=saved[i]);draw();
      }
      window.objectCapture(JSON.stringify({seq:f.seq,stamp:f.stamp,images,objects:f.objects,err:gl.getError()}));
    }
  }
  if(params.get('movie')==='1'&&window.movieFrame&&f.stamp>=performance.timeOrigin-1000){
    const now=performance.now();
    const c=new Uint8Array(buf,jpg,end-jpg).toBase64();
    const remat=canvas.toDataURL('image/jpeg',.96).split(',')[1];
    window.movieFrame(JSON.stringify({seq:f.seq,stamp:f.stamp,now,c,remat}));
  }
  if(params.get('record')==='1'&&window.saveFrame&&f.stamp>=performance.timeOrigin-500){
    const group=Math.floor(f.seq/100);
    if(window.group!==group||window.needPair){
      window.needPair=window.group!==group;
      window.group=group;
      const current=mode.value, intensity=power.value;
      window.saveFrame(JSON.stringify({f,images:captures()}));
      mode.value=current;power.value=intensity;draw();
    }
  }
  history.push(performance.now()); if(history.length>60)history.shift();
  last=Date.now();report();
  requestAnimationFrame(()=>canvas.dispatchEvent(new CustomEvent('present',{detail:[f.seq,f.stamp,Date.now()]})));
}
async function tick(){
  if(!paused&&!document.hidden){
    try{await read(params.get('testStream')==='benchmark'?'out/objects_rt/'+(objects?'bench-on':'bench-off')+'/current.rgbd':
      objects&&params.has('testStream')?'out/objects_rt/scan/current.rgbd':
      params.get('movie')==='1'?'out/movie/scan/current.rgbd':'scan/current.rgbd')}catch(e){status.textContent=e.message;}
  }
  setTimeout(tick,paused||Date.now()-last>1500?180:12);
}
mode.onchange=power.oninput=$('fieldset').onchange=draw;
$('#pause').onclick=()=>{paused=!paused;$('#pause').textContent=paused?'继续':'定格';report()};
$('#full').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
onkeydown=e=>{
  if(e.key===' '){e.preventDefault();$('#pause').click()}
  if(e.key.toLowerCase()==='m'){mode.selectedIndex=(mode.selectedIndex+1)%mode.length;draw()}
};
setInterval(report,500);
function captures(){
  return Object.fromEntries(['c','t','v','r','remat','mask','off'].map(m=>{
      mode.value=m==='off'?'remat':m; power.value=m==='off'?0:1;
      draw();return [m,canvas.toDataURL('image/jpeg',.95).split(',')[1]];
    }));
}
if(params.get('audit')==='1'){
  window.loadAuditPacket=readPacket;
  window.capture=async n=>{
    await read('scan/sample'+Number(n)+'.rgbd');
    return Object.values(captures());
  };
}else tick();
