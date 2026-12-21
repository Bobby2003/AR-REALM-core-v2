// WebGL object surfaces and closed three-dimensional mesh primitives, in metres.
const $=s=>document.querySelector(s);
const groups=[
 ['desk','桌子',['top','桌面','橡木','青石'],['table','整桌模型','木质抽柜','石面钢架']],
 ['chair','转椅',['fabric','软包','青色格纹','赤陶斜纹'],['seat','整椅模型','海蓝','琥珀']],
 ['window','窗户',['rim','窗框','象牙白','石墨灰'],['blind','窗内帘','胡桃百叶','亚麻帘']],
 ['cup','杯状物',['mug','陶瓷杯','青瓷','珊瑚红']]
];
const cross=([x,y,z],[a,b,c])=>[y*c-z*b,z*a-x*c,x*b-y*a];

function geometry(shape){
  const vertices=[];
  function quad(a,b,c,d){vertices.push(...a,...b,...c,...a,...c,...d)}
  if(shape==='cushion'){
    // Superquadric: a box with rounded edges, normals from the dual exponent.
    const f=(w,e)=>Math.sign(w)*Math.abs(w)**e,e=.28;
    const point=(i,j)=>{
      const u=(j/12-.5)*Math.PI,v=i*Math.PI/12,cu=Math.cos(u),su=Math.sin(u),cv=Math.cos(v),sv=Math.sin(v);
      const n=[f(cu,2-e)*f(cv,2-e),f(su,2-e),f(cu,2-e)*f(sv,2-e)],l=Math.hypot(...n)||1;
      return [f(cu,e)*f(cv,e),f(su,e),f(cu,e)*f(sv,e),...n.map(x=>x/l)];
    };
    for(let i=0;i<24;i++)for(let j=0;j<12;j++)quad(point(i,j),point(i,j+1),point(i+1,j+1),point(i+1,j));
  }else if(shape==='box'){
    for(let axis=0;axis<3;axis++)for(const side of [-1,1]){
      const point=(x,y)=>{
        const p=[0,0,0],n=[0,0,0];
        p[axis]=n[axis]=side;p[(axis+1)%3]=x;p[(axis+2)%3]=y;
        return [...p,...n];
      };
      quad(point(-1,-1),point(1,-1),point(1,1),point(-1,1));
    }
  }else{
    const profile=shape==='mug'?
      [[0,-1,0,-1],[.75,-1,.45,-.89],[.84,-.93,.96,-.26],[1,.94,1,0],[.985,1,.5,.87],[.925,1,-.5,.87],[.9,.94,-1,0],[.76,-.76,-.94,.34],[0,-.76,0,1]]:
      shape==='round'?Array.from({length:17},(_,i)=>{
        const a=(i/16-.5)*Math.PI;return [Math.cos(a),Math.sin(a),Math.cos(a),Math.sin(a)]
      }):[[0,-1,0,-1],[1,-1,0,-1],[1,-1,1,0],[1,1,1,0],[1,1,0,1],[0,1,0,1]];
    for(let i=0;i<36;i++)for(let j=1;j<profile.length;j++){
      function point(k,t){
        const a=k*Math.PI/18,c=Math.cos(a),s=Math.sin(a);
        if(shape==='handle'){
          const b=t/(profile.length-1)*2*Math.PI;
          return [(1+.24*Math.cos(b))*c,(1+.24*Math.cos(b))*s,Math.sin(b),Math.cos(b)*c,Math.cos(b)*s,Math.sin(b)];
        }
        const [r,h,n,v]=profile[t];return [r*c,h,r*s,n*c,v,n*s];
      }
      quad(point(i,j-1),point(i+1,j-1),point(i+1,j),point(i,j));
    }
  }
  return new Float32Array(vertices);
}

export async function createObjects(gl,shader,draw){
  const opts=$('#options'),svg=$('svg'),controls={};
  for(const [id,name,...fields] of groups){
    const title=document.createElement('h2');title.textContent=name;
    const state=document.createElement('small');state.id='s_'+id;title.append(state);opts.append(title);
    for(const [key,label,a,b] of fields){
      const row=document.createElement('label');row.textContent=label;
      const select=document.createElement('select');select.id=key;
      for(const [i,name] of ['关闭',a,b].entries())select.add(new Option(name,i));
      select.value=['seat','table'].includes(key)?0:1;
      select.disabled=true;
      select.onchange=draw;controls[key]=select;row.append(select);opts.append(row);
    }
  }
  $('#debug').onchange=draw;
  $('#restore').onclick=()=>{
    for(const select of Object.values(controls))select.value=0;
    document.querySelectorAll('fieldset input').forEach(e=>e.checked=false);
    $('#debug').checked=false;draw();
  };
  const program=gl.createProgram();
  for(const [type,ext] of [[gl.VERTEX_SHADER,'vert'],[gl.FRAGMENT_SHADER,'frag']]){
    const res=await fetch('objects_rt.'+ext,{cache:'no-store'});
    shader(type,await res.text(),program);
  }
  gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
  const slots=new Map();
  function loc(name){
    if(!slots.has(name))slots.set(name,gl.getUniformLocation(program,name));
    return slots.get(name);
  }
  const shapes={};
  for(const name of ['box','tube','mug','round','handle','cushion']){
    const data=geometry(name),vao=gl.createVertexArray();
    gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW);
    for(let i=0;i<2;i++){
      gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,3,gl.FLOAT,false,24,i*12);
    }
    shapes[name]=[vao,data.length/6];
  }
  gl.bindVertexArray(null);
  gl.activeTexture(gl.TEXTURE8);gl.bindTexture(gl.TEXTURE_2D,gl.createTexture());
  for(const t of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,t,gl.NEAREST);
  let depth=null,level=null;
  const upload=(w,h,data)=>{
    gl.activeTexture(gl.TEXTURE8);gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.R8,w>>1,h>>1,0,gl.RED,gl.UNSIGNED_BYTE,data);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT,4);
    // The labels arrive as the tail of the packet; its depth block follows the header.
    depth=new Uint8Array(data.buffer,4+new DataView(data.buffer).getUint32(0,true),w*h*4);level=null;
  };
  // The desk anchor plane is fitted near its centre and is often a degree or
  // two off, which puts the far tabletop outside the height band. Refit the
  // height as a*x+b*z+c in anchor space to depth samples near the plane.
  const xs=new Float32Array(19200),ys=new Float32Array(19200),zs=new Float32Array(19200);
  function refit(f,a){
    const [fx,fy,cx,cy,w,h]=f.intr,T=f.T,axes=[a.right,a.up,cross(a.right,a.up)];
    // Camera point to anchor space: A*c+o, with A=axes^T*R and o=axes^T*(eye-center).
    const A=axes.map(e=>[0,1,2].map(j=>e[0]*T[0][j]+e[1]*T[1][j]+e[2]*T[2][j]));
    const o=axes.map(e=>[0,1,2].reduce((s,r)=>s+e[r]*(T[r][3]-a.center[r]),0));
    const ex=a.size[0]*.5+.8,ez=a.size[2]*.5+.8;
    let m=0;
    for(let v=2;v<h&&m<xs.length;v+=4){
      const ry=(v-cy)/fy;
      for(let u=2;u<w&&m<xs.length;u+=4){
        const i=4*(v*w+u),z=(depth[i]+256*depth[i+1])/1000;
        if(z<.4||z>3)continue;
        const rx=(u-cx)/fx;
        const y=z*(A[1][0]*rx+A[1][1]*ry+A[1][2])+o[1];
        if(Math.abs(y)>=.05)continue;
        const x=z*(A[0][0]*rx+A[0][1]*ry+A[0][2])+o[0],s=z*(A[2][0]*rx+A[2][1]*ry+A[2][2])+o[2];
        if(Math.abs(x)<ex&&Math.abs(s)<ez){xs[m]=x;ys[m]=y;zs[m]=s;m++}
      }
    }
    let k=[0,0,0];
    for(const limit of [.05,.025,.015,.01]){
      let n=0,sxx=0,sxz=0,sx=0,szz=0,sz=0,bx=0,bz=0,b1=0;
      for(let i=0;i<m;i++){
        const x=xs[i],y=ys[i],s=zs[i];
        if(Math.abs(y-k[0]*x-k[1]*s-k[2])>=limit)continue;
        n++;sxx+=x*x;sxz+=x*s;sx+=x;szz+=s*s;sz+=s;bx+=x*y;bz+=s*y;b1+=y;
      }
      if(n<2000)return [0,0,0];
      const S=[sxx,sxz,sx,sxz,szz,sz,sx,sz,n],B=[bx,bz,b1];
      const det=q=>q[0]*(q[4]*q[8]-q[5]*q[7])-q[1]*(q[3]*q[8]-q[5]*q[6])+q[2]*(q[3]*q[7]-q[4]*q[6]);
      const d=det(S);
      k=[0,1,2].map(j=>det(S.map((e,i)=>i%3===j?B[i/3|0]:e))/d);
    }
    return Math.abs(k[0])<.07&&Math.abs(k[1])<.07&&Math.abs(k[2])<.03?k:[0,0,0];
  }
  const style=k=>Number(controls[k].value);
  function part(name,pos,extent,color,finish=0,yaw=0,tilt=0){
    gl.uniform3fv(loc('shift'),pos);gl.uniform3fv(loc('extent'),extent);
    gl.uniform3fv(loc('paint'),color);gl.uniform1i(loc('finish'),finish);
    gl.uniform2f(loc('angle'),yaw,tilt);
    const [vao,count]=shapes[name];gl.bindVertexArray(vao);
    gl.drawArrays(gl.TRIANGLES,0,count);
  }
  function chair([w,h,d],{seatHeight}){
    w=Math.min(.66,w+.045);
    const fabric=style('seat')===1?[.12,.34,.41]:[.70,.39,.19];
    const shell=[.13,.16,.17],metal=[.42,.46,.48];
    const rise=Math.min(.66,Math.max(.37,h-seatHeight));
    part('cushion',[0,.005,0],[w*.5,.05,d*.56],fabric,2);
    part('box',[0,-.06,0],[w*.42,.012,d*.46],shell);
    part('cushion',[0,rise*.5+.03,-.225],[w*.48,rise*.5,.045],fabric,2,0,-.12);
    part('box',[0,.04,-.23],[.03,.07,.012],shell,0,0,-.12);
    part('tube',[0,-seatHeight*.5,0],[.038,seatHeight*.5-.065,.038],metal,3);
    for(const sign of [-1,1]){
      part('box',[sign*w*.53,.068,0],[.014,.13,.02],shell);
      part('round',[sign*w*.53,.19,.02],[.036,.019,.125],shell);
    }
    for(let i=0;i<5;i++){
      const a=2*Math.PI*i/5,c=Math.cos(a),s=Math.sin(a);
      part('box',[.135*s,.09-seatHeight,.135*c],[.023,.018,.14],metal,3,a);
      part('round',[.266*s,.044-seatHeight,.266*c],[.039,.044,.04],shell);
    }
  }
  function desk([w,h,d]){
    const wood=style('table')===1;
    const top=wood?[.64,.43,.27]:[.44,.48,.49],leg=[.2,.21,.22];
    const body=wood?[.45,.29,.18]:[.25,.27,.28],front=wood?[.55,.37,.23]:[.33,.35,.36];
    part('box',[0,-.032,0],[w*.5,.032,d*.50],top,wood?1:4);
    // The original desk is not erased, and its own legs stand at the ends.
    // Set the pedestal in from the end so it does not half-cover a real leg.
    const dx=Math.min(.34,w*.33),x=-w*.5+Math.min(.15,w*.08)+dx*.5;
    for(const z of [-1,1])part('box',[w*.43,-h/2,z*d*.41],[.027,h/2,.027],leg,3);
    part('box',[x,-h/2,-.01],[dx*.50,h*.49,d*.43],body,wood?1:0);
    for(let j=0;j<3;j++){
      const y=-.063-(j+.5)*(h-.1)/3;
      part('box',[x,y,d*.43],[dx*.5-.005,(h-.1)/6-.006,.014],front,wood?1:0);
      part('round',[x,y+.025,d*.43+.024],[dx*.21,.009,.011],wood?[.72,.56,.32]:[.76,.78,.81],3);
    }
  }
  function cup([w,h]){
    const color=style('mug')===1?[.31,.60,.55]:[.78,.37,.29];
    part('mug',[0,h/2,0],[w/2,h/2,w/2],color,5);
    part('handle',[.49*w,h*.51,0],[.25*w,h*.26,.074*w],color,5);
  }
  // The fitted desk rectangle alternates between the long arm of an L-shaped
  // desk and a short stub for runs of one or two packets. Only follow a
  // different rectangle once three consecutive packets agree on it.
  let deskHold=null;
  function steadyDesk(f,m){
    const same=(a,b)=>a&&b&&Math.abs(a.right.reduce((s,v,i)=>s+v*b.right[i],0))>.94&&
      Math.hypot(...a.center.map((v,i)=>v-b.center[i]))<.2;
    const h=deskHold;
    if(h&&f.seq===h.seq)return h.shown;
    if(!m||!h||!h.shown||!(f.seq>h.seq&&f.seq-h.seq<12)){deskHold={seq:f.seq,shown:m,pending:null,count:0};return m}
    h.seq=f.seq;
    if(same(m,h.shown)){h.shown=m;h.pending=null;h.count=0}
    else if(same(m,h.pending)&&++h.count>=3){h.shown=m;h.pending=null;h.count=0}
    else if(!same(m,h.pending)){h.pending=m;h.count=1}
    else h.pending=m;
    return h.shown;
  }
  let lastStatus='';
  function render(f,mode,power){
    const active=f.objects?.anchors||{},edited=mode==='remat';
    const debug=edited&&$('#debug').checked;
    const status=f.objects?'自动标定 · 第 '+f.objects.generation+' 组 · 检出 '+Object.keys(active).length+' 类':'请通过 start_product.ps1 -Objects 启动';
    if(lastStatus!==status){$('#state').textContent=status;lastStatus=status}
    let boxes='';
    for(const [id,,...fields] of groups){
      const a=active[id],state=$('#s_'+id);
      const label=a?'已定位 · '+a.hits+' 次':'未检测';
      if(state.textContent!==label){state.textContent=label;state.className=a?'on':''}
      for(const [key] of fields){
        const needEdge=a&&key==='table'&&!a.model;
        const needBack=a&&key==='seat'&&a.model===null;
        controls[key].disabled=!a||!edited||needEdge||needBack;
        controls[key].title=needEdge?'正在寻找桌沿':needBack?'正在确认靠背宽度':'';
      }
      if(debug&&a){
        const [x,y,r,b]=a.box;
        boxes+='<rect x="'+x+'" y="'+y+'" width="'+(r-x)+'" height="'+(b-y)+'" stroke="#96ffe0" fill="none"/>';
      }
    }
    if(debug)svg.setAttribute('viewBox','0 0 '+f.intr.slice(4).join(' '));
    if(boxes||svg.firstChild)svg.innerHTML=boxes;
    if(!edited||!Object.keys(active).length||!debug&&!Object.keys(controls).some(style))return;
    gl.useProgram(program);
    const [fx,fy,cx,cy,w,h]=f.intr;
    gl.uniform4f(loc('K'),fx,fy,cx,cy);gl.uniform2f(loc('res'),w,h);
    gl.uniform3fv(loc('eye'),f.T.slice(0,3).map(r=>r[3]));
    gl.uniformMatrix3fv(loc('R'),false,[0,1,2].flatMap(i=>f.T.slice(0,3).map(r=>r[i])));
    gl.uniform3fv(loc('lightPoint'),f.light);gl.uniform1f(loc('power'),power);
    gl.uniform1i(loc('photo'),0);gl.uniform1i(loc('dataMap'),1);
    gl.uniform1i(loc('wood'),3);gl.uniform1i(loc('labels'),8);
    gl.uniform4i(loc('styles'),style('top')||(active.desk?.model?style('table'):0),
      style('fabric'),style('rim'),style('blind'));
    gl.uniform1i(loc('erase'),style('mug')?1:0);
    // The desk pass only looks for the erased cup footprint inside this box.
    const cupBox=active.cup?.box;
    gl.uniform4f(loc('cupBox'),...(cupBox?[cupBox[0]-32,cupBox[1]-32,cupBox[2]+32,cupBox[3]+32]:[0,0,-1,-1]));
    // The cup anchor is the bottom centre of the measured cup.
    const c=active.cup;
    gl.uniform3fv(loc('cupBase'),c?c.center:[0,0,0]);gl.uniform3fv(loc('cupUp'),c?c.up:[0,1,0]);
    gl.uniform2f(loc('cupSize'),c?c.size[0]:0,c?c.size[1]:0);
    gl.uniform1f(loc('armHeight'),active.chair?.armHeight||0);
    if(active.desk&&depth&&level?.seq!==f.seq)level={seq:f.seq,k:refit(f,active.desk)};
    gl.uniform3fv(loc('level'),active.desk&&level?level.k:[0,0,0]);
    gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
    function anchor(a){
      gl.uniform3fv(loc('base'),a.center);gl.uniform3fv(loc('dims'),a.size);
      gl.uniformMatrix3fv(loc('axes'),false,[...a.right,...a.up,...cross(a.right,a.up)]);
    }
    gl.bindVertexArray(null);
    // The cup erase goes first so a styled tabletop can cover the hole.
    for(const [index,id] of [[3,'cup'],[0,'desk'],[1,'chair'],[2,'window']]){
      if(!active[id])continue;
      if(!debug&&!style(['top','fabric','blind','mug'][index])&&!(index===0&&style('table'))&&!(index===2&&style('rim')))continue;
      anchor(active[id]);gl.uniform1i(loc('layer'),debug?-1:index);
      if(!debug&&index>0){
        const s=gl.drawingBufferWidth/w,pad=24,[x,y,r,b]=active[id].box;
        gl.enable(gl.SCISSOR_TEST);
        gl.scissor(Math.floor((x-pad)*s),Math.floor((h-b-pad)*s),Math.ceil((r-x+2*pad)*s),Math.ceil((b-y+2*pad)*s));
      }
      gl.drawArrays(gl.TRIANGLES,0,3);
      gl.disable(gl.SCISSOR_TEST);
      if(debug)break;
    }
    if(!debug){
      gl.enable(gl.DEPTH_TEST);gl.clear(gl.DEPTH_BUFFER_BIT);
      for(const [id,key,layer,fn] of [['desk','table',4,desk],['chair','seat',5,chair],['cup','mug',6,cup]]){
        const a=active[id];
        // Old packets have no chair model override. An explicit null disables
        // the mesh only, while leaving measured fabric pixels available.
        let model=key==='table'?steadyDesk(f,a?.model):a;
        if(key==='seat'&&a?.model!==undefined)model=a.model&&{...a,...a.model};
        if(model&&style(key)){
          anchor(model);gl.uniform1i(loc('layer'),layer);fn(model.size,model);
        }
      }
      gl.disable(gl.DEPTH_TEST);
    }
    gl.disable(gl.BLEND);gl.bindVertexArray(null);
  }
  return {render,upload};
}
