#version 300 es
precision highp float;
precision highp int;
uniform sampler2D photo,dataMap,wood,labels;
uniform int layer,finish,erase;
uniform ivec4 styles;
uniform vec2 res;
uniform vec4 K,cupBox;
uniform mat3 R,axes;
uniform vec3 base,eye,dims,paint,lightPoint,level,cupBase,cupUp;
uniform vec2 cupSize;
uniform float power,armHeight;
in vec3 world,wn,local;
in float depthZ;
out vec4 result;
float luma(vec3 p){return dot(p,vec3(.21,.72,.07));}
float line(float t,float w){return 1.-smoothstep(w,w+.033,abs(fract(t)-.5));}
float hash(vec2 p){return fract(52.982*fract(dot(floor(p),vec2(.06711,.00583))));}
float noise2(vec2 p){
  vec2 t=fract(p);t=t*t*(3.-2.*t);
  return mix(mix(hash(p),hash(p+vec2(1,0)),t.x),
             mix(hash(p+vec2(0,1)),hash(p+1.),t.x),t.y);
}
vec3 oak(vec2 p){
  float warp=.016*noise2(p*vec2(2.8,5.))+.002*sin(17.*p.x+11.*p.y);
  vec2 q=p+vec2(0.,warp);
  float grain=noise2(q*vec2(3.,96.))-.5;
  float pores=noise2(q*vec2(22.,310.))-.5;
  float rings=sin(362.*q.y+3.*grain+2.*sin(8.*q.x));
  float fade=1.-smoothstep(.002,.007,fwidth(q.y));
  return vec3(.685,.50,.342)+vec3(1.,.86,.66)*(.14*grain+fade*(.081*pores+.027*rings));
}
vec3 stone(vec2 p){
  float m=.5*noise2(p*4.)+.3*noise2(p*11.+7.)+.2*noise2(p*29.+3.);
  float bed=noise2(p*vec2(1.5,14.)+m)-.5;
  float grit=noise2(p*420.)-.5;
  return vec3(.37,.42,.44)*(.88+.22*m+.12*bed)+.04*grit;
}
float weave(vec2 p){
  return .81+.14*line(p.x*17.,.12)+.11*line(p.y*17.,.12)+.16*line((p.x+p.y)*17.,.024);
}
// Explicit LOD: lookups inside data-dependent loops otherwise force ANGLE's
// D3D backend to flatten them for derivatives, costing several ms per frame.
// The room pass owns bit 7. Neighbour lookups need the same object ID as the centre.
int tag(vec2 uv){return int(round(textureLod(labels,uv,0.).r*255.))&127;}
bool nearCup(vec2 uv){
  if(tag(uv)==4)return true;
  for(int i=0;i<8;i++){
    vec2 d=vec2(cos(.785*float(i)),sin(.785*float(i)));
    if(tag(uv+5.*d/res)==4||tag(uv+9.*d/res)==4||tag(uv+14.*d/res)==4)return true;
  }
  return false;
}
// Measured point inside the tracked cup's cylinder, above the tabletop. The
// labels often cover only the rim of a white cup on a white desk.
bool insideCup(vec2 q){
  float zq=dot(textureLod(dataMap,q,0.).rg,vec2(.255,65.28));
  if(zq<=.2||cupSize.x==0.)return false;
  vec3 d=eye+R*(zq*vec3((q*res-.5-K.zw)/K.xy,1.))-cupBase;
  float h=dot(d,cupUp);
  return h>.008&&h<cupSize.y+.015&&length(d-h*cupUp)<cupSize.x*.5+.012;
}
bool oldCup(vec2 q){return nearCup(q)||insideCup(q);}
// Height above the measured tabletop (desk anchor space). The anchor plane
// is fitted near its centre, so the per-packet tilt and offset in level
// keep the far end of the tabletop inside the height band.
float above(vec3 p){return p.y-dot(level,vec3(p.x,p.z,1.));}
float riseAt(vec2 q,mat3 M,vec3 origin,out float zq){
  zq=dot(textureLod(dataMap,q,0.).rg,vec2(.255,65.28));
  return above(origin+zq*(M*vec3((q*res-.5-K.zw)/K.xy,1.)));
}
// Whether the desk layer paints this pixel as tabletop: labelled desk at the
// plane, or unlabelled with a flat neighbourhood at the plane.
bool tabletop(vec2 q,mat3 M,vec3 origin){
  float zq,r=riseAt(q,M,origin,zq),band=.01+.0045*zq*zq;
  if(zq<=.2||abs(r)>=band)return false;
  int iq=tag(q);
  if(iq==1)return true;
  if(iq!=0)return false;
  float reach=zq<1.4?3.:6.,mean=r;
  for(int i=0;i<4;i++){
    vec2 o=reach*(i==0?vec2(-1,0):i==1?vec2(1,0):i==2?vec2(0,-1):vec2(0,1));
    float zn,rn=riseAt(q+o/res,M,origin,zn);
    if(zn<=.2||abs(rn)>=band)return false;
    mean+=rn;
  }
  return abs(mean*.2)<.35*band;
}
void main(){
  vec2 uv=vec2(gl_FragCoord.x,res.y-gl_FragCoord.y)/res;
  vec4 data=texture(dataMap,uv);
  float z=dot(data.rg,vec2(.255,65.28));
  vec3 rgb=texture(photo,uv).rgb;
  int id=tag(uv);
  if(layer==-1){
    if(id==0)discard;
    result=vec4(id==1?vec3(.2,.9,.65):id==2?vec3(1.,.65,.22):id==3?vec3(.2,.6,1.):vec3(1.,.25,.4),.6);
    return;
  }
  float noise=hash(gl_FragCoord.xy)-.5;
  if(layer>=4){
    // Compare the actual mesh fragment depth against registered foreground.
    float margin=layer==6?.018:.025;
    bool oldSurface=(layer==5&&id==2)||(layer==6&&id==4)||(layer==4&&id==1);
    // The old cup's front wall hides the new cup's inside; it never occludes.
    bool own=layer==6&&insideCup(uv);
    if(z>.18&&z<depthZ-margin&&!own&&(!oldSurface||depthZ-z>(layer==5?.24:.085)))discard;
    if(layer==4){
      if(id==2||id==4)discard;
      // Keep the measured tabletop as an opaque occluder even where the
      // material is disabled (keyboard, papers, laptop or missing depth).
      vec3 e=transpose(axes)*(eye-base);
      vec3 onTop=mix(e,local,e.y/max(.001,e.y-local.y));
      if(local.y>-.001||all(lessThan(abs(onTop.xz),dims.xz*.5)))discard;
      if(id==1||z<.18)discard;
      // Unlabelled tabletop beyond the tracked extent still hides the body.
      vec3 d=transpose(axes)*R*vec3((uv*res-.5-K.zw)/K.xy,1.);
      if(abs(e.y+z*d.y)<.01+.0045*z*z)discard;
    }
    vec3 n=normalize(wn),v=normalize(eye-world),l=normalize(lightPoint-world);
    vec3 col=paint;
    if(finish==1)col*=.62+.79*texture(wood,local.xz+vec2(0.,local.y)).rgb;
    if(finish==2)col*=weave(local.xy+local.z*vec2(.03,1.))+.07*noise;
    if(finish==4)col=stone(local.xz);
    float diffuse=max(0.,dot(n,l));
    float shine=pow(max(0.,dot(normalize(v+l),n)),finish==5?54.:27.);
    float soft=.57+.17*dot(n,axes[1])+.14*dot(n,v)+.38*power*diffuse;
    float reflection=finish==5?.42:finish==3?.34:.055;
    if(finish==5){
      if(dot(n,world-base-axes[1]*local.y)<0.)soft*=.63;
      soft*=.64+.36*smoothstep(0.,.028,local.y);
    }
    if(layer==4){
      soft*=.55+.45*smoothstep(-dims.y,-dims.y+.095,local.y);
      if(finish==1)soft*=.81+.18*smoothstep(.09,.21,-local.y);
    }
    result=vec4(col*soft+reflection*shine*power+noise*.024,1.);
    return;
  }
  mat3 M=transpose(axes)*R;
  vec3 dir=M*vec3((uv*res-.5-K.zw)/K.xy,1.);
  vec3 origin=transpose(axes)*(eye-base);
  // Measured height above the desk plane: the labels miss bare tabletop next
  // to clutter, and anything a centimetre or two tall should stay opaque.
  // Structured-light depth error grows with the square of range.
  float rise=above(origin+z*dir),band=.01+.0045*z*z;
  // Only unlabelled pixels: a chair or cup crossing the desk height would
  // otherwise pass along the line where it meets the plane.
  bool onDesk=layer==0&&id==0&&z>.2&&abs(rise)<band&&
    all(lessThan(abs((origin+z*dir).xz),dims.xz*.5+(z<2.2?.8:.02)));
  // Farther away the noise is larger, so average over a wider neighbourhood.
  float reach=z<1.4?3.:6.;
  // Unlabelled pixels also need a flat neighbourhood, which rejects the rims
  // and tops of low objects such as a closed laptop. The mean height is
  // tested so sensor noise does not flip single pixels in and out.
  float mean=rise;
  for(int i=0;i<4&&onDesk;i++){
    vec2 o=reach*(i==0?vec2(-1,0):i==1?vec2(1,0):i==2?vec2(0,-1):vec2(0,1));
    float zq,rq=riseAt(uv+o/res,M,origin,zq);
    onDesk=zq>.2&&abs(rq)<band;
    mean+=rq;
  }
  onDesk=onDesk&&abs(mean*.2)<.35*band;
  if(layer==3){
    // Paint out the replaced object from the nearest surroundings so a
    // blurred or slightly offset original does not show past the new cup.
    // Motion blur spreads the old object a few pixels past its mask.
    if(erase==0)discard;
    // Soft contact shadow on the tabletop around the new cup's base; without
    // it a dark cup on a white desk reads as pasted on with a bright halo.
    vec3 c=eye+R*(z*vec3((uv*res-.5-K.zw)/K.xy,1.))-cupBase;
    float ch=dot(c,cupUp);
    float shade=z>.2&&abs(ch)<.012?.28*(1.-smoothstep(cupSize.x*.5-.005,cupSize.x*.5+.035,length(c-ch*cupUp))):0.;
    if(!oldCup(uv)){
      if(shade<.01)discard;
      result=vec4(0.,0.,0.,shade);
      return;
    }
    // Keep whatever stands in front of the old cup, such as a pen leaning
    // out of it, so it still covers the new cup instead of leaving a hole.
    float front=(transpose(R)*(cupBase+cupUp*cupSize.y*.5-eye)).z-cupSize.x*.5-.02;
    if(z>.2&&z<front&&!insideCup(uv))discard;
    // Measured depth here is the old cup, not the desk, so shade by where the
    // ray meets the tabletop under it; otherwise the erased part stays lit.
    vec3 v=R*vec3((uv*res-.5-K.zw)/K.xy,1.);
    float s=-dot(eye-cupBase,cupUp)/dot(v,cupUp);
    shade=s>.2?.28*(1.-smoothstep(cupSize.x*.5-.005,cupSize.x*.5+.035,length(eye+s*v-cupBase))):0.;
    vec3 found[8];float near[8];
    vec3 mean=vec3(0.);float count=0.;
    for(int i=0;i<8;i++){
      vec2 d=vec2(cos(.785*float(i)),sin(.785*float(i)));
      near[i]=0.;
      for(int s=2;s<48;s+=2){
        vec2 q=uv+d*float(s)/res;
        if(!oldCup(q)){found[i]=textureLod(photo,q,0.).rgb;near[i]=1./float(s);mean+=found[i];count++;break;}
      }
    }
    if(count==0.)discard;
    mean/=count;
    // Interpolate across the axis whose two ends agree best, so an edge such
    // as the desk front or a poster border continues through the hole instead
    // of blending the surfaces above and below it.
    vec3 fill=vec3(0.);float best=1e9;
    for(int i=0;i<4;i++){
      if(near[i]==0.||near[i+4]==0.)continue;
      vec3 e=found[i]-found[i+4];
      float cost=dot(e,e);
      if(cost<best){best=cost;fill=mix(found[i],found[i+4],near[i+4]/(near[i]+near[i+4]));}
    }
    if(best>.03){
      // Fall back to the colour-consistent mean when no axis is clean.
      vec3 sum=vec3(0.);float weight=0.;
      for(int i=0;i<8;i++){
        if(near[i]==0.)continue;
        vec3 e=found[i]-mean;
        float k=near[i]*exp(-dot(e,e)/.012);
        sum+=k*found[i];weight+=k;
      }
      fill=sum/max(weight,1e-6);
    }
    // Feather the outer pixels into the photo; the label grid is half
    // resolution and leaves a stepped edge otherwise.
    float edge=1e9;
    for(int i=0;i<8;i++)if(near[i]>0.)edge=min(edge,1./near[i]);
    result=vec4(fill*(1.-shade)+noise*.02,.35+.65*smoothstep(2.,8.,edge));
    return;
  }
  // The erased cup is drawn first; a styled tabletop then continues under it
  // instead of the photo-based fill, which would show the original colour.
  float t=abs(dir.y)<.08?-1.:-origin.y/dir.y;
  vec2 px=uv*res;
  bool erased=layer==0&&erase==1&&all(greaterThan(px,cupBox.xy))&&all(lessThan(px,cupBox.zw))&&oldCup(uv);
  bool hole=erased&&t>.2&&all(lessThan(abs((origin+t*dir).xz),dims.xz*.5+(t<2.2?.8:.02)));
  // Only where the tabletop around the hole is painted too; otherwise the
  // photo-based fill already matches the original surroundings. Sample a
  // few pixels past the erased edge, beyond the old object's blur.
  // Nearer edges count more, so a pixel next to painted tabletop (such as
  // inside the new cup's handle) follows it even if far rays end elsewhere.
  float around=0.,edges=0.,weight=0.;
  for(int i=0;i<8&&hole;i++){
    vec2 d=vec2(cos(.785*float(i)),sin(.785*float(i)));
    for(int s=2;s<48;s+=2){
      vec2 q=uv+d*float(s)/res;
      if(oldCup(q))continue;
      edges++;weight+=1./float(s);
      if(tabletop(q+4.*d/res,M,origin))around+=1./float(s);
      break;
    }
  }
  // Deep inside a large footprint some rays end before reaching the edge.
  around=edges<3.?0.:around/weight;
  hole=hole&&around>.6;
  if(erased&&!hole||id!=layer+1&&!onDesk&&!hole)discard;
  float alpha=hole?smoothstep(.6,.9,around):1.;
  for(int i=0;i<4&&!hole;i++){
    vec2 d=i==0?vec2(-1,0):i==1?vec2(1,0):i==2?vec2(0,-1):vec2(0,1);
    if(tag(uv+d/res)!=id&&!onDesk)alpha-=.22;
  }
  if(layer==0){
    if(styles.x==0||abs(dir.y)<.08)discard;
    if(t<.2||(z>.2&&rise>band&&!hole))discard;
    vec3 p=origin+t*dir;
    vec3 tex=styles.x==1?oak(p.xz):stone(p.xz);
    float lighting=.59+.4*data.a+.14*power;
    float detail=hole?1.:clamp((luma(rgb)+.05)/(data.a+.05),.54,1.09);
    float contact=0.;
    for(int i=0;i<8;i++){
      float a=2.4*float(i);
      vec4 adj=textureLod(dataMap,uv+vec2(cos(a),sin(a))*(5.+float(i)*2.)/res,0.);
      float dz=t-dot(adj.rg,vec2(.255,65.28));
      contact+=smoothstep(.015,.06,dz)*(1.-smoothstep(.22,.47,dz));
    }
    vec3 L=normalize(lightPoint-(base+axes*p));
    vec3 V=normalize(eye-(base+axes*p));
    float spec=.068*power*pow(max(dot(axes[1],normalize(L+V)),0.),19.);
    // Same contact shadow as the erase pass, which this layer paints over.
    vec3 c=base+axes*p-cupBase;
    float ch=dot(c,cupUp);
    float shade=cupSize.x>0.&&abs(ch)<.03?.28*(1.-smoothstep(cupSize.x*.5-.005,cupSize.x*.5+.035,length(c-ch*cupUp))):0.;
    result=vec4((tex*lighting*detail+spec)*exp(-.067*contact)*(1.-shade)+noise*.02,alpha*.96);
  }else if(layer==1){
    if(styles.y==0)discard;
    // Only a new, fully observed seat can opt into projecting a labelled
    // armrest gap. Never change the depth used by the rest of the scene.
    bool pad=z<.18;
    if(pad){
      if(armHeight<=0.||dir.y>=-.2)discard;
      z=(armHeight-origin.y)/dir.y;
      if(z<.25||z>4.)discard;
    }
    vec3 p=origin+dir*z;
    if(pad&&(abs(p.x)<.13||abs(p.z)>.25))discard;
    // Labels bleed onto the wall or floor seen past the chair outline.
    if(abs(p.x)>dims.x*.5+.12||p.y>dims.y||abs(p.z)>dims.z+.2)discard;
    vec2 st=p.xy+vec2(0.,p.z);
    float fabric=styles.y==1?weave(st):.93+.075*sin(365.*(st.x+st.y));
    vec3 colour=styles.y==1?vec3(.14,.39,.40):vec3(.64,.29,.19);
    float light=clamp(.39+1.15*luma(rgb)+.1*power,.36,1.26);
    result=vec4(colour*light*fabric+noise*.044,alpha*.91);
  }else{
    if(abs(dir.z)<.11)discard;
    float t=-origin.z/dir.z;
    // Glass and mullions can return depth ahead of the fitted window.
    // The projected rectangle can also cover a real foreground object.
    if(t<.2||(z>.2&&z<t-.095&&id!=3))discard;
    if(id==3&&z>.2&&z<t-.30){
      int closer=0;
      for(int i=0;i<4;i++){
        vec2 d=i==0?vec2(-1,0):i==1?vec2(1,0):i==2?vec2(0,-1):vec2(0,1);
        float nz=dot(textureLod(dataMap,uv+d/res,0.).rg,vec2(.255,65.28));
        if(nz>.2&&nz<t-.30)closer++;
      }
      if(closer>=2)discard;
    }
    vec2 p=(origin+dir*t).xy;
    vec2 edge=dims.xy*.5-abs(p);
    float d=min(edge.x,edge.y);
    if(d<-.062)discard;
    if(styles.z>0&&(d<.026||(styles.w==0&&min(abs(p.x),abs(p.y))<.019))){
      vec3 trim=styles.z==1?vec3(.88,.85,.78):vec3(.19,.22,.24);
      float bevel=.88+.09*power+.08*smoothstep(-.06,-.031,d)-.23*smoothstep(.008,.026,d);
      // The window is painted as a complete measured rectangle; semantic
      // mask holes at mullions/reflections must not reveal the old pane.
      result=vec4(trim*bevel+noise*.02,1.);return;
    }
    // Hang slightly under the frame lip so no daylight line shows at the sill.
    if(styles.w==0||d<-.025)discard;
    vec2 st=p/dims.xy+.5;
    float shade=(.73+.27*smoothstep(-.025,.085,d))*(.89+.11*power);
    vec3 colour;
    if(styles.w==1){
      float slat=fract(st.y*18.);
      colour=mix(textureLod(wood,vec2(p.x*.27,p.y*.035),1.5).rgb,vec3(.66,.44,.28),.64);
      colour*=.47+.42*slat;
      colour=mix(colour,vec3(.99,.96,.92),smoothstep(.91,.99,slat));
      colour*=1.-.26*line(st.x*2.,.014);
    }else{
      // Linen curtain: soft vertical pleats hanging from the rail, with
      // gentle sideways sag and a woven slub texture.
      float pleat=st.x*7.+.42*sin(st.y*4.2);
      float bulge=pow(.5+.5*sin(6.2832*pleat),.62);
      float crease=.78+.26*bulge;
      float slub=.94+.07*noise2(p*vec2(310.,95.))+.035*noise2(p*vec2(40.,900.));
      colour=vec3(.88,.82,.70)*crease*(.90+.07*st.y)*slub;
      // subtle hem shading and darker selvedges near the frame reveal
      float selvedge=smoothstep(0.,.035,st.x)*smoothstep(0.,.035,1.-st.x);
      colour*=.84+.16*selvedge;
    }
    result=vec4(colour*shade+noise*.018,1.);
  }
}
