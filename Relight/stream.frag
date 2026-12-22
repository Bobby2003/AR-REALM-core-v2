#version 300 es
precision highp float;
precision highp int;
uniform sampler2D photo, dataMap, brick, wood, past, pastDepth, wallMask;
uniform vec4 intr, eq[4];
uniform vec3 eye, down, lamp, env[6],prevEye;
uniform vec4 basis[4];
uniform vec3 prior[4];
uniform mat3 prevRot;
uniform bool reuse;
uniform float motion;
uniform highp sampler3D occupancy;
uniform vec3 origin;
uniform mat3 rot;
uniform ivec4 kind,previousKind;
uniform bvec3 surfaces;
uniform int mode;
uniform float power;
out vec4 result;
vec2 size;
vec4 raw(vec2 p){return textureLod(dataMap,(p+.5)/size,0.);}
float depth(vec2 p){return dot(raw(p).rg,vec2(.255,65.28));}
vec3 ray(vec2 p){return rot*vec3((p-intr.zw)/intr.xy,1.);}
vec3 unit(vec3 a){return a*inversesqrt(max(1e-10,dot(a,a)));}
vec3 linearize(vec3 a){return pow(a,vec3(2.2));}
vec3 display(vec3 a){
 vec3 knee=max(a-.70,0.);
 return pow(max(vec3(0.),min(a,.70)+.30*knee/(knee+.30)),vec3(1./2.2));
}
float luma(vec3 a){return dot(a,vec3(.2126,.7152,.0722));}
vec3 diff(vec2 p,vec2 stepPx,vec3 center){
 vec3 u=ray(p+stepPx)*depth(p+stepPx)-center;
 vec3 v=center-ray(p-stepPx)*depth(p-stepPx);
 return dot(u,u)<dot(v,v)?u:v;
}
vec3 incident(vec3 n){
 vec3 k=n*n;
 return k.x*(n.x>0.?env[0]:env[3])+k.y*(n.y>0.?env[1]:env[4])+k.z*(n.z>0.?env[2]:env[5]);
}
void main(){
 size=vec2(textureSize(photo,0));
 vec2 p=vec2(gl_FragCoord.x,size.y-gl_FragCoord.y)-.5;
 vec2 uv=(p+.5)/size;
  vec3 rgb=textureLod(photo,uv,0.).rgb;
  result=vec4(rgb,1.);
  if(mode==0)return;
 // Protect furniture. The window mask includes a padded rectangle, so
 // semantic wall pixels around its trim still need brick underneath.
 int label=(mode==4&&surfaces.x)?int(round(textureLod(wallMask,uv,0.).r*255.)):0;
 vec4 dat=raw(p);
 int tag=int(round(dat.b*255.));
 bool cable=tag>160;
 int id=cable?tag-161:tag/32-1;
 int k=id<0?0:kind[id];
 // Evaluate the ceiling/wall seam per camera ray instead of snapping it to
 // the pixel grid of the depth sensor.
 float seam=0.;
 if(k==1||k==3){
   for(int j=0;j<4;j++){
     if(kind[j]+k!=4||kind[j]==k)continue;
     vec3 viewRay=ray(p);
     float da=dot(viewRay,eq[id].xyz),db=dot(viewRay,eq[j].xyz);
     if(da>-.12||db>-.12)continue;
     float t0=-(dot(eye,eq[id].xyz)+eq[id].w)/da;
     float t1=-(dot(eye,eq[j].xyz)+eq[j].w)/db;
     if(abs(t0-t1)<.10){
       if(t1<t0){id=j;k=kind[j];}
       seam=.5*(1.-smoothstep(0.,.026,abs(t1-t0)));
     }
   }
 }
 float z=depth(p);
 float historyWeight=1.;
 if(reuse&&k>0&&z>.2){
   vec3 old=transpose(prevRot)*(eye+ray(p)*z-prevEye);
   vec2 st=(intr.xy*old.xy/max(.1,old.z)+intr.zw+.5)/size;
   if(old.z>.2&&all(greaterThan(st,vec2(0)))&&all(lessThan(st,vec2(1)))){
     vec4 prevData=textureLod(pastDepth,st,0.);
     float err=abs(dot(prevData.rg,vec2(.255,65.28))-old.z);
     int oldTag=int(round(prevData.b*255.));
     int oldId=oldTag>160?oldTag-161:oldTag/32-1;
     // Introduce newly classified regions softly, without extending old
     // classifications into occluders or across tracking discontinuities.
     if(oldId<0||previousKind[oldId]!=k){
       float match=1.-smoothstep(.04,.15,length(textureLod(past,st,0.).rgb-rgb));
       historyWeight-=.12*match*(1.-smoothstep(.015,.055,err));
     }
   }
 }
 if(mode==5){result=vec4(mix(rgb*.38,k==1?vec3(1,.5,.24):k==2?vec3(.1,1,.65):vec3(.3,.55,1),k>0&&!cable?.8*historyWeight:0.),1.);return;}
 float broad=pow(dat.a,2.2);
 // Estimate a low-frequency illuminant, suppressing samples across chromatic edges.
 vec3 chroma=rgb/max(.08,luma(rgb));
 float surround=broad,weights=1.;
 for(int j=0;j<12;j++){
   float a=float(j)*2.4;
   vec2 q=p+vec2(cos(a),sin(a))*(8.+float(j)*3.7);
   vec3 neighbor=textureLod(photo,(q+.5)/size,0.).rgb;
   float w=1.-smoothstep(.08,.35,length(chroma-neighbor/max(.08,luma(neighbor))));
   surround+=pow(raw(q).a,2.2)*w;weights+=w;
 }
 surround/=weights;
 float field=.43+1.03*sqrt(max(.001,.46*broad+.54*surround));
 vec3 fallback=linearize(rgb)/field;
 int objectId=label&127;
 bool furniture=objectId!=0&&objectId!=3;
 bool wallSem=label>=128&&!furniture&&(k==0||k==1);
 if(z<.2&&!wallSem){
   if(mode==2)result.rgb=display(fallback);
   if(mode>=3)result.rgb=display(fallback*(.65+.24*power)*mix(vec3(1.),incident(-unit(ray(p)))+.65,.2));
   return;
 }
 vec3 d=ray(p), offset=d*z, V=-unit(d);
 vec3 slopeX=vec3(0.),slopeY=vec3(0.);
 for(int i=1;i<=3;i++){
   float rad=float(i)*5.;
   vec3 dx=diff(p,vec2(rad,0),offset),dy=diff(p,vec2(0,rad),offset);
   slopeX+=dx*(1.-smoothstep(.1,.22,length(dx)));
   slopeY+=dy*(1.-smoothstep(.1,.22,length(dy)));
 }
  vec3 N=unit(cross(slopeY,slopeX));
  if(dot(N,N)<.5)N=V;
  if(dot(N,V)<0.)N=-N;
  // Brick wall replacement follows the dense semantic wall, including white
  // walls whose structured-light depth is missing (IR wash) or whose fitted
  // plane is currently stale. Choose the existing wall plane or the nearest
  // facing wall plane for metric texture coordinates.
  bool wallPaint=false;
  bool wallFree=false;
  float wallHit=0.;
  int wallId=-1;
  if(wallSem){
    // Prefer the wall plane that agrees with this pixel's measured depth; a
    // plane that only extends arbitrarily along the ray must not supply the
    // texture frame (it would skew bricks on the other wall).
    bool measured=z>.25&&z<5.5;
    float best=1e9;
    bool have=false,foreground=false;
    for(int j=0;j<4;j++){
      if(kind[j]==1){
        float den=dot(eq[j].xyz,d);
        if(den<-.09){
          float t=-(dot(eye,eq[j].xyz)+eq[j].w)/den;
          if(t>.25&&t<5.5){
            // A fitted back wall can veto a closer desk or chair. A lone
            // side wall extrapolated across the view cannot do so.
            if(measured&&t-z>.30&&dot(eq[j].xyz,rot[2])<-.7)foreground=true;
            float score=measured?abs(t-z):t;
            if(!have||score<best){best=score;wallId=j;wallHit=t;have=true;}
          }
        }
      }
    }
    if(have&&(!measured||best<.30)){wallPaint=true;}
    if(!wallPaint&&!foreground){
      // No wall plane currently explains this semantic wall (e.g. after a pan
      // before the plane fitter catches up). Paint it from the ray/depth so
      // it does not revert to a white hole; use screen-stable drape axes.
      wallFree=true;wallId=-1;
      // A constant virtual distance keeps brick rows coherent; per-pixel
      // structured-light depth on pale walls is too noisy to anchor a texture.
      wallHit=3.0;
      wallPaint=true;
    }
  }
  float mask=0.;
 if(id>=0){
   vec4 plane=eq[id];
   float div=dot(plane.xyz,d);
   if(div<-.09){
    float hit=-(dot(eye,plane.xyz)+plane.w)/div;
    mask=cable?1.:smoothstep(.09,.97,float(tag%32)/31.)*(1.-smoothstep(.086,.26,abs(hit-z)));
    // A replacement is several times darker than pale paint. Even a small
    // fade-in leaks the measured wall through it as pale, mottled patches.
    if(mode!=4)mask*=historyWeight;
    offset=mix(offset,d*hit,mask);
     N=unit(mix(N,plane.xyz,mask));
   }
  }
  if(wallPaint){
    k=1;mask=1.;offset=d*wallHit;
    if(wallFree){id=0;N=-rot[2];}
    else{id=wallId;N=unit(eq[id].xyz);}
  }
 vec3 pos=eye+offset;
 vec3 base=linearize(rgb);
 // Reproject measured surfaces, rejecting disocclusions and moving objects.
 if(reuse){
   vec3 prev=transpose(prevRot)*(eye+d*z-prevEye);
   vec2 st=(intr.xy*prev.xy/max(prev.z,.1)+intr.zw+.5)/size;
   if(all(greaterThan(st,vec2(0)))&&all(lessThan(st,vec2(1)))){
     float prevZ=dot(textureLod(pastDepth,st,0.).rg,vec2(.255,65.28));
     vec3 other=textureLod(past,st,0.).rgb;
     float consistent=(1.-smoothstep(.013,.055,abs(prevZ-prev.z)))*(1.-smoothstep(.05,.19,length(rgb-other)));
     base=mix(base,linearize(other),.42*consistent);
   }
 }
 if(mode==1){
   // Depth-gated reconstruction of the local surface colour.
   vec3 sum=base*3.;float weight=3.;
   for(int i=0;i<4;i++){
     vec2 q=p+vec2(i==0?1:i==1?-1:0,i==2?1:i==3?-1:0);
     float w=1.-smoothstep(.01,.045,abs(depth(q)-z));
     sum+=linearize(textureLod(photo,(q+.5)/size,0.).rgb)*w;weight+=w;
   }
   result=vec4(pow(sum/weight,vec3(1./2.2)),1.);return;
 }
 vec3 L=unit(lamp-pos),H=unit(L+V);
 float nl=max(dot(N,L),0.),nv=max(dot(N,V),.04);
 float ao=0.,occ=0.;
 // Hemispherical screen-space visibility and distributed samples towards an area source.
 for(int i=0;i<12;i++){
    float a=float(i)*2.39996;
    vec2 s=vec2(cos(a),sin(a));
    vec2 q=p+s*(4.+float(i)*2.2);
    float zz=depth(q);
    vec3 r=ray(q)*zz-offset;
    ao+=max(0.,dot(unit(r),N)-.09)*(1.-smoothstep(.04,.37,length(r)));
    vec3 samplePos=transpose(rot)*(offset+L*(.035+float(i)*.049));
    vec2 target=intr.xy*samplePos.xy/max(.1,samplePos.z)+intr.zw+s*(1.+float(i)*.65);
    float gap=samplePos.z-depth(target);
    if(all(greaterThan(target,vec2(0)))&&all(lessThan(target,size))&&depth(target)>.2)
        occ+=smoothstep(.034,.085,gap)*(1.-smoothstep(.38,.62,gap))*smoothstep(.02,.16,length(lamp-pos)-(.035+float(i)*.049));
 }
 float visibility=1.-.83*occ/12.;
 float ambient=1.-min(.58,ao*.104);
 // Trace four samples of the window through previously observed RGB-D geometry.
 if(nl>.01){
   float transmission=0.;
   vec3 start=pos+N*.095;
   for(int j=0;j<4;j++){
     vec3 lightPoint=lamp+vec3(j%2==0?.34:-.34,j<2?.32:-.32,0.);
     vec3 travel=lightPoint-start;
     float lengthRay=length(travel);
     float peak=0.;
     for(int s=1;s<=28;s++){
       float t=float(s)*.115;
       if(t>lengthRay-.25)break;
       vec3 q=(start+travel*(t/lengthRay)-origin)/(vec3(128,80,128)*.085);
       if(any(lessThan(q,vec3(.01)))||any(greaterThan(q,vec3(.99))))break;
       peak=max(peak,textureLod(occupancy,q,0.).r*smoothstep(.25,.58,lengthRay-t));
     }
     transmission+=1.-.83*smoothstep(.24,.86,peak);
   }
   visibility*=transmission*.25;
 }
  // Keep newly painted brick evenly lit across depth holes and fitted-plane
  // seams; measured AO here is dominated by sensor holes, not wall relief.
  if(wallPaint){visibility=.86;ambient=.82;}
  vec3 ibl=clamp(.36+incident(N)*.82,vec3(.42),vec3(.92));
 // Estimate the broad illumination field in linear space, retaining fine reflectance.
 float support=0.;
 for(int i=0;i<8;i++){
    vec2 delta=vec2(cos(float(i)*.7854),sin(float(i)*.7854))*15.;
    support+=1.-smoothstep(.07,.23,abs(depth(p+delta)-z));
 }
 float edge=id<0?smoothstep(.0,1.,float(tag)/31.):mask;
 // Depth silhouettes and reflective hardware are unreliable normal estimates.
 float regular=1.-smoothstep(.016,.075,abs(depth(p+vec2(8,0))+depth(p-vec2(8,0))-2.*z)
                                     +abs(depth(p+vec2(0,8))+depth(p-vec2(0,8))-2.*z));
 float confidence=edge*smoothstep(3.,7.,support)*smoothstep(.01,.15,dat.a)*(1.-smoothstep(.75,1.,dat.a));
 confidence*=.32+.58*regular;
 vec3 source=ibl*ambient+nl*visibility*vec3(.33,.325,.31);
 // Remove the estimated incident field before applying the new lights.
 // Reject directional estimates at silhouettes and depth discontinuities.
 vec3 original=mix(vec3(field),source,.47*confidence);
 vec3 albedo=clamp(base/max(original,vec3(.28)),0.,1.);
 float ridge=0.;
 if(id>=0){
   // A narrow occluder has brighter background on BOTH sides. Search
   // across the ridge, rejecting one-sided steps at furniture boundaries.
    if((k==1||k==2)&&!wallPaint){
     for(int i=0;i<4;i++){
       float angle=.785398*float(i);
       vec2 dir=vec2(cos(angle),sin(angle));
       for(int j=1;j<=2;j++){
         vec2 dx=dir*(4.*float(j))/size;
         float lo=min(luma(textureLod(photo,uv-dx,0.).rgb),luma(textureLod(photo,uv+dx,0.).rgb));
         ridge=max(ridge,lo-luma(rgb));
       }
     }
     ridge*=smoothstep(.008,.036,ridge);
   }
   // Separate shared diffuse colour and measured surface texture from shading.
   vec3 estimate=prior[id];
   float refL=max(.015,luma(estimate));
   vec3 ratio=base/max(.014,broad);
   vec3 priorRGB=pow(estimate,vec3(1./2.2));
   float consistent=1.-smoothstep(.24,.74,length(chroma-priorRGB/luma(priorRGB)));
   float diffuseTexture=clamp(luma(ratio),.62,1.42);
   vec3 detail=clamp(mix(refL*ratio,estimate*diffuseTexture,k==2?.42:.53),0.,1.);
   if(k==2){
     consistent=max(consistent,.55);
   }
   // Avoid lifting black furniture to the plane's prior in low signal areas.
   float signal=smoothstep(.055,.29,dat.a);
   float strength=(k==3?.96:k==1?.92:.45)*consistent*mask*signal;
   if(k==1){
     // A shared prior can also be too bright for the shaded side of a
     // wall. Limit both directions as the visible surface changes.
     float delta=abs(luma(albedo)-luma(detail));
     strength*=.40*(1.-.90*smoothstep(.025,.18,delta));
   }
   if(k==2){
     // Keep measured grain and broad plank variation in well-lit regions.
     strength*=1.-.70*smoothstep(.10,.40,dat.a);
   }
   albedo=mix(albedo,detail,strength);
   // Cable tags include bright fringes. Keep the measured contrast here;
   // replacement transfers negative contrast to the new material below.
   if(!cable)confidence=max(confidence,mask*signal);
 }
 if(mode==2){
   vec3 reflectance=mix(fallback,albedo,confidence);
   if(k==1){
     // On pale walls quantized depth makes the normal-dependent division
     // noisy. Keep the measured detail, using a smoother incident field.
     float spread=max(rgb.r,max(rgb.g,rgb.b))-min(rgb.r,min(rgb.g,rgb.b));
     float white=mask*smoothstep(.48,.78,dat.a)*(1.-smoothstep(.10,.22,spread));
     vec3 stable=base/mix(vec3(field),ibl+.16,.40);
     reflectance=mix(reflectance,mix(stable,vec3(luma(stable)),.22),.8*white);
   }
   result=vec4(display(reflectance),1.);return;
 }
 float rough=.63;
 vec3 floorReflection=vec3(0.);
 // The regular plane pass must honour the same foreground veto as gap fill.
 bool replacing=mode==4&&mask>0.&&k>0&&surfaces[k-1]&&!(k==1&&furniture);
  if(replacing){
    vec3 axis=basis[id].xyz;
    vec3 anchor=eye+d*(-(dot(axis,eye)+basis[id].w)/min(-.09,dot(axis,d)));
    if(wallFree)anchor=d*wallHit;
   float blur=clamp(.42+.015*motion,.52,1.22);
    vec3 paint=vec3(.76,.745,.71);
    if(k==1){
       vec3 tangent,vert;
       if(wallFree){
         // Virtual camera-parallel wall at constant distance: align brick
         // courses with the image axes so world-gauge drift cannot skew them.
         tangent=unit(rot*vec3(1.,0.,0.));
         vert=unit(rot*vec3(0.,1.,0.));
       }else{
         tangent=unit(cross(down,axis));
         vert=unit(cross(axis,tangent));
       }
       vec2 st=vec2(dot(anchor,tangent),dot(anchor,vert))/1.85;
      float brickDepth=wallPaint?wallHit:z;
      vec3 b=linearize(textureLod(brick,st,clamp(log2(brickDepth*1.3/nv)+blur,0.,6.)).rgb);
      paint=.41*b+.24*luma(b)+.056;
   }else if(k==2){
      vec3 tangent=unit(cross(axis,vec3(0,0,1)));
      vec2 st=vec2(dot(anchor,tangent),dot(anchor,cross(tangent,axis)))/2.2;
      vec3 b=linearize(textureLod(wood,st,clamp(log2(z/nv)+blur,0.,6.)).rgb);
      paint=.61*b+.15*luma(b);
      // Integrate wider occluders above the floor, including table overhangs.
      float blocked=0.;
      for(int i=0;i<16;i++){
        float a=2.4*float(i);
        vec2 q=p+vec2(cos(a),sin(a))*(30.+float(i)*8.);
        float h=depth(q);
        vec3 r=ray(q)*h-offset;
        if(h>.2)blocked+=max(dot(unit(r),N),0.)*(1.-smoothstep(.55,1.8,length(r)));
      }
      // Visibility of the upper hemisphere, including furniture outside the frustum.
      float canopy=0.;
      for(int j=0;j<9;j++){
        float angle=float(j)*2.4;
        float radius=.45*sqrt(float(j));
        vec3 dir=unit(N+radius*(cos(angle)*tangent+sin(angle)*cross(tangent,N)));
        float peak=0.;
        for(int s=1;s<=12;s++){
          vec3 q=(pos+dir*(.12+.092*float(s))-origin)/(vec3(128,80,128)*.085);
          if(any(lessThan(q,vec3(.01)))||any(greaterThan(q,vec3(.99))))break;
          peak=max(peak,textureLod(occupancy,q,0.).r);
        }
        canopy+=smoothstep(.17,.80,peak);
      }
      ambient*=exp(-.16*blocked-.105*canopy);
      visibility*=exp(-.20*blocked-.07*canopy);
      rough=mix(rough,.36,mask);
      vec3 reflected=reflect(-V,N);
      vec3 reflectedRGB=incident(reflected);
      for(int i=1;i<=20;i++){
        vec3 test=transpose(rot)*(offset+N*.045+reflected*float(i)*.08);
        if(test.z<.2)break;
        vec2 q=intr.xy*test.xy/test.z+intr.zw;
        if(any(lessThan(q,vec2(2)))||any(greaterThan(q,size-2.)))break;
        float surface=depth(q);
        if(surface>.2&&test.z>surface&&test.z-surface<.10){
          float blurred=raw(q).a;
          reflectedRGB=mix(vec3(blurred*blurred),linearize(textureLod(photo,(q+.5)/size,0.).rgb),.22);
          break;
        }
      }
      float fresnel=.036+.964*pow(1.-min(nv,1.),5.);
      floorReflection=reflectedRGB*fresnel*.58*mask*ambient;
      paint*=1.-fresnel*.58;
   }
   // Subpixel wires often have the depth of the host surface. Transfer
   // negative contrast relative to the local background, not its colour.
   if(k==1||k==2){
      float dip=max(ridge,dat.a-luma(rgb));
      float weight=smoothstep(.009,.044,dip);
      float transmittance=clamp(luma(rgb)/max(.05,luma(rgb)+dip),.22,1.);
      paint*=mix(1.,pow(transmittance,2.2),weight);
   }
   if(seam>0.&&k==1)paint=mix(paint,vec3(.76,.745,.71),seam);
   if(k==2){
     float evidence=smoothstep(.025,.31,.62*dat.a+.38*sqrt(surround));
     ambient*=mix(.055,1.,evidence);
     visibility*=mix(.08,1.,evidence);
     floorReflection*=evidence;
   }
   albedo=mix(albedo,paint,mask);
 }
 float nh=max(dot(N,H),0.),vh=max(dot(V,H),0.);
 float a2=pow(rough,4.),g=pow(rough+1.,2.)*.125;
 float D=a2/(3.14159*pow(1.+nh*nh*(a2-1.),2.));
 float F=.04+.96*pow(1.-min(vh,1.),5.);
 float spec=D*F/(4.*(nv*(1.-g)+g)*(nl*(1.-g)+g));
 // Partition measured indirect light between ambient fixtures and window bounce.
 float bounce=clamp(.46/(1.+.065*dot(lamp-pos,lamp-pos)),.21,.43);
 vec3 indirect=ibl*ambient*((1.-bounce)+bounce*power*vec3(.98,.99,1.04));
 vec3 radiance=albedo*indirect+(.96*albedo+3.14159*spec)*nl*visibility*power*.56*vec3(1.,.955,.885);
 radiance+=.012*(1.-rough)*incident(reflect(-V,N))*ambient*(.71+.29*power);
 radiance+=floorReflection*(.71+.29*power);
 vec3 uncertain=fallback*(.65+.24*power)*mix(vec3(1.),incident(V)+.65,.2);
 float blend=max(confidence,replacing?mask:0.);
 if(mode==3&&k==1&&!replacing){
   float darkStep=max(0.,luma(uncertain)-luma(radiance));
   blend*=1.-.85*smoothstep(.04,.18,darkStep);
 }
 radiance=mix(uncertain,radiance,blend);
 result=vec4(display(radiance),1.);
}
