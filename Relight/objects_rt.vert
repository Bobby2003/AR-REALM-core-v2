#version 300 es
precision highp float;
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
uniform vec4 K;
uniform vec2 res,angle;
uniform mat3 R,axes;
uniform vec3 eye,base,shift,extent;
uniform int layer;
out vec3 world,wn,local;
out float depthZ;
vec3 turn(vec3 p){
  vec2 c=cos(angle),s=sin(angle);
  p.yz=mat2(c.y,s.y,-s.y,c.y)*p.yz;
  p.xz=mat2(c.x,-s.x,s.x,c.x)*p.xz;
  return p;
}
void main(){
  if(layer<4){
    gl_Position=vec4(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.,0.,1.);
    world=wn=local=vec3(0.);depthZ=0.;return;
  }
  local=shift+turn(position*extent);
  world=base+axes*local;
  wn=axes*turn(normal/extent);
  vec3 q=transpose(R)*(world-eye);
  depthZ=q.z;
  vec2 clip=(K.xy*q.xy+(K.zw+.5)*q.z)*2./res-q.z;
  gl_Position=vec4(clip.x,-clip.y,1.01*q.z-.201,q.z);
}
