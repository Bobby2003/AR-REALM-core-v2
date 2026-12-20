#version 300 es
precision highp float;
precision highp int;
uniform sampler2D lit, photo;
out vec4 result;
vec3 sensor(ivec2 p,int h){
  return texelFetch(photo,ivec2(p.x,h-1-p.y),0).rgb;
}
void main(){
  ivec2 p=ivec2(gl_FragCoord.xy), size=textureSize(lit,0);
  vec3 src=sensor(p,size.y), center=texelFetch(lit,p,0).rgb;
  vec3 change=vec3(0.);
  float total=0.;
  for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++){
    ivec2 q=clamp(p+ivec2(x,y),ivec2(0),size-1);
    vec3 s=sensor(q,size.y), delta=s-src;
    float weight=exp2(-.42*float(x*x+y*y)-135.*dot(delta,delta));
    change+=(texelFetch(lit,q,0).rgb-s)*weight;
    total+=weight;
  }
  vec3 corrected=src+change/total;
  float amount=.43+.51*smoothstep(.04,.18,length(center-corrected));
  result=vec4(mix(center,corrected,amount),1.);
}
