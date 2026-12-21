// Run audit_object_styles.js on objects_rt.html?audit=1, answering the page's
// scan/sample<seq>.rgbd requests from SRC instead of the shared scan folder.
// Usage: SRC=out/objects_rt/cursor_full node audit_run.cjs <tag> <seq> [seq...]
const fs=require('node:fs'),path=require('node:path'),os=require('node:os');
const relight=path.resolve(__dirname,'../../Relight');
const [tag,...seqs]=process.argv.slice(2);
const src=process.env.SRC||'out/objects_rt/cursor_full';
const out=path.join(__dirname,'audit',tag);fs.mkdirSync(out,{recursive:true});
const proc=require('node:child_process').spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',
 ['--headless=new','--use-angle=d3d11','--enable-gpu','--ignore-gpu-blocklist',...(process.env.HIGHGPU?['--force_high_performance_gpu']:[]),'--no-first-run','--remote-debugging-pipe','--user-data-dir='+fs.mkdtempSync(path.join(os.tmpdir(),'obja-'))],
 {stdio:['ignore','ignore','inherit','pipe','pipe'],windowsHide:true});
let pending={},id=0,buf='',sessionId;
proc.stdio[4].setEncoding('utf8').on('data',data=>{
 const lines=(buf+data).split('\0');buf=lines.pop();
 for(const line of lines){
  const msg=JSON.parse(line);
  if(msg.method==='Fetch.requestPaused'){
   const p=msg.params,m=p.request.url.match(/scan\/sample(\d+)\.rgbd/);
   if(process.env.OVERRIDE&&/stream\.frag/.test(p.request.url)){call('Fetch.fulfillRequest',{requestId:p.requestId,responseCode:200,body:fs.readFileSync(process.env.OVERRIDE).toString('base64'),responseHeaders:[{name:'Content-Type',value:'text/plain'}]});continue}
   const file=m&&path.join(relight,src,'sample'+m[1]+'.rgbd');
   if(file&&fs.existsSync(file))
     call('Fetch.fulfillRequest',{requestId:p.requestId,responseCode:200,body:fs.readFileSync(file).toString('base64'),
       responseHeaders:[{name:'Content-Type',value:'application/octet-stream'}]});
   else call('Fetch.continueRequest',{requestId:p.requestId});
  }
  if(msg.id&&pending[msg.id]){pending[msg.id](msg.result||msg.error);delete pending[msg.id]}
  if(msg.method==='Runtime.exceptionThrown')console.error(msg.params.exceptionDetails.exception?.description);
 }
});
function call(method,params={}){
 return new Promise(r=>{pending[++id]=r;proc.stdio[3].write(JSON.stringify({id,method,params,sessionId})+'\0')});
}
async function evaluate(expression){
 const r=await call('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});
 if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description);
 return r.result.value;
}
const delay=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
 const {targetId}=await call('Target.createTarget',{url:'about:blank'});
 sessionId=(await call('Target.attachToTarget',{targetId,flatten:true})).sessionId;
 await call('Runtime.enable');
 await call('Fetch.enable',{patterns:[{urlPattern:'*scan/sample*'},{urlPattern:'*stream.frag*'}]});
 await call('Emulation.setDeviceMetricsOverride',{width:1180,height:810,deviceScaleFactor:1,mobile:false});
 await call('Page.navigate',{url:'http://127.0.0.1:8791/objects_rt.html?audit=1'});
 await delay(2500);
 const res=[];
 for(const n of seqs){
  res.push(await evaluate(`(async()=>{
   const $=s=>document.getElementById(s),canvas=document.querySelector('canvas');
   const gl=canvas.getContext('webgl2'),ext=gl.getExtension('WEBGL_debug_renderer_info');
   const gpu=ext?gl.getParameter(ext.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER);
   await window.capture(${Number(n)});
   $('mode').value='remat';$('power').value='1';$('restore').click();
   const px=new Uint8Array(4);
   const time=reps=>{const t=performance.now();for(let i=0;i<reps;i++){$('power').dispatchEvent(new Event('input'));gl.readPixels(0,0,1,1,gl.RGBA,gl.UNSIGNED_BYTE,px)}return (performance.now()-t)/reps};
   $('mode').value='c';time(10);const cam=time(120);$('mode').value='remat';time(10);const off=time(120);
   const on=[];for(const k of ${JSON.stringify((process.env.KEYS||'top,table,fabric,seat,rim,blind,mug').split(','))}){const c=$(k);if(!c.disabled){c.value='1';on.push(k)}}
   time(10);const all=time(120);
   $('restore').click();
   return {seq:${Number(n)},gpu,w:canvas.width,h:canvas.height,camera:+cam.toFixed(2),off:+off.toFixed(2),on:+all.toFixed(2),controls:on};
  })()`));
  console.log(JSON.stringify(res.at(-1)));
 }
 fs.writeFileSync(path.join(out,'bench.json'),JSON.stringify(res,null,1));
})().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>{call('Browser.close');setTimeout(()=>process.exit(),500)});




