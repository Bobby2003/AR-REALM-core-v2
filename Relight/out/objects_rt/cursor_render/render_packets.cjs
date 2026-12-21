// Render recorded object packets through objects_rt.html without touching the
// shared scan directory: requests for current.rgbd are answered with a chosen
// sample. Usage: node render_packets.cjs <tag> <seq> [seq...]
const fs=require('node:fs'),path=require('node:path'),os=require('node:os');
const relight=path.resolve(__dirname,'../../..');
const [tag,...seqs]=process.argv.slice(2);
const src=process.env.SRC||'out/objects_rt/scan';
const out=path.join(__dirname,'render',tag);fs.mkdirSync(out,{recursive:true});
const proc=require('node:child_process').spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',
 ['--headless=new','--no-first-run','--remote-debugging-pipe','--user-data-dir='+fs.mkdtempSync(path.join(os.tmpdir(),'objr-'))],
 {stdio:['ignore','ignore','inherit','pipe','pipe'],windowsHide:true});
let pending={},id=0,buf='',sessionId,packet=null;
proc.stdio[4].setEncoding('utf8').on('data',data=>{
 const lines=(buf+data).split('\0');buf=lines.pop();
 for(const line of lines){
  const msg=JSON.parse(line);
  if(msg.method==='Fetch.requestPaused'){
   const p=msg.params;
   if(p.request.url.includes('current.rgbd')&&packet)
     call('Fetch.fulfillRequest',{requestId:p.requestId,responseCode:200,body:packet,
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
 await call('Fetch.enable',{patterns:[{urlPattern:'*current.rgbd*'}]});
 await call('Emulation.setDeviceMetricsOverride',{width:1180,height:810,deviceScaleFactor:1,mobile:false});
 packet=fs.readFileSync(path.join(relight,src,'sample'+seqs[0]+'.rgbd')).toString('base64');
 await call('Page.navigate',{url:'http://127.0.0.1:8791/objects_rt.html?testStream=1'});
 await delay(2500);
 await evaluate("window.seen=0;document.querySelector('canvas').addEventListener('present',e=>window.seen=e.detail[0]);true");
 for(const n of seqs){
  packet=fs.readFileSync(path.join(relight,src,'sample'+n+'.rgbd')).toString('base64');
  const deadline=Date.now()+8000;
  while(Date.now()<deadline&&await evaluate('window.seen')!==Number(n))await delay(60);
  await delay(400);
  const shots=await evaluate(`(()=>{
   const $=s=>document.querySelector(s),canvas=$('canvas'),mode=$('#mode');
   const controls=[...document.querySelectorAll('#options select')];
   const saved=controls.map(c=>c.value),images={};
   const set=v=>controls.forEach(c=>c.value=v[c.id]??0);
   const snap=(k,v)=>{set(v);mode.onchange();images[k]=canvas.toDataURL('image/jpeg',.93).split(',')[1]};
   mode.value='c';mode.onchange();images.c=canvas.toDataURL('image/jpeg',.93).split(',')[1];mode.value='remat';
   snap('default',Object.fromEntries(controls.map((c,i)=>[c.id,saved[i]])));
   snap('style1',{top:1,fabric:1,rim:1,blind:1,mug:1});
   snap('style2',{top:2,fabric:2,rim:2,blind:2,mug:2});
   snap('models1',{seat:1,table:1,mug:1,rim:1,blind:1});
   snap('models2',{seat:2,table:2,mug:2,rim:2,blind:2});
   controls.forEach((c,i)=>c.value=saved[i]);mode.onchange();
   return images;
  })()`);
  for(const [k,v] of Object.entries(shots))fs.writeFileSync(path.join(out,n+'-'+k+'.jpg'),Buffer.from(v,'base64'));
  console.log(n,Object.keys(shots).join(','));
 }
})().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>{call('Browser.close');setTimeout(()=>process.exit(),500)});
