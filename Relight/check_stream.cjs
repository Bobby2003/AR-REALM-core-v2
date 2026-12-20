// Launch a separate headless browser for this local viewer only.
const fs=require('node:fs'),path=require('node:path'),os=require('node:os');
const out=path.join(__dirname,'out','stream');
fs.mkdirSync(out,{recursive:true});
const record=process.argv[2]==='record';
const movie=process.argv[2]==='movie';
const frames=path.join(__dirname,'out','movie','frames');
const timeline=[];
if(movie)fs.mkdirSync(frames,{recursive:true});
const live=process.argv[2]==='live'||record;
const proc=require('node:child_process').spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',
 ['--headless=new','--no-first-run','--disable-background-networking','--disable-sync','--remote-debugging-pipe','--user-data-dir='+fs.mkdtempSync(path.join(os.tmpdir(),'relight-'))],
 {stdio:['ignore','ignore','inherit','pipe','pipe'],windowsHide:true});
let pending={},id=0,buf='',sessionId;
proc.stdio[4].setEncoding('utf8').on('data',data=>{
 const lines=(buf+data).split('\0');buf=lines.pop();
 for(const line of lines){
   const msg=JSON.parse(line);
   if(msg.method==='Runtime.bindingCalled'&&msg.params.name==='movieFrame'){
     const {seq,stamp,now,c,remat}=JSON.parse(msg.params.payload);
     for(const [name,data] of Object.entries({c,remat}))
       fs.writeFileSync(path.join(frames,seq+'-'+name+'.jpg'),Buffer.from(data,'base64'));
     timeline.push({seq,stamp,now});
     if(timeline.length%150===1)console.log('Captured',seq);
   }
   if(msg.method==='Runtime.bindingCalled'&&msg.params.name==='saveFrame'){
     const {f,images}=JSON.parse(msg.params.payload);
     fs.writeFileSync(path.join(out,f.seq+'.json'),JSON.stringify({...f,online:true}));
     for(const [name,data] of Object.entries(images))
       fs.writeFileSync(path.join(out,f.seq+'-'+name+'.jpg'),Buffer.from(data,'base64'));
     console.log('browser capture',f.seq);
   }
   if(msg.id){pending[msg.id](msg.result||msg.error);delete pending[msg.id]}
   if(msg.method==='Runtime.exceptionThrown')console.error(msg.params.exceptionDetails.exception?.description);
 }
});
function call(method,params={}){
 return new Promise(resolve=>{
  pending[++id]=resolve;
  proc.stdio[3].write(JSON.stringify({id,method,params,sessionId})+'\0');
 });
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
 if(movie){
   await call('Runtime.addBinding',{name:'movieFrame'});
   await call('Page.navigate',{url:'http://127.0.0.1:8791/stream.html?movie=1&mode=remat'});
   const deadline=Date.now()+100000;
   while(Date.now()<deadline&&timeline.at(-1)?.seq!==1362)await delay(250);
   if(timeline.length<2||timeline.at(-1).seq!==1362)throw Error('Incomplete replay');
   fs.writeFileSync(path.join(frames,'timeline.json'),JSON.stringify(timeline));
   console.log('Recorded',timeline.length,timeline[0],timeline.at(-1));
   return;
 }
 if(record)await call('Runtime.addBinding',{name:'saveFrame'});
 await call('Page.navigate',{url:'http://127.0.0.1:8791/stream.html'+(record?'?record=1':live?'':'?audit=1')});
 await delay(2000);
 console.log(await evaluate("document.querySelector('aside')?.textContent"));
 if(process.argv[2]==='ui'){
   await call('Page.navigate',{url:'http://127.0.0.1:8791/stream.html'});
   await delay(2300);
   const ok=await evaluate(`(()=>{
     const canvas=document.querySelector('canvas'),boxes=[...document.querySelectorAll('fieldset input')];
     const initial=canvas.toDataURL();
     boxes.forEach(x=>x.click());
     const plain=canvas.toDataURL();
     const mode=document.querySelector('select');mode.value='r';mode.onchange();
     return [canvas.width,canvas.height,boxes.length,initial!==plain,canvas.toDataURL()===plain,canvas.getContext('webgl2').getError()];
   })()`);
   console.log('width height controls change matches-r glError',ok);
   if(!ok[4]||ok[5]!==0)throw Error('Material controls failed');
   await call('Page.navigate',{url:'http://127.0.0.1:8791/review.html?online=1'});
   await delay(1200);
   const ready=await evaluate("document.querySelector('img')?.naturalWidth>0 && document.querySelectorAll('button:enabled').length===10");
   if(!ready)throw Error('Review failed to load');
   console.log('Review ready');
   await call('Page.navigate',{url:'http://127.0.0.1:8791/stream_compare.html'});
   await delay(1000);
   const comparison=await evaluate(`[...document.images].length===2 &&
       [...document.images].every(x=>x.naturalWidth===640) &&
       document.images[0].src!==document.images[1].src`);
   if(!comparison)throw Error('Comparison images failed to load');
   console.log('Comparison ready');
   return;
 }
 if(live){
  await evaluate("window.times=[];document.querySelector('canvas').addEventListener('present',e=>times.push(e.detail));true");
  await delay(record?58000:20000);
  const a=await evaluate('times');
  if(a.length<2)throw Error('No advancing RGB-D frames in the measurement interval');
  fs.writeFileSync(path.join(out,'times.json'),JSON.stringify(a));
  const ms=a.map(r=>r[2]-r[1]).sort((x,y)=>x-y);
  console.log('frames fps median p95',a.length,(a.length-1)*1000/(a.at(-1)[2]-a[0][2]),ms[ms.length>>1],ms[Math.floor(ms.length*.95)]);
 }else{
  for(const n of process.argv.slice(2).map(Number)){
    const imgs=await evaluate('capture('+n+')');
    const packet=fs.readFileSync(path.join(__dirname,'scan','sample'+n+'.rgbd'));
    const meta=JSON.parse(packet.subarray(4,4+packet.readUInt32LE()).toString());
    fs.writeFileSync(path.join(out,n+'.json'),JSON.stringify(meta));
    imgs.forEach((x,i)=>fs.writeFileSync(path.join(out,n+'-'+['c','t','v','r','remat','mask','off'][i]+'.jpg'),Buffer.from(x,'base64')));
    console.log(n);
  }
 }
})().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>{sessionId=undefined;call('Browser.close')});
