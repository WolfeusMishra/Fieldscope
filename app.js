const $=s=>document.querySelector(s), video=$('#video'), canvas=$('#overlay'), ctx=canvas.getContext('2d');
let inferenceGeneration=0, stream=null, model=null, active=false, raf=0, lastTime=0, tracks=[], nextId=1, sessionTracks=new Set(), threshold=.55;
const localMode = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname);
const capture = document.createElement('canvas');

async function loadDetector() {
  if (!localMode) {
    for (const url of [
      'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.20.0/dist/tf.min.js',
      'https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js',
    ]) {
      await new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = url;
        script.onload = resolve;
        script.onerror = reject;
        document.head.append(script);
      });
    }
    return cocoSsd.load({base: 'lite_mobilenet_v2'});
  }

  const status = await fetch('/api/model');
  if (!status.ok || (await status.json()).name !== 'EagleOne') {
    throw new Error('Start the EagleOne server with python server.py.');
  }

  return {
    async detect(source, _limit, confidence) {
      const scale = Math.min(1, 640 / Math.max(source.videoWidth, source.videoHeight));
      capture.width = Math.max(1, Math.round(source.videoWidth * scale));
      capture.height = Math.max(1, Math.round(source.videoHeight * scale));
      capture.getContext('2d').drawImage(source, 0, 0, capture.width, capture.height);
      const frame = await new Promise(resolve => capture.toBlob(resolve, 'image/jpeg', 0.8));
      if (!frame) throw new Error('Could not encode the camera frame.');
      const response = await fetch('/api/detect?threshold=' + confidence, {method: 'POST', body: frame});
      if (!response.ok) throw new Error('EagleOne could not process this frame.');
      const xScale = source.videoWidth / capture.width;
      const yScale = source.videoHeight / capture.height;
      const objects = await response.json();
      return objects.map(object => ({
        ...object,
        bbox: object.bbox.map((coordinate, index) => coordinate * (index % 2 ? yScale : xScale)),
      }));
    },
  };
}

const colors=['#c4f26a','#63d8c1','#ffba70','#8cafff','#ff8da1','#d39bff','#f5e76d'];
$('#sessionCode').textContent=Math.random().toString(36).slice(2,7).toUpperCase();
function category(c){if(c==='person')return'person';if(['car','truck','bus','motorcycle','motorbike','bicycle','train'].includes(c))return'vehicle';if(['bird','cat','dog','horse','sheep','cow','elephant','bear','zebra','giraffe'].includes(c))return'animal';return'other'}
function allowed(c){return Array.from(document.querySelectorAll('#chips .active')).length===5||Array.from(document.querySelectorAll('#chips .active')).some(b=>b.dataset.class===category(c)||b.dataset.class==='all')}
$('#chips').addEventListener('click',e=>{const b=e.target.closest('.chip');if(!b)return;b.classList.toggle('active')});
$('#threshold').addEventListener('input',e=>{threshold=Number(e.target.value)/100;$('#thresholdLabel').textContent=e.target.value+'%'});
async function connect(){
  try{stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment'},audio:false});video.srcObject=stream;await video.play();
    $('#welcome').hidden=true;video.style.display='block';canvas.style.display='block';$('#feedLed').classList.add('on');$('#feedState').textContent='CAMERA CONNECTED';$('#viewMessage').textContent='Camera connected · ready to track';$('#runtimeText').textContent='Camera ready';$('#disconnectBtn').disabled=false;$('#trackBtn').disabled=false;
    const devices=await navigator.mediaDevices.enumerateDevices();const cams=devices.filter(d=>d.kind==='videoinput');$('#cameraSelect').innerHTML='';cams.forEach((d,i)=>{let o=document.createElement('option');o.value=d.deviceId;o.textContent=d.label||`Camera ${i+1}`;$('#cameraSelect').append(o)});$('#cameraSelect').disabled=false;$('#cameraSelect').value=stream.getVideoTracks()[0].getSettings().deviceId||cams[0]?.deviceId||'';$('#cameraHint').textContent=`${cams.length} camera${cams.length===1?'':'s'} available · processed in this browser`;resize();
  }catch(e){$('#viewMessage').textContent=e.name==='NotAllowedError'?'Camera permission was denied. Allow access in browser settings.':'Could not connect. Check that a camera is available.';$('#cameraHint').textContent='Camera access requires permission and HTTPS or localhost.'}
}
async function switchCamera(){if(!stream)return;const id=$('#cameraSelect').value;try{stream.getTracks().forEach(t=>t.stop());stream=await navigator.mediaDevices.getUserMedia({video:{deviceId:{exact:id}},audio:false});video.srcObject=stream;await video.play();resize()}catch(e){$('#viewMessage').textContent='Could not switch camera. Reconnect and try again.'}}
function resize(){if(!video.videoWidth)return;canvas.width=video.videoWidth;canvas.height=video.videoHeight;$('#resolution').textContent=`${video.videoWidth} × ${video.videoHeight}`}
async function start(){if(!stream)return;$('#trackBtn').disabled=true;$('#trackBtn span:first-child').textContent='Loading AI model…';$('#runtimeText').textContent='Loading object detection model';try{if(!model)model=await loadDetector();active=true;$('#trackBtn span:first-child').textContent='Pause tracking';$('#trackBtn .play').textContent='Ⅱ';$('#trackingState').classList.add('running');$('#trackingState').innerHTML='<span class="state-dot"></span> TRACKING LIVE';$('#feedState').textContent='TRACKING LIVE';$('#viewMessage').textContent='Detecting objects in real time';$('#runtimeText').textContent='Detection running on your device';detect()}catch(e){$('#runtimeText').textContent=localMode?'EagleOne unavailable. Start it with python server.py.':'Model could not load. Check your internet connection.';$('#trackBtn span:first-child').textContent='Retry tracking'}finally{$('#trackBtn').disabled=false}}
function pause(){inferenceGeneration++;active=false;cancelAnimationFrame(raf);ctx.clearRect(0,0,canvas.width,canvas.height);$('#trackingState').classList.remove('running');$('#trackingState').innerHTML='<span class="state-dot"></span> PAUSED';$('#feedState').textContent='CAMERA CONNECTED';$('#runtimeText').textContent='Tracking paused';$('#trackBtn span:first-child').textContent='Resume tracking';$('#trackBtn .play').textContent='▶'}
async function detect(){if(!active)return;if(!video.videoWidth){raf=requestAnimationFrame(detect);return}const generation=inferenceGeneration, t=performance.now();try{const predictions=await model.detect(video, 20, threshold);if(!active||generation!==inferenceGeneration)return;const objects=predictions.filter(p=>p.score>=threshold&&allowed(p.class));assignTracks(objects);draw(objects);$('#objectCount').textContent=objects.length;$('#trackCount').textContent=sessionTracks.size;const fps=lastTime?Math.round(1000/(t-lastTime)):0;$('#fps').textContent=fps||'—';lastTime=t;renderTypes(objects)}catch(e){if(generation!==inferenceGeneration)return;pause();$('#runtimeText').textContent='Detection paused. Check the camera or restart the local server.'}if(active)raf=requestAnimationFrame(detect)}
function assignTracks(objects){const used=new Set();for(const obj of objects){const[x,y,w,h]=obj.bbox,cx=x+w/2,cy=y+h/2;let best=null,dist=Infinity;for(const tr of tracks){if(used.has(tr.id)||tr.class!==obj.class)continue;const d=Math.hypot(cx-tr.cx,cy-tr.cy);if(d<dist&&d<Math.max(w,h)*.8){dist=d;best=tr}}if(!best)best={id:nextId++,class:obj.class,color:colors[(nextId-2)%colors.length]};best.cx=cx;best.cy=cy;best.bbox=obj.bbox;best.seen=Date.now();obj.track=best;used.add(best.id);sessionTracks.add(best.id)}tracks=[...tracks.filter(tr=>!used.has(tr.id)&&Date.now()-tr.seen<1100), ...objects.map(obj=>obj.track)]}
function draw(objects){ctx.clearRect(0,0,canvas.width,canvas.height);ctx.lineWidth=Math.max(2,canvas.width/500);ctx.font=`600 ${Math.max(12,canvas.width/75)}px Manrope, sans-serif`;for(const o of objects){const[x,y,w,h]=o.bbox,c=o.track.color;ctx.strokeStyle=c;ctx.strokeRect(x,y,w,h);const title=`#${o.track.id}  ${o.class}  ${Math.round(o.score*100)}%`;const tw=ctx.measureText(title).width+14,th=Math.max(23,canvas.width/42);ctx.fillStyle=c;ctx.fillRect(x,Math.max(0,y-th),tw,th);ctx.fillStyle='#111810';ctx.fillText(title,x+7,Math.max(15,y-th/2+5))}}
function renderTypes(objects){const counts={};objects.forEach(o=>counts[o.class]=(counts[o.class]||0)+1);$('#detectedTypes').innerHTML=Object.keys(counts).length?Object.entries(counts).map(([k,v])=>`<span class="type-pill">${k} · ${v}</span>`).join(''):'<span class="empty-type">Nothing detected yet</span>'}
function disconnect(){inferenceGeneration++;active=false;cancelAnimationFrame(raf);stream?.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;video.style.display='none';canvas.style.display='none';ctx.clearRect(0,0,canvas.width,canvas.height);$('#welcome').hidden=false;$('#feedLed').classList.remove('on');$('#feedState').textContent='NOT CONNECTED';$('#viewMessage').textContent='Waiting for camera connection';$('#runtimeText').textContent='Ready when you are';$('#resolution').textContent='— × —';$('#cameraSelect').disabled=true;$('#cameraSelect').innerHTML='<option>Connect a camera first</option>';$('#trackBtn').disabled=true;$('#trackBtn span:first-child').textContent='Start tracking';$('#disconnectBtn').disabled=true;$('#trackingState').classList.remove('running');$('#trackingState').innerHTML='<span class="state-dot"></span> STANDBY';$('#objectCount').textContent='0';$('#fps').textContent='—';$('#detectedTypes').innerHTML='<span class="empty-type">Nothing detected yet</span>'}
$('#connectBtn').addEventListener('click',connect);$('#disconnectBtn').addEventListener('click',disconnect);$('#cameraSelect').addEventListener('change',switchCamera);$('#trackBtn').addEventListener('click',()=>active?pause():start());$('#helpBtn').addEventListener('click',()=>$('#helpDialog').showModal());$('#closeHelp').addEventListener('click',()=>$('#helpDialog').close());window.addEventListener('resize',resize);window.addEventListener('beforeunload',()=>stream?.getTracks().forEach(t=>t.stop()));
