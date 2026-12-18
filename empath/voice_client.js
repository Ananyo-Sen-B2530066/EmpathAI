// The AudioContext resamples the microphone to 16 kHz. The worklet only
// collects short blocks; recognition and model inference never run here.
const processor = `class Capture extends AudioWorkletProcessor {
  constructor(){super();this.block=new Float32Array(320);this.pos=0}
  process(inputs){
    const samples=inputs[0][0];
    if(samples) for(const x of samples){
      this.block[this.pos++]=x;
      if(this.pos===320){this.port.postMessage(this.block);this.pos=0}
    }
    return true;
  }
}
registerProcessor("empath-capture", Capture);`;

export default function(component) {
  const {parentElement: root, data, setTriggerValue} = component;
  const button = root.querySelector(".call"), camera = root.querySelector("input");
  const status = root.querySelector(".status"), partial = root.querySelector(".partial");
  const history = root.querySelector(".history");
  let call = null;

  function append(label, text, source) {
    const p = document.createElement("p");
    const who = document.createElement("strong");
    who.textContent = label + ": ";
    p.append(who, document.createTextNode(text));
    if (source) {
      const cite = document.createElement("small");
      cite.textContent = `Source: ${source.title} · ${source.ref}`;
      p.append(document.createElement("br"), cite);
    }
    history.append(p);
    history.scrollTop = history.scrollHeight;
  }
  function silence(c) {
    for (const node of c.playing) { try { node.stop(); } catch {} }
    c.playing.clear();
    c.next = 0;
    clearTimeout(c.playbackTimer);
  }
  function stop(c, message, refresh=false) {
    if (!c || call !== c) return;
    call = null;
    clearInterval(c.heartbeat);
    clearTimeout(c.connectTimer);
    silence(c);
    c.capture?.disconnect();
    for (const stream of c.streams) stream.getTracks().forEach(t => t.stop());
    c.ws?.close();
    c.ctx?.close().catch(()=>{});
    camera.disabled = false;
    button.textContent = "Start live call";
    partial.textContent = "";
    status.textContent = message;
    if (refresh) setTriggerValue("finished", true);
  }
  function pcmBlock(c, samples) {
    if (call !== c || !c.ready) return;
    if (c.ws.bufferedAmount > 128000) {
      stop(c, "Connection is too slow. Reconnect or use text chat.");
      return;
    }
    let energy = 0;
    const pcm = new Int16Array(samples.length);
    for(let i=0;i<samples.length;i++) {
      const x = Math.max(-1,Math.min(1,samples[i]));
      energy += x*x;
      pcm[i] = Math.round(x*32767);
    }
    const rms = Math.sqrt(energy/samples.length);
    const speaking = c.playing.size > 0;
    const threshold = Math.max(speaking ? .016 : .006, Math.min(.035, 2.8*c.noiseFloor));
    const voiced = rms > threshold;
    if (!c.active && !speaking && !voiced) c.noiseFloor = .96*c.noiseFloor + .04*rms;
    c.voiced = voiced ? Math.min(6,c.voiced+1) : Math.max(0,c.voiced-2);
    if (!c.active) {
      c.pre.push(pcm);
      if (c.pre.length > 25) c.pre.shift();
      if (c.voiced < (speaking ? 6 : 3)) return;
      c.active = true;
      c.turn++;
      c.quiet = c.frames = 0;
      silence(c); // Barge in immediately, including already scheduled audio.
      status.textContent = "Listening to you…";
      c.ws.send(JSON.stringify({type:"start"}));
      for (const frame of c.pre) c.ws.send(frame.buffer);
      c.pre = [];
    } else c.ws.send(pcm.buffer);
    c.frames++;
    c.quiet = voiced ? 0 : c.quiet+1;
    if (c.frames===5 && c.video && c.video.readyState >= 2) {
      const canvas = document.createElement("canvas");
      canvas.width=320; canvas.height=240;
      canvas.getContext("2d").drawImage(c.video,0,0,320,240);
      c.ws.send(JSON.stringify({type:"frame",jpeg:canvas.toDataURL("image/jpeg",.7).split(",")[1]}));
    }
    // Leave a little extra space for a mid-sentence hesitation or correction.
    const unfinished=/\b(my|the|and|because|meant|to|about|actually)$/i.test(partial.textContent);
    if (c.quiet < (unfinished ? 75 : 45) && c.frames < 1450) return;
    c.ws.send(JSON.stringify({type:"end"}));
    c.active=false;
    status.textContent="Finding an answer…";
  }
  function event(c, msg) {
    if (call !== c) return;
    if (msg.type==="error") {stop(c,msg.text+" You can use text chat.");return;}
    if (msg.type==="ready") {
      clearTimeout(c.connectTimer); c.ready=true;status.textContent="Listening. Speak whenever you’re ready.";
      c.heartbeat=setInterval(()=>c.ws.send(JSON.stringify({type:"status"})),1500);
    }
    if (msg.type==="partial" && msg.turn===c.turn) partial.textContent=msg.text;
    if (msg.type==="final") {
      if (msg.turn===c.turn) partial.textContent="";
      if (msg.text) append("You",msg.text);
      else status.textContent="I didn’t catch that. Please try again.";
    }
    if (msg.type==="reply") {append("EmpathAI",msg.text,msg.source);c.saved=true;}
    if (msg.type==="handoff") {stop(c,"Call ended. Continue with the representative in chat.",true);return;}
    if (msg.turn!==c.turn) return;
    if (msg.type==="audio") {
      const bytes=Uint8Array.from(atob(msg.pcm),x=>x.charCodeAt(0));
      const pcm=new Int16Array(bytes.buffer);
      const buffer=c.ctx.createBuffer(1,pcm.length,msg.rate);
      const channel=buffer.getChannelData(0);
      for(let i=0;i<pcm.length;i++) channel[i]=pcm[i]/32768;
      const node=c.ctx.createBufferSource();
      node.buffer=buffer;node.connect(c.ctx.destination);
      c.playing.add(node);node.onended=()=>c.playing.delete(node);
      c.next=Math.max(c.ctx.currentTime+.015,c.next);
      node.start(c.next);c.next+=buffer.duration;
      status.textContent="Speaking · interrupt at any time";
    }
    if (msg.type==="done") {
      c.playbackTimer=setTimeout(()=>{
        if(call!==c) return;
        if(msg.status!=="open") stop(c,"Call complete. Continue in chat.",true);
        else status.textContent="Listening. Speak whenever you’re ready.";
      },Math.max(0,(c.next-c.ctx.currentTime)*1000));
    }
  }
  async function start() {
    const c={streams:[],playing:new Set(),turn:0,next:0,pre:[],voiced:0,noiseFloor:.002};
    call=c;button.textContent="End live call";camera.disabled=true;
    status.textContent="Requesting microphone access…";
    try {
      if (!navigator.mediaDevices || !window.AudioWorkletNode) throw Error("Live audio requires a supported browser on localhost.");
      c.ctx=new AudioContext({sampleRate:16000});
      await c.ctx.resume();
      const mic=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true,channelCount:1}});
      if(call!==c){mic.getTracks().forEach(t=>t.stop());return;}
      c.streams.push(mic);
      mic.getAudioTracks()[0].onended=()=>stop(c,"Microphone disconnected. Reconnect or type below.");
      if(camera.checked) {
        try {
          const cam=await navigator.mediaDevices.getUserMedia({video:{width:320,height:240,frameRate:4}});
          if(call!==c){cam.getTracks().forEach(t=>t.stop());return;}
          c.streams.push(cam);c.video=document.createElement("video");c.video.muted=true;
          c.video.srcObject=cam;await c.video.play();
        } catch {append("Camera","Unavailable. Continuing with audio only.");}
      }
      if(call!==c) return;
      const url=URL.createObjectURL(new Blob([processor],{type:"text/javascript"}));
      try {await c.ctx.audioWorklet.addModule(url);} finally {URL.revokeObjectURL(url);}
      if(call!==c) return;
      c.capture=new AudioWorkletNode(c.ctx,"empath-capture");
      c.ctx.createMediaStreamSource(mic).connect(c.capture);
      const muted=c.ctx.createGain();muted.gain.value=0;c.capture.connect(muted).connect(c.ctx.destination);
      c.capture.port.onmessage=e=>pcmBlock(c,e.data);
      c.ws=new WebSocket(`ws://127.0.0.1:${data.port}`);
      c.ws.onopen=()=>c.ws.send(JSON.stringify({token:data.token}));
      c.ws.onmessage=e=>event(c,JSON.parse(e.data));
      c.ws.onerror=()=>stop(c,"Voice connection failed. Retry or use text chat.");
      c.ws.onclose=()=>stop(c,"Voice disconnected. Refresh the conversation before retrying.");
      status.textContent="Connecting the live recognizer…";
      c.connectTimer=setTimeout(()=>stop(c,"Voice setup timed out. Retry or type below."),15000);
    } catch(err) {
      const message=err.name==="NotAllowedError"?"Microphone permission denied. Allow it in browser settings or use text chat.":`Voice unavailable: ${err.message}`;
      stop(c,message);
    }
  }
  button.onclick=()=>call ? stop(call,"Microphone and camera are off.",call.saved) : start();
  const leave=()=>stop(call,"Call ended.");
  window.addEventListener("pagehide",leave);
  return ()=>{window.removeEventListener("pagehide",leave);leave();};
}
