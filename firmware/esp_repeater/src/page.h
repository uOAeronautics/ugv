#pragma once
#include <pgmspace.h>

// One self-contained page: no external fonts or scripts, because the device
// is often the only network the browser can reach.
static const char PAGE[] PROGMEM = R"HTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>UGV link</title>
<style>
body{font:15px/1.45 system-ui,sans-serif;margin:0;background:#f6f6f4;color:#1c1c1a}
main{max-width:640px;margin:0 auto;padding:20px 16px 48px}
h1{font-size:20px;margin:0 0 16px}
h2{font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:#666;margin:28px 0 8px}
section{background:#fff;border:1px solid #ddd;border-radius:6px;padding:12px 14px}
dl{display:grid;grid-template-columns:120px 1fr;gap:4px 12px;margin:0}
dt{color:#666}dd{margin:0;word-break:break-all}
label{display:block;margin:10px 0 3px;color:#444}
input,select,button{font:inherit;padding:7px 8px;border:1px solid #bbb;border-radius:4px;background:#fff}
input{width:100%;box-sizing:border-box}
.row{display:flex;gap:8px}.row>*{flex:1}.row button{flex:0 0 auto}
.radios label{display:inline-block;margin-right:16px}
.radios input{width:auto}
button{cursor:pointer}
button.main{background:#17493a;color:#fff;border-color:#17493a}
button.danger{color:#9b1c1c;border-color:#d9a5a5}
#msg{margin-top:10px;min-height:1.4em}
.err{color:#9b1c1c}.ok{color:#17493a}
.hint{color:#777;font-size:13px}
table{width:100%;border-collapse:collapse}th{text-align:left;color:#666;font-weight:normal;font-size:13px}
td,th{padding:5px 6px 5px 0;word-break:break-all}.name{cursor:pointer;color:#17493a}
</style></head><body><main>
<h1>UGV link</h1>

<h2>Status</h2>
<section><dl id="st"></dl></section>

<h2>Clients <span id="ccount" class="hint"></span></h2>
<section><table id="clients"><thead><tr><th>Name</th><th>Address</th><th>MAC</th><th>Connected</th></tr></thead>
<tbody id="cl"></tbody></table>
<p class="hint" id="cnone">No clients. Click a name to label a device; labelled devices keep the same address (.100, .101 in the order named) after the next restart.</p></section>

<h2>Gateway</h2>
<section><dl id="gw"><dt>Router</dt><dd>-</dd><dt>DNS</dt><dd>-</dd><dt>Internet</dt><dd>-</dd></dl>
<div class="row" style="flex:none;margin-top:10px"><button id="test" type="button">Run test</button></div>
<p class="hint">Pings the uplink router, resolves a name and opens a TCP connection to 1.1.1.1:443. Takes a few seconds; some networks drop pings.</p></section>

<h2>Settings</h2>
<section><form id="f" autocomplete="off">
<label for="upSsid">Uplink network</label>
<div class="row"><input id="upSsid" name="upSsid" list="nets" required>
<button type="button" id="scan">Scan</button></div>
<datalist id="nets"></datalist>
<div class="radios" style="margin-top:10px">
<label><input type="radio" name="upMode" value="psk"> Password</label>
<label><input type="radio" name="upMode" value="peap"> WPA2-Enterprise (PEAP)</label></div>
<div id="peap">
<label for="username">Username</label><input id="username" name="username">
<label for="identity">Outer identity <span class="hint">(blank = username)</span></label>
<input id="identity" name="identity"></div>
<label for="upPass">Uplink password <span class="hint" id="upHint"></span></label>
<input id="upPass" name="upPass" type="password">

<label for="apSsid">Access point name</label><input id="apSsid" name="apSsid" required>
<label for="apPass">Access point password <span class="hint">(blank = keep, 8+ characters)</span></label>
<input id="apPass" name="apPass" type="password">
<label for="apIp">Access point address <span class="hint">(must differ from the uplink subnet)</span></label>
<input id="apIp" name="apIp">
<label for="adminPass">Admin password <span class="hint">(blank = keep)</span></label>
<input id="adminPass" name="adminPass" type="password">
<p class="hint">Saving restarts the device.</p>
<div class="row" style="flex:none"><button class="main">Save and restart</button></div>
<div id="msg"></div>
</form></section>

<h2>Device</h2>
<section class="row" style="display:flex">
<button id="reboot" type="button">Restart</button>
<button id="reset" type="button" class="danger">Factory reset</button></section>
</main>
<script>
const $=id=>document.getElementById(id);
const say=(t,c)=>{$('msg').textContent=t;$('msg').className=c||''};
async function api(url,opt){const r=await fetch(url,opt);const j=await r.json();
 if(!r.ok)throw new Error(j.error||r.statusText);return j}
function mode(){return document.querySelector('[name=upMode]:checked').value}
function showMode(){$('peap').style.display=mode()==='peap'?'block':'none'}

async function status(){
 try{const s=await api('/api/status');const rows=[
  ['Uplink',s.uplink+(s.ssid?' ('+s.ssid+')':'')],
  ['Address',s.ip+' via '+s.gateway],['Signal',s.rssi+' dBm, channel '+s.channel],
  ['NAT',s.napt?'on':'off'],['Access point',s.apIp],
  ['Uptime',s.uptime+' s, '+s.heap+' B free']];
  clients(s.clients);
  const dl=$('st');dl.replaceChildren();
  for(const[k,v]of rows){const a=document.createElement('dt'),b=document.createElement('dd');
   a.textContent=k;b.textContent=v;b.style.whiteSpace='pre-line';dl.append(a,b)}
 }catch(e){$('st').replaceChildren();
  const a=document.createElement('dt'),b=document.createElement('dd');
  a.textContent='Device';b.textContent='unreachable: '+e.message;$('st').append(a,b)}
}
function dur(t){const m=Math.floor(t/60);return m?m+'m '+t%60+'s':t+'s'}
function clients(list){
 const body=$('cl');body.replaceChildren();
 $('ccount').textContent=list.length+' of 4';$('cnone').style.display=list.length?'none':'block';
 for(const c of list){const tr=document.createElement('tr');
  [c.name||'(unnamed)',c.ip,c.mac,dur(c.seconds)].forEach((t,i)=>{
   const td=document.createElement('td');td.textContent=t;
   if(i===0){td.className='name';td.onclick=()=>rename(c)}tr.append(td)});
  body.append(tr)}
}
async function rename(c){
 const n=prompt('Name for '+c.mac,c.name||'');if(n===null)return;
 try{await api('/api/label',{method:'POST',body:new URLSearchParams({mac:c.mac,name:n})});status()}
 catch(e){say(e.message,'err')}
}
function ms(v){return v<0?'failed':v+' ms'}
$('test').onclick=async()=>{
 $('test').disabled=true;const dl=$('gw');dl.replaceChildren();
 try{const r=await api('/api/test');
  for(const[k,v]of[['Router',r.gatewayMs],['DNS',r.dnsMs],['Internet',r.internetMs]]){
   const a=document.createElement('dt'),b=document.createElement('dd');a.textContent=k;b.textContent=ms(v);dl.append(a,b)}
 }catch(e){const b=document.createElement('dd');b.textContent=e.message;dl.append(b)}
 $('test').disabled=false};
async function load(){
 const c=await api('/api/config');
 for(const k of['upSsid','username','identity','apSsid','apIp'])$(k).value=c[k]||'';
 document.querySelector('[name=upMode][value='+c.upMode+']').checked=true;
 $('upHint').textContent=c.upPassSet?'(blank = keep saved)':'';
 showMode();
}
async function scan(){
 $('scan').disabled=true;
 for(let i=0;i<20;i++){
  const r=await api('/api/scan');
  if(!r.scanning){const dl=$('nets');dl.replaceChildren();
   for(const n of r.networks){const o=document.createElement('option');
    o.value=n.ssid;o.label=n.rssi+' dBm';dl.append(o)}
   break}
  await new Promise(r=>setTimeout(r,700));
 }
 $('scan').disabled=false;
}
$('scan').onclick=()=>scan().catch(e=>say(e.message,'err'));
document.querySelectorAll('[name=upMode]').forEach(r=>r.onchange=showMode);
$('f').onsubmit=async e=>{e.preventDefault();
 try{await api('/api/config',{method:'POST',body:new URLSearchParams(new FormData($('f')))});
  say('Saved. Restarting; reconnect to the access point if its name or password changed.','ok')}
 catch(x){say(x.message,'err')}};
$('reboot').onclick=()=>api('/api/reboot',{method:'POST'}).then(()=>say('Restarting.','ok'));
$('reset').onclick=()=>{if(confirm('Erase all settings and restart?'))
 api('/api/reset',{method:'POST'}).then(()=>say('Reset. Rejoin the access point with the password it was flashed with.','ok'))};
load().catch(e=>say(e.message,'err'));status();setInterval(status,2000);
</script></body></html>)HTML";
