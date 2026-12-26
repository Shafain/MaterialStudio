"use strict";
(()=>{
const root=document.getElementById('studio-x'), q=name=>document.querySelector('#sx-'+name), all=s=>[...document.querySelectorAll(s)]
const marks={
 folder:'M2 6v13a1 1 0 0 0 1 1h18a1 1 0 0 0 1-1V8H11L9 4H3a1 1 0 0 0-1 1Z',
 tiles:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
 tune:'M3 6h4m4 0h10M3 17h10m4 0h4M7 4h4v4H7z M13 15h4v4h-4z',
 flask:'M8 2h8m-6 0v7l-7 11q0 1 1 1h16q1 0 1-1L14 9V2M7 14h10',
 up:'M12 16V3m-5 5 5-5 5 5M3 15v5h18v-5',
 out:'M14 3h7v7M21 3 11 13m-1-8H4v15h15v-6',
 undo:'M4 4v6h6 M4 10q12-12 16 0 2 10-11 9',redo:'M20 4v6h-6M20 10Q8-2 4 10q-2 10 11 9',
 sun:'M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5M12 8a4 4 0 1 0 0 8 4 4 0 1 0 0-8',
 spark:'M9 4l2.5 6.5L18 13l-6.5 2.5L9 22l-2.5-6.5L0 13l6.5-2.5ZM19 2v7m-3.5-3.5h7',
 next:'m9 6 6 6-6 6',down:'m6 9 6 6 6-6',
 locked:'M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3M12 14v3',open:'M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0'
}
const icon=name=>'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linejoin="round" stroke-linecap="round" stroke-width="1.75" aria-hidden="true"><path d="'+marks[name]+'"/></svg>'
all('[data-i]').forEach(i=>i.outerHTML=icon(i.dataset.i))
const names=['Roughness','Metalness','Normal strength','Brightness','Height','Clear coat','Coat roughness'],limit=[[0,1],[0,1],[0,1.5],[.55,1.35],[0,1],[0,1],[.05,.6]]

const maps=['Base color','Normal','Roughness','Metalness','Height']
const patterns=['marble','leather','nickel','walnut','canvas','steel','concrete','plastic']
const copy=structuredClone
let proj, library, catalog, bridge, timer, busy=false, ready=false, selected, output, runs=[], training={}, study={}
let page='edit',pane='props',view='edited',map=-1,pending=false,started=0
const current=()=>proj.stack[proj.at]
const message=text=>q('status').textContent=text
const frames=maps.map((name,i)=>{
 const el=document.createElement('button'),c=document.createElement('canvas')
 c.width=152;c.height=112;el.append(c,document.createTextNode(name))
 el.onclick=()=>{map=map===i?-1:i;render()}
 q('maps').append(el);return c
})
function slider(el,val){
 el.value=val;el.style.setProperty('--pct',100*(val-Number(el.min))/(Number(el.max)-Number(el.min))+'%')
}
const fields=names.map((name,i)=>{
 const wrap=document.createElement('div');wrap.className='field'
 wrap.innerHTML='<div class="h"><label for="sx-f'+i+'">'+name+'</label><output for="sx-f'+i+'"></output><button class="flat lock" aria-label="Lock '+name.toLowerCase()+' for presets and suggestions"></button></div><input id="sx-f'+i+'" type="range" min="'+limit[i][0]+'" max="'+limit[i][1]+'" step="0.01">'
 q(i<4?'core':'extra').appendChild(wrap)
 const input=wrap.querySelector('input'),out=wrap.querySelector('output'),pad=wrap.querySelector('button')
 input.oninput=()=>{
  let ans=copy(current());ans.v[i]=input.valueAsNumber;ans.title=name+'  '+ans.v[i].toFixed(2)
  if(view==='original')view='edited'
  pendingEdit=ans
  out.textContent=ans.v[i].toFixed(2);slider(input,ans.v[i]);updateStage()
 }
 input.onchange=()=>{if(pendingEdit){const ans=pendingEdit;pendingEdit=null;commit(ans)}}
 pad.onclick=()=>{proj.lock[i]=!proj.lock[i];message(name+(proj.lock[i]?' protected from suggestions and presets':' unlocked'));sync()}
 return {input,out,pad}
})
let pendingEdit=null


function box(text,confirm=null,label="OK"){
 q('error').textContent=text;q('no').hidden=!confirm
 q('ok').textContent=label
 q('ok').onclick=()=>{q('alert').close();if(confirm)confirm()}
 q('alert').showModal()
}
q('no').onclick=()=>q('alert').close()
q('wait').oncancel=e=>e.preventDefault()
function working(label){
 busy=!!label;clearInterval(timer)
 if(busy){
  q('busy').textContent=label;started=Date.now();q('elapsed').textContent='Starting…'
  timer=setInterval(()=>{q('elapsed').textContent=((Date.now()-started)/1000).toFixed(0)+' seconds elapsed'},1000)
  q('wait').showModal()
 }else q('wait').close()
}
function save(){
 if(bridge&&proj&&!busy){
  proj.view=view
  bridge.request(JSON.stringify({action:'save',project:proj}))
 }
}
function request(action,extra={}){
 if(busy)return
 const msg={init:"Opening Material Studio",project:"Opening project",upload:"Loading texture",mask:"Loading mask",
   extract:"Generating PBR maps",suggest:"Starting AI review",export:"Preparing export",benchmark:"Preparing study",
   approve:"Recording approved example",train:"Loading local Qwen3.5 2B",adapter:"Selecting adapter"}[action]
 if(msg)working(msg)
 bridge.request(JSON.stringify({action,project:proj,...extra}))
}
function updateStage(){
 all('[data-view]').forEach(b=>b.setAttribute('aria-pressed',String(view===b.dataset.view)))
 if(!pending){
  pending=true;requestAnimationFrame(()=>{
   pending=false;if(proj&&page==='edit')preview.draw(proj,(pendingEdit||current()).v,map,frames)
  })
 }
}
function sync(){render();save()}
function commit(v){
 proj.stack=proj.stack.slice(0,proj.at+1)
 proj.stack.push(v)
 if(proj.stack.length>60)proj.stack.splice(1,1)
 proj.at=proj.stack.length-1
 message(v.title);sync()
}
function undoTo(i){
 if(i<0||i>=proj.stack.length)return
 proj.at=i;message(current().title);sync()
}
function apply(p,v,fromSuggestion,title){
 const prev=current(),values=v.map((x,i)=>proj.lock[i]?prev.v[i]:x)
 page='edit';pane='props';map=-1;view='edited'
 commit({p,v:values,base:[...values],ai:fromSuggestion,title,job:fromSuggestion?prev.job:"",prompt:fromSuggestion?prev.prompt:""})
}
function grid(){
 const isPreset=page==='presets', el=q(page)
 q('applyto').textContent='Apply settings to '+proj.name+' · Locked values stay fixed'
 el.replaceChildren()
 const samples=isPreset?library:catalog
 samples.forEach((item,i)=>{
  const btn=document.createElement('button'),caption=document.createElement('div'),title=document.createElement('strong')
  const sub=document.createElement('div'),picture=new Image()
  btn.className='tile';caption.className='caption';sub.className='muted'
  picture.src=isPreset?'../assets/'+patterns[i]+'.png':item.image;picture.alt=''
  title.textContent=isPreset?item[0]:item.name
  sub.textContent=isPreset?'Roughness '+item[1][0].toFixed(2):(item.sample?'Sample':'Project')+' · '+(item.id===proj.id?current().title:item.method)
  btn.setAttribute('aria-pressed',String(isPreset?i===current().p:item.id===proj.id))
  btn.onclick=()=>{
   if(isPreset)apply(i,item[1],false,'Preset · '+item[0])
   else request('project',{key:item.id})
  }
  caption.append(title,sub);btn.append(picture,caption);el.append(btn)
 })
}
function stamp(r){return new Date(r.time*1000).toLocaleString()}
function options(el,values,active){
 el.replaceChildren()
 values.forEach(([id,name])=>el.add(new Option(name,id,false,id===active)))
}
function table(el,rows){
 const t=document.createElement('table')
 for(const row of rows){const tr=t.insertRow();for(const value of row)tr.insertCell().textContent=value}
 el.append(t)
}
function paragraph(el,text,cls='lab-note'){
 const node=document.createElement('div');node.className=cls;node.textContent=text;el.append(node)
}
const num=x=>x==null?'—':x.toLocaleString()
function viewRun(){
 const r=runs.find(x=>x.id===q('runs').value)
 selected=r
 const metrics=q('metrics'),rules=q('rules')
 metrics.replaceChildren();rules.replaceChildren()
 const active=r&&r.status==='complete'
 all('[data-screen=lab] [data-open]').filter(b=>['result','scene','metrics'].includes(b.dataset.open))
   .forEach(b=>b.hidden=!r||(b.dataset.open==='scene'&&!(active&&r.include?.[0])))
 if(!r){paragraph(metrics,'Run an AI suggestion or export to record measurements.');return}
 const t=r.token_usage||{}
 table(metrics,[['Elapsed',r.elapsed_s+' s'],['Peak device VRAM',num(r.peak_device_mib)+' MiB'],
  ['CHORD',r.cached?'Cached':'Fresh'],['Input / output',num(t.input_tokens)+' / '+num(t.output_tokens)],
  ['Embedding tokens',num(t.embedding_input_tokens)],['Corrections',r.revisions],['State',r.status]])
 if(r.error)paragraph(metrics,r.error)
 if(r.observation)paragraph(metrics,r.observation)
 if(r.retrieved?.length){
  const head=document.createElement('h4');head.textContent='Retrieved shader notes';rules.append(head)
  for(const note of r.retrieved){
   const card=document.createElement('div'),title=document.createElement('b')
   card.className='rule';title.textContent=note.id+' · '+Number(note.score).toFixed(3)
   card.append(title,document.createTextNode(note.text));paragraph(card,note.source,'muted')
   rules.append(card)
  }
 }
 const d=document.createElement('details'),sum=document.createElement('summary')
 sum.textContent='Stage timings';d.append(sum)
 table(d,r.stages.map(t=>[t.name,t.seconds==null?'—':t.seconds+' s']))
 if(r.calls?.length)table(d,r.calls.map(c=>[c.phase,num(c.input_tokens)+' in / '+num(c.output_tokens)+' out']))
 rules.append(d)
}
function lab(){
 const s=current()
 q('labname').textContent=proj.name
 q('example').textContent=s.ai?'Latest AI controls and your corrections':'Starting controls and your edits'
 q('baseline').textContent=s.ai?'Suggested':'Initial'
 q('diff').innerHTML=names.map((nm,i)=>'<tr><td>'+nm+'</td><td>'+s.base[i].toFixed(2)+'</td><td>'+s.v[i].toFixed(2)+'</td></tr>').join('')
 q('caption').value=s.prompt||proj.prompt
 q('count').textContent=training.count+' approved · '+training.textures+' textures'
 q('trainingstatus').textContent=training.message
 q('train').disabled=!training.ready
 options(q('adapter'),[['','No adapter'],...training.adapters.map(k=>[k,k])],training.active)
 const curve=q('curve');curve.replaceChildren()
 if(training.loss?.length){
  paragraph(curve,'Average loss per epoch')
  table(curve,[['Epoch','Train','Validation'],...training.loss.map((v,i)=>[i+1,v.train.toFixed(4),v.validation.toFixed(4)])])
 }
 const tokens=runs.reduce((a,r)=>a+(r.token_usage?.total_tokens||0),0)
 const missing=runs.some(r=>r.token_usage?.total_tokens==null)
 q('total').textContent=runs.length+(runs.length===1?' run':' runs')+' · '+num(tokens)+' Qwen tokens across this project'+(missing?' (partial)':'')
 q('tokens').disabled=!runs.length
 options(q('runs'),runs.map(r=>[r.id,stamp(r)+' · '+r.method+' · '+r.status]),selected?.id)
 q('runs').hidden=!runs.length
 q('studio-placeholder')?.remove()
 q('study').replaceChildren()
 if(Object.keys(study).length)table(q('study'),Object.entries(study).map(([name,v])=>[name,v.valid_exports+' / '+v.attempts+' valid']))
 q('runs').onchange=viewRun;viewRun()
}
function exportList(){
 const opts=all('[data-package]').map(el=>el.checked),el=q('files')
 q('exportname').textContent=proj.name+' · '+q('shape').options[proj.shape].text+' · '+q('preset').textContent
 const items=[]
 if(opts[0])items.push('material.blend · original and edited','comparison.png · matched Cycles views')
 if(opts[1])maps.forEach(m=>items.push(m.toLowerCase().replace(' ','')+'.png · '+q('size').value))
 if(opts[2])items.push('settings.json')
 q('build').disabled=!items.length
 if(!items.length)items.push('No outputs selected')
 el.replaceChildren()
 items.forEach(t=>paragraph(el,t,'option'))
 q('recent').hidden=!output
 q('sample').hidden=!!output||proj.id!=='marble'
 q('recent').querySelector('[data-open=scene]').hidden=!output?.include?.[0]
}
function render(){
 if(!proj)return
 all('[data-to]').forEach(b=>{if(b.closest('nav'))b.setAttribute('aria-pressed',String(b.dataset.to===page))})
 all('[data-screen]').forEach(e=>e.hidden=e.dataset.screen!==page)
 if(page==='projects'||page==='presets'){grid();return}
 if(page==='lab'){lab();return}
 if(page==='export'){exportList();return}
 q('props').hidden=pane!=='props';q('history').hidden=pane!=='history'
 all('[data-pane]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.pane===pane)))
 const s=current()
 q('preset').textContent=library[s.p]?.[0]||'From texture'
 q('restore').textContent=s.ai?'Restore suggestion':s.p>=0?'Restore preset':'Restore initial values'
 q('undo').disabled=proj.at===0;q('redo').disabled=proj.at===proj.stack.length-1
 q('method').options[2].disabled=!training.active;q('method').value=proj.mode
 q('rough').value=proj.rough;q('metal').value=proj.metal
 q('masknote').textContent=proj.metal==='custom'?'White edits metalness. Black preserves the original map.':''
 fields.forEach(({input,out,pad},i)=>{
  slider(input,s.v[i]);out.textContent=s.v[i].toFixed(2)
  pad.innerHTML=icon(proj.lock[i]?'locked':'open');pad.setAttribute('aria-pressed',String(proj.lock[i]))
 })
 if(pane==='history'){
  const container=q('changes');container.replaceChildren()
  proj.stack.forEach((version,i)=>{
   const b=document.createElement('button');b.className='event';b.textContent=version.title
   b.setAttribute('aria-pressed',String(i===proj.at));b.onclick=()=>undoTo(i);container.prepend(b)
  })
 }
 slider(q('light'),proj.angle);q('deg').textContent=proj.angle+'°';q('shape').selectedIndex=proj.shape
 q('comparison').hidden=q('lamp').hidden=map>=0;q('mapbar').hidden=map<0
 q('mapname').textContent=map>=0?maps[map]:''
 frames.forEach((c,i)=>c.parentElement.setAttribute('aria-pressed',String(map===i)))
 q('collapse').textContent=q('maps').hidden?'Show':'Hide'
 q('collapse').setAttribute('aria-expanded',String(!q('maps').hidden))
 q('origin').textContent=ready?'CHORD maps · live preview':'Draft shading · awaiting CHORD'
 q('extract').hidden=ready
 updateStage()
}
function navigate(target){
 page=target;window.scrollTo(0,0)
 all('.screen').forEach(e=>e.scrollTop=0)
 message(({edit:'Local project · changes saved automatically',projects:'Local projects',lab:'Training uses only examples you approve',presets:'Presets change unlocked properties',export:'Each export creates a new folder'})[page])
 render()
}
all('[data-to]').forEach(b=>b.onclick=()=>navigate(b.dataset.to))
all('[data-view]').forEach(b=>b.onclick=()=>{view=b.dataset.view;sync()})
all('[data-pane]').forEach(b=>b.onclick=()=>{pane=b.dataset.pane;render()})
all('[data-upload]').forEach(b=>b.onclick=()=>request('upload'))
all('[data-open]').forEach(b=>b.onclick=()=>request('open',{target:b.dataset.open,
 job:(b.closest('#sx-recent')?output:selected)?.id}))
q('shape').onchange=()=>{proj.shape=q('shape').selectedIndex;sync()}
q('light').oninput=()=>{proj.angle=q('light').valueAsNumber;slider(q('light'),proj.angle);q('deg').textContent=proj.angle+'°';updateStage()}
q('light').onchange=save
q('collapse').onclick=()=>{q('maps').hidden=!q('maps').hidden;if(q('maps').hidden)map=-1;render()}
q('back').onclick=()=>{map=-1;render()}
q('undo').onclick=()=>undoTo(proj.at-1);q('redo').onclick=()=>undoTo(proj.at+1)
q('restore').onclick=()=>{const s=current();apply(s.p,s.base,s.ai,s.ai?'Restored suggestion':'Restored starting values')}
q('approve').onclick=()=>request('approve',{caption:q('caption').value.trim()})
q('train').onclick=()=>box('Start a local LoRA training run with the approved dataset? This uses the GPU and saves a separate adapter. The current model stays available.',()=>request('train'),'Start training')
q('adapter').onchange=()=>request('adapter',{name:q('adapter').value})
q('bench').onclick=()=>box('Run all 48 experiments with fresh CHORD estimates? Allow several GB of disk space and keep the laptop connected to power.',()=>request('benchmark'),'Start study')
q('prompt').oninput=()=>{proj.prompt=q('prompt').value;save()}
q('method').onchange=()=>{proj.mode=q('method').value;save()}
q('rough').onchange=()=>{proj.rough=q('rough').value;sync()}
q('metal').onchange=()=>{
 if(q('metal').value==='custom'&&!hasMask){q('metal').value=proj.metal;request('mask');return}
 proj.metal=q('metal').value;sync()
}
q('mask').onclick=()=>request('mask')
q('extract').onclick=()=>request('extract')
q('suggest').onclick=()=>{
 if(!proj.prompt.trim()){q('prompt').focus();message('Enter a request first. Sliders work without a prompt.');return}
 request('suggest')
}
all('[data-package],#sx-size').forEach(el=>el.onchange=exportList)
q('build').onclick=()=>request('export',{options:{size:q('size').selectedIndex?2048:1024,include:all('[data-package]').map(el=>el.checked)}})
q('dismiss').onclick=()=>{q('result').close();navigate('edit')}
q('lablink').onclick=()=>{q('result').close();navigate('lab')}
document.addEventListener('keydown',e=>{
 if(busy||!proj||document.querySelector('dialog[open]')||/INPUT|TEXTAREA|SELECT/.test(e.target.tagName))return
 if(e.ctrlKey&&page==='edit'&&['z','y'].includes(e.key.toLowerCase())){
  e.preventDefault();undoTo(proj.at+(e.key.toLowerCase()==='z'&&!e.shiftKey?-1:1))
 }
})
let hasMask=false
async function receive(raw){
 const data=JSON.parse(raw)
 if(data.cancelled){working('');return}
 const action=data.action
 if(action==='refresh'){
  runs=data.jobs;selected=runs[0]
  q('runtime').textContent='Local  /  '+runs.reduce((a,r)=>a+(r.token_usage?.total_tokens||0),0).toLocaleString()+' Qwen tokens'+(runs.some(r=>r.token_usage?.total_tokens==null)?' (partial)':'')
  return
 }
 proj=data.project;view=proj.view;catalog=data.projects;library=data.presets
 ready=!!data.maps.normal;hasMask=!!data.mask
 training=data.training;runs=data.jobs;study=data.study
 if(proj.mode==='LORA'&&!training.active)proj.mode='B2'
 output=runs.find(x=>x.action==='export'&&x.status==='complete')
 selected=runs.find(x=>x.id===data.job)||runs[0]
 await preview.load(data)
 q('name').textContent=proj.name;q('filelabel').textContent=proj.file;q('prompt').value=proj.prompt
 q('runtime').textContent='Local  /  '+runs.reduce((a,r)=>a+(r.token_usage?.total_tokens||0),0).toLocaleString()+' Qwen tokens'+(runs.some(r=>r.token_usage?.total_tokens==null)?' (partial)':'')
 working('')
 if(['init','upload','project','extract','suggest','mask'].includes(action)){
  map=-1;pane='props'
  if(action==='suggest'){view='edited';save()}
  navigate('edit')
 }else render()
 if(action==='upload'){message('Preparing maps from your texture');request('extract');return}
 if(action==='suggest'||action==='export'){
  const r=selected
  message('Completed · '+r.elapsed_s.toFixed(1)+' s')
  q('resulttitle').textContent=action==='export'?'Export complete':'AI suggestion applied'
  q('render').hidden=!data.comparison
  if(data.comparison)q('render').src=data.comparison
  q('choice').textContent=[r.observation,action==='export'?'Saved in data/runs/'+r.id+'/export':num(r.token_usage.total_tokens)+' model tokens · '+r.revisions+' revisions',r.elapsed_s.toFixed(1)+' s'].filter(Boolean).join('  /  ')
  q('result').querySelector('[data-open=scene]').hidden=!r.include?.[0]
  q('result').showModal()
 }else if(action==='approve'){message('Approved example saved locally')}
 else if(action==='train'){message('Local adapter saved. Select it in Lab to use it.')}
 else if(action==='mask'){message('Metalness mask loaded')}
 else if(action==='extract'){message('CHORD maps ready · edits now reuse the cached maps')}
}
function failure(error){
 working('');message('Operation stopped · edits preserved')
 box(String(error))
}
new QWebChannel(qt.webChannelTransport,function(channel){
 bridge=channel.objects.desktop
 bridge.progress.connect(text=>q('busy').textContent=text)
 bridge.failed.connect(failure)
 bridge.result.connect(raw=>receive(raw).catch(failure))
 request('init')
})
})()
