"use strict";
(()=>{
const root=document.getElementById('studio-x'), q=name=>document.querySelector('#sx-'+name), all=s=>[...document.querySelectorAll(s)]
const marks={
 folder:'M2 6v13a1 1 0 0 0 1 1h18a1 1 0 0 0 1-1V8H11L9 4H3a1 1 0 0 0-1 1Z',
 tiles:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
 tune:'M3 6h4m4 0h10M3 17h10m4 0h4M7 4h4v4H7z M13 15h4v4h-4z',
 flask:'M8 2h8m-6 0v7l-7 11q0 1 1 1h16q1 0 1-1L14 9V2M7 14h10',
 up:'M12 16V3m-5 5 5-5 5 5M3 15v5h18v-5',
 download:'M12 3v12m-5-5 5 5 5-5M3 16v5h18v-5',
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
let proj, library, catalog, bridge, timer, busy=false, ready=false, selected, output, runs=[], refs={}, study={}
let workflows={},category,approvalContext,focusRef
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
let pendingEdit=null,sceneExport=null,hardware={}
let traceOn=false,frameTicket=0,lastKey='',delayTrace,hasFrame=false
const divider=()=>Number(q('slider').value)/100
function showSplit(){
 const left=view==='original'?100:view==='edited'?0:divider()*100
 const clip=q('traced').classList.contains('zoomed')?25+left/2:left
 q('before').style.clipPath=view==='edited'?'inset(0 100% 0 0)':view==='original'?'none':'inset(0 '+(100-clip)+'% 0 0)'
 q('splitline').style.left=left+'%'
 q('splitlabels').hidden=q('splitline').hidden=q('slider').hidden=map>=0||view!=='split'
}
function finishTrace(keepImage=false){
 clearTimeout(delayTrace);lastKey='';frameTicket++
 if(traceOn&&bridge)bridge.trace('')
 traceOn=false;hasFrame=false
 q('trace').setAttribute('aria-pressed','false')
 if(keepImage)return
 q('traced').hidden=q('zoom').hidden=true
 q('traced').classList.remove('zoomed')
 q('tracestatus').textContent='Fast preview'
}
function updateTrace(){
 showSplit()
 q('tracebar').hidden=map>=0
 q('traced').hidden=!hasFrame||map>=0
 q('trace').disabled=!ready
 if(!traceOn||!ready||map>=0||page!=='edit'||busy)return
 const values=(pendingEdit||current()).v
 const key=JSON.stringify([proj.id,proj.angle,proj.shape,proj.metal,proj.rough,values])
 if(key===lastKey)return
 lastKey=key
 const ticket=++frameTicket
 clearTimeout(delayTrace)
 q('tracestatus').textContent='Updating…'
 delayTrace=setTimeout(()=>{
  if(ticket!==frameTicket)return
  const snapshot=copy(proj)
  snapshot.stack[snapshot.at].v=[...values]
  bridge.trace(JSON.stringify({project:snapshot,key:ticket}))
 },240)
}
async function traceResult(raw){
 const data=JSON.parse(raw)
 if(!traceOn||data.key!==frameTicket)return
 if(data.error){finishTrace();message('Cycles · '+data.error);return}
 const pics=await Promise.all([data.before,data.after].map(async url=>{
  const image=new Image();image.src=url;await image.decode();return image
 }))
 if(!traceOn||data.key!==frameTicket)return
 q('before').src=pics[0].src;q('after').src=pics[1].src
 hasFrame=true;q('traced').hidden=map>=0;q('zoom').hidden=false
 q('tracestatus').textContent='OptiX · '+data.seconds.toFixed(1)+' s'
 showSplit()
}
q('slider').oninput=updateStage
q('trace').onclick=()=>{
 if(traceOn){finishTrace();updateStage();return}
 traceOn=true;q('trace').setAttribute('aria-pressed','true')
 q('zoom').textContent='Zoom 2×'
 if(view==='edited'){view='split';save()}
 updateStage()
}
q('zoom').onclick=()=>{
 const zoom=q('traced').classList.toggle('zoomed')
 q('zoom').textContent=zoom?'Fit':'Zoom 2×';showSplit()
}

function openDialog(dialog){
 if(dialog.open)return
 dialog.showModal()
 // Chromium restores the previous scroll offset when reusing a dialog.
 dialog.scrollTop=0
 dialog.querySelectorAll('.quote,#sx-passbody,#sx-error,#sx-choice').forEach(el=>el.scrollTop=0)
}
function showProposal(raw){
 const plan=JSON.parse(raw),dialog=q('plan')
 clearInterval(timer);q('wait').close()
 q('planworkflow').textContent=plan.workflow
 q('planrequest').textContent=plan.request
 q('planwhy').textContent=plan.observation
 q('warnings').textContent=plan.guidance.warnings.join(' ')
 options(q('kind'),plan.categories.map(k=>[k,k]),plan.guidance.category)
 const finish=plan.guidance.metal_request
 const cues=plan.guidance.intents.filter(cue=>cue!==finish?.finish)
 if(finish&&plan.coverage)cues.unshift(({bare:'Bare',mixed:'Partly exposed',covered:'Covered'})[plan.coverage]+' '+finish.name)
 q('intents').textContent=cues.join(' · ')||'Custom edit'
 const fields=q('targets'),inputs=[]
 fields.replaceChildren()
 keys.forEach((key,i)=>{
  const locked=Object.hasOwn(plan.locked,key),tr=fields.insertRow()
  const name=tr.insertCell()
  name.textContent=names[i]+(locked?' · Locked':'')
  const rule=plan.guidance.bounds[key]
  if(rule)paragraph(name,rule.reason,'muted')
  tr.insertCell().textContent=settingValue(key,plan.initial[key])
  const el=document.createElement('input');el.type='number';el.step='any';el.min=limit[i][0];el.max=limit[i][1]
  el.required=true;el.disabled=locked;el.value=Number(plan.proposed[key].toFixed(4))
  el.setAttribute('aria-label','Proposed '+names[i]);inputs.push([el,key,el.value])
  if(!locked&&plan.proposed[key]!==plan.initial[key])tr.className='changed'
  tr.insertCell().append(el)
 })
 const refs=q('planrefs'),examples=[]
 refs.replaceChildren();q('plansources').hidden=!(plan.rules.length+plan.examples.length)
 if(plan.guidance.goal){
  q('plansources').hidden=false
  paragraph(refs,'Qwen’s reading of your request · '+plan.guidance.goal)
  if(!(plan.rules.length+plan.examples.length))paragraph(refs,'Qwen found no useful references for this edit.','muted')
 }
 q('plansources').open=!!plan.examples.length
 for(const item of plan.examples){
  const lab=document.createElement('label'),check=document.createElement('input')
  check.type='checkbox';check.checked=true;lab.className='option'
  check.onchange=dirty;examples.push([check,item.id])
  lab.append(check,document.createTextNode(referenceTitle(item,item.category+' · '+item.caption)));refs.append(lab)
 }
 for(const note of plan.rules){
  const card=document.createElement('div');card.className='rule'
  const title=document.createElement('b')
  title.textContent=referenceTitle(note,note.topic||note.id)
  card.append(title,document.createTextNode(note.text))
  paragraph(card,note.source,'muted');refs.append(card)
 }
 function dirty(){
  const change=q('kind').value!==plan.guidance.category||examples.some(([el])=>!el.checked)
  q('proceed').disabled=change;q('replan').hidden=!change
  q('warnings').textContent=change?'Update the suggestion to use the new material or references. This resets manual edits in this plan.':plan.guidance.warnings.join(' ')
 }
 function reply(data){
  dialog.close();working(data.action==='cancel'?'Closing plan':data.action==='replan'?'Updating suggestion':'Applying approved settings')
  bridge.decide(JSON.stringify(data))
 }
 q('kind').onchange=dirty;dirty()
 q('proceed').textContent=plan.visual?'Apply and review':plan.render_once?'Apply and render':'Apply settings'
 q('proceed').onclick=()=>{
  const material={...plan.proposed}
  for(const [el,key,original] of inputs){
   if(!el.reportValidity())return
   if(el.value!==original)material[key]=el.valueAsNumber
  }
  reply({action:'apply',material})
 }
 q('replan').onclick=()=>reply({action:'replan',category:q('kind').value,exclude:examples.filter(([b])=>!b.checked).map(([,id])=>id)})
 q('planback').onclick=()=>reply({action:'cancel'})
 dialog.oncancel=e=>{e.preventDefault();reply({action:'cancel'})}
 openDialog(dialog)
}



function box(text,confirm=null,label="OK"){
 q('error').textContent=text;q('no').hidden=!confirm
 q('ok').textContent=label
 q('ok').onclick=()=>{q('alert').close();if(confirm)confirm()}
 openDialog(q('alert'))
}
q('no').onclick=()=>q('alert').close()
q('wait').oncancel=e=>e.preventDefault()
let picking=false,studying=false
function checkGPU(){
 if(!bridge)return
 bridge.getGPU(raw=>{
  hardware=JSON.parse(raw)
  const info=hardware.total?num(hardware.free)+' of '+num(hardware.total)+' MiB free':''
  q('hardware').textContent=info?'GPU · '+info:'Local workspace'
  q('gpu').textContent=info?'At last check · '+info+' on the GPU':'One GPU stage at a time'
 })
}
function working(label){
 picking=false
 if(!label&&studying){studying=false;studyPanel.busy(false);studyPanel.refresh('')}
 busy=!!label;clearInterval(timer);root.inert=false
 if(busy){
  q('busy').textContent=label;started=Date.now();q('elapsed').textContent='Starting…'
  timer=setInterval(()=>{q('elapsed').textContent=((Date.now()-started)/1000).toFixed(0)+' seconds elapsed'},1000)
  openDialog(q('wait'))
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
   extract:"Generating PBR maps",suggest:proj?.mode==='B0'?'Preparing CHORD baseline':'Starting AI review',export:"Preparing export",benchmark:"Preparing study",
   approve:"Saving approved example",reference:"Updating example library",renderSaved:"Rendering saved settings",saveTokens:"Saving token report"}[action]
 if(msg){
  picking=['upload','mask','saveTokens'].includes(action)
  if(!picking)finishTrace()
  if(action==='benchmark'){
   studying=busy=true
   studyPanel.busy(true,extra.resume)
   message('The study will save each trial as it finishes.')
  }else if(picking)busy=true
  else working(msg)
 }
 bridge.request(JSON.stringify({action,project:proj,...extra}))
}
let deferredPreview=false
document.addEventListener('close',()=>{
 if(deferredPreview&&!document.querySelector('dialog[open]')){
  deferredPreview=false
  if(page==='edit')updateStage()
 }
},true)
function updateStage(){
 updateTrace()
 all('[data-view]').forEach(b=>b.setAttribute('aria-pressed',String(view===b.dataset.view)))
 if(!pending){
  pending=true;requestAnimationFrame(()=>{
   pending=false
   if(!proj||page!=='edit')return
   // A completed job can open its result before this frame. Draw once on return.
   deferredPreview=!!document.querySelector('dialog[open]')
   if(!deferredPreview)preview.draw({...proj,view},(pendingEdit||current()).v,map,frames,divider())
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
  if(isPreset)sub.textContent='Roughness '+item[1][0].toFixed(2)
  else{
   const kind=item.sample?'Sample':'Project'
   const detail=item.id===proj.id?current().title:item.method
   sub.textContent=detail.startsWith(kind+' · ')?detail:kind+' · '+detail
  }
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
function referenceTitle(item,title){
 if(item.rank!=null)return 'Qwen #'+item.rank+' · '+title
 return title+(item.score==null?'':' · Match '+item.score.toFixed(3))
}
function paragraph(el,text,cls='lab-note'){
 const node=document.createElement('div');node.className=cls;node.textContent=text;el.append(node)
}
const num=x=>x==null?'—':x.toLocaleString()
const keys=['roughness','metalness','normal_strength','color_gain','height','coat_weight','coat_roughness']
const fieldTitle=k=>names[keys.indexOf(k)]||k
// Retain small nonzero CHORD estimates that would otherwise look like 0.00.
const fineMetal=(k,v)=>k==='metalness'&&v>0&&v<.01
const controlValue=(k,v)=>v.toFixed(fineMetal(k,v)?4:2)
const settingValue=(k,v)=>fineMetal(k,v)?controlValue(k,v):num(v)
function showPass(r,item){
 const baseline=r.method==='B0'
 q('passname').textContent=item.pass?'Pass '+item.pass+(r.selected_pass===item.pass?' · Selected':''):r.label+' · Rendered material'
 q('usepass').textContent=baseline?'Use CHORD maps':'Use these settings'
 q('passhint').textContent=baseline?'Switches to textured roughness and metalness. Locked sliders stay fixed.':'Keeps your current locks, geometry, light and map modes.'
 q('passimage').hidden=!item.image
 if(item.image)q('passimage').src=item.image
 const el=q('passdetails');el.replaceChildren()
 if(item.unmet?.length)paragraph(el,'Excluded by required settings · '+item.unmet.map(fieldTitle).join(', '),'notice')
 if(item.surface_conflict)paragraph(el,item.surface_conflict,'notice')
 if(item.scores){
  const m=item.scores
  const score=detailBox(el,'Qwen visual score · '+Number(item.points)+'/20')
  if(item.judgments?.length===2)paragraph(score,'Average of two image orders','muted')
  table(score,[['Matches your request',m.adherence+'/5 × 2'],['Physical realism',m.plausibility+'/5'],['Texture detail',m.detail+'/5']])
  for(const [i,v] of (item.judgments||[]).entries()){
   paragraph(score,'Order '+(i+1)+' · '+v.candidate+' · '+(2*v.adherence+v.plausibility+v.detail)+'/20')
   paragraph(score,v.evidence,'muted')
  }
 }
 if(item.baked_means)paragraph(el,'Rendered map averages · Metalness '+item.baked_means.metalness.toFixed(3)+' · Roughness '+item.baked_means.roughness.toFixed(3),'muted')
 const cues=Object.entries(item.checks||{})
 if(cues.length)paragraph(el,'Finish checks · '+cues.map(([name,ok])=>name+' ('+(ok?'met':'missed')+')').join(', '))
 if(item.observation)paragraph(el,item.observation,'muted')
 table(el,keys.map((k,i)=>[names[i],controlValue(k,item.material[k])]))
 q('usepass').onclick=()=>{
  const v=keys.map((key,i)=>proj.lock[i]?current().v[i]:item.material[key])
  q('inspect').close();page='edit';pane='props';map=-1;view='edited'
  if(baseline){proj.rough='detail';proj.metal='mask'}
  commit({p:baseline?-1:current().p,v,base:[...v],ai:!baseline,title:item.pass?'Restored pass '+item.pass:'Restored '+r.label,job:r.id,prompt:r.request||''})
 }
 openDialog(q('inspect'))
}
q('closepass').onclick=()=>q('inspect').close()
function trialSummary(r){
 const trial=r.roughness_trial
 if(!trial)return ''
 const intro='Passes 1 and 2 first tied at '+trial.points+'/20. '
 if(trial.status==='render_failed')return intro+'The intermediate render failed. Only the original two passes were compared.'
 if(trial.status==='scoring_failed')return intro+'Qwen could not score Pass 3. The first two scores still apply.'
 if(trial.status!=='scored')return intro+'Testing an intermediate roughness.'
 return intro+'Pass 3 tested roughness '+trial.roughness+' between '+trial.endpoints.join(' and ')+'. Qwen then scored all three together.'
}
function passes(r){
 const el=q('passes')
 if(!r.passes?.length)return
 const head=document.createElement('h4')
 head.className='divider';head.textContent='Cycles passes';el.append(head)
 const group=document.createElement('div');group.className='pass-grid'
 for(const item of r.passes){
  const b=document.createElement('button'),title=document.createElement('strong')
  const chosen=item.pass===r.selected_pass
  b.className='candidate';b.setAttribute('aria-pressed',String(chosen))
  if(item.image){
   const pic=new Image();pic.src=item.image;pic.alt='';b.append(pic)
  }
  title.textContent='Pass '+item.pass+(chosen?' · Selected':'')
  b.append(title)
  const checks=Object.values(item.checks||{})
  const tag=document.createElement('span')
  tag.className='muted'
  tag.textContent=item.points!=null?'Qwen visual score · '+item.points+'/20':'View settings'
  b.append(tag)
  if(r.roughness_trial){
   const rough=document.createElement('span')
   rough.textContent='Roughness · '+item.material.roughness+(item.midpoint?' (midpoint)':'')
   b.append(rough)
  }
  if(item.unmet?.length||checks.length){
   const note=document.createElement('span')
   note.className='muted'
   note.textContent=item.unmet?.length?'Excluded by constraints':'Finish checks · '+checks.filter(Boolean).length+'/'+checks.length
   b.append(note)
  }
  b.onclick=()=>showPass(r,item)
  group.append(b)
 }
 el.append(group)
 const pick=r.passes.find(item=>item.pass===r.current_recommendation)
 if(pick){
  const box=document.createElement('div'),open=document.createElement('button')
  box.className='bt wrap'
  paragraph(box,'Current scoring favors Pass '+pick.pass+' ('+pick.points+'/20). The saved selection is unchanged.')
  open.textContent='Inspect Pass '+pick.pass
  open.onclick=()=>showPass(r,pick)
  box.append(open);el.append(box)
 }
 const kept=r.passes.find(item=>item.pass===r.selected_pass)
 const matched=Object.entries(kept?.checks||{}).filter(([,ok])=>ok).map(([key])=>key)
 if(r.method==='B4'&&r.workflow_version>=9&&kept){
  const header=document.createElement('strong')
  header.textContent='Why Pass '+kept.pass+' was selected';el.append(header)
  if(r.roughness_trial)paragraph(el,trialSummary(r),r.roughness_trial.error?'notice':'muted')
  paragraph(el,r.selection_reason)
  const stop={accepted:'Qwen accepted the last preview.',unchanged:'Qwen proposed no new settings.',
   'repeated settings':'Qwen returned to settings already rendered.','two revisions':'Reached the three-render limit.'}
  const stopped=stop[r.roughness_trial?.review_stop||r.stop_reason]
  if(stopped)paragraph(el,'Review ended · '+stopped,'muted')
  if(r.tie_break?.result==='confirmed'){
   const vote=r.tie_break.votes[0]
   const order=vote.order.map((id,i)=>'ABC'[i]+' = Pass '+id).join(', ')
   paragraph(el,'Qwen · '+order,'muted')
   paragraph(el,vote.evidence,'muted')
  }
  if(r.passes.length>1)paragraph(el,'Select a preview to inspect its scores or use its settings.','muted')
 }else{
  paragraph(el,[r.selection_reason,r.stop_reason].filter(Boolean).join(' · '),'muted')
  if(kept&&matched.length)paragraph(el,'Pass '+kept.pass+' matched '+matched.join(', ')+'.','muted')
 }
 if(r.tie_break){
  const t=r.tie_break, box=detailBox(el,'How the tie was checked')
  paragraph(box,'Tied passes · '+t.candidates.join(', '))
  if(t.measurements){
   paragraph(box,'Mean roughness comes from the baked map. Pattern similarity compares the same two areas of each render with the original view. Higher similarity means more matching texture structure.','muted')
   table(box,t.measurements.map(m=>['Pass '+m.pass,'Roughness '+m.roughness.toFixed(3)+
     (m.detail.length?' · Similarity '+m.detail.map(v=>v.toFixed(3)).join(' / '):'')]))
  }
  for(const [index,vote] of t.votes.entries()){
   const order=vote.order.map((id,i)=>'ABC'[i]+' = pass '+id).join(', ')
   paragraph(box,'Check '+(index+1)+' · '+order+' · '+(vote.pass?'Preferred pass '+vote.pass:'No clear preference'))
   paragraph(box,vote.evidence,'muted')
  }
 }
 if(r.comparison_note){
  const d=detailBox(el,'Qwen assessment')
  paragraph(d,'Qwen rates each render out of 20. Matching your request counts twice. Physical realism and texture detail each count once. Open a pass for its score breakdown.','muted')
  if(r.roughness_trial?.status==='scored'){
   paragraph(d,'First comparison · '+r.roughness_trial.points+'/20 each')
   paragraph(d,r.roughness_trial.initial_note,'muted')
   paragraph(d,'Final comparison · All three renders')
  }
  if(r.roughness_trial?.error)paragraph(d,r.roughness_trial.error,'notice')
  if(r.comparison_warning)paragraph(d,r.comparison_warning,'notice')
  else if(kept?.judgments?.length===2)paragraph(d,'Scores are averaged across both image orders.')
  paragraph(d,r.comparison_note)
 }
 if(r.comparison_error)paragraph(el,r.comparison_error)
}
function detailBox(el,title,opened=false){
 const d=document.createElement('details'),sum=document.createElement('summary')
 sum.innerHTML=title+icon('down');d.open=opened;d.append(sum);el.append(d)
 return d
}
function runTokens(r){
 const t=r.token_usage||{}
 const estimated=t.chord_token_source==='reconstructed'&&t.chord_input_tokens!=null
 return 'Qwen '+num(t.total_tokens)+' · Nomic '+num(t.embedding_input_tokens)+' · CHORD '+(estimated?'≈':'')+num(t.chord_input_tokens)
}
function selectRun(r){
 selected=r
 const counts=r?runTokens(r):'No runs yet'
 const label=r?(['extract','export'].includes(r.method)?r.label:r.method):''
 q('runtime').textContent='Run tokens'+(label?' · '+label:'')+'  /  '+counts
 q('runtime').title=r?stamp(r)+' · '+r.label+' · '+r.status:''
 q('total').textContent=r?'This run · '+counts:'No recorded runs'
}
function chordChart(el,r){
 const rows=r.chord_prompts||[],source=r.token_usage?.chord_token_source
 const cached=source==='cached'
 if(cached||!rows.length||r.token_usage?.chord_input_tokens==null){
  paragraph(el,cached?'CHORD reused cached maps. No new CLIP tokens were needed.':'No CHORD token measurement is available for this run.','muted gap')
  return
 }
 const total=rows.reduce((n,row)=>n+row.tokens,0)
 const chart=document.createElement('section'),header=document.createElement('div')
 chart.className='clip-chart';header.className='bt wrap'
 const title=document.createElement('h4')
 title.textContent='CHORD · CLIP tokens'
 header.append(title)
 const estimate=r.chord_profile_source==='reconstructed'
 paragraph(header,num(total)+' tokens'+(estimate?' · estimated':''),'clip-value')
 const bar=document.createElement('div'),legend=document.createElement('div')
 bar.className='clip-bar';legend.className='clip-legend'
 bar.setAttribute('aria-hidden','true')
 rows.forEach(row=>{
  const fill=document.createElement('span'),key=document.createElement('span')
  const label=row.label==='Basecolor'?'Base color':row.label==='Roughness and Metallic'?'Roughness + metalness':row.label
  fill.style.flexGrow=row.tokens
  fill.title=label+' · '+row.tokens+' tokens in '+row.slots+' positions'
  const count=document.createElement('b');count.textContent=num(row.tokens)
  key.append(document.createTextNode(label+' '),count)
  bar.append(fill);legend.append(key)
 })
 chart.append(header,bar,legend)
 paragraph(chart,'Only the built-in map labels use CLIP tokens. Padding is excluded.','muted')
 el.append(chart)
}
function viewRun(){
 const r=runs.find(x=>x.id===q('runs').value)
 selectRun(r)
 const metrics=q('metrics'),rules=q('rules')
 metrics.replaceChildren();rules.replaceChildren();q('passes').replaceChildren()
 q('timing').replaceChildren();q('runtext').replaceChildren();q('changetable').replaceChildren()
 q('noruns').hidden=!!r;q('runbody').hidden=!r
 const active=r&&r.status==='complete'
 all('[data-screen=lab] [data-open]').filter(b=>['result','scene','metrics'].includes(b.dataset.open))
   .forEach(b=>b.hidden=!r||(b.dataset.open==='scene'&&!(active&&r.include?.[0])))
 if(!r){paragraph(metrics,'Run an AI suggestion or export to record measurements.');return}
 const t=r.token_usage||{}
 const group=document.createElement('div');group.className='metric-grid'
 for(const [name,val] of [['Elapsed',num(r.elapsed_s)+' s'],['Peak GPU memory',num(r.peak_device_mib)+' MiB'],
  ['Corrections',r.revisions],['Qwen in / out',num(t.input_tokens)+' / '+num(t.output_tokens)],
  ['Nomic tokens',num(t.embedding_input_tokens)],['CHORD tokens',num(t.chord_input_tokens)+
    ({cached:' · Cached',measured:' · Fresh',reconstructed:' · Est.'}[t.chord_token_source]||'')]]){
  const el=document.createElement('div'),v=document.createElement('b')
  el.className='metric';el.textContent=name;v.textContent=val;el.append(v);group.append(el)
 }
 metrics.append(group)
 chordChart(metrics,r)
 q('runheading').textContent=r.label
 const help={B0:'CHORD only · No Qwen, prompt processing or reference lookup.',B1:'A single suggestion from Qwen.',B2:'Qwen used retrieved references for one suggestion.',B3:'Qwen checked the render and kept the last distinct pass.',
  B4:r.workflow_version>=9?'Qwen scores eligible renders against your request. If scores tie, Qwen compares the finishes directly. Finish checks are slider guides.':
   r.workflow_version>=7?'Qwen checks the rendered maps and rates eligible passes in two image orders. The highest average wins. Finish checks break ties.':
   r.workflow_version===6?'Your locks and required settings come first. The highest Qwen visual score wins among eligible passes. Finish checks break ties.':'Earlier workflow · Finish checks took priority over Qwen visual scores.',
  ALL:'Qwen received the full shader guide.'}
 q('runstatus').textContent=r.preview_error?'Settings saved · preview unavailable':r.review_error?'Partial review':r.status
 const desc=q('runtext'),diff=q('changetable')
 if(help[r.method])paragraph(desc,help[r.method],'muted')
 if(r.request)paragraph(desc,r.request,'quote')
 if(r.status==='cancelled')paragraph(desc,'You closed the suggestion without applying it. Your material stayed the same.','muted')
 if(r.error||r.review_error)paragraph(desc,r.error||'Using a saved pass after an interrupted review. '+r.review_error,'notice')
 if(r.observation)paragraph(desc,r.observation,'lab-note')
 if(r.comparison_image&&!r.passes?.length){
  const img=new Image();img.alt='Original and edited material';img.src=r.comparison_image;img.className='full gap';desc.append(img)
  if(r.material_image){
   const inspect=document.createElement('button')
   inspect.className='small gap';inspect.textContent='Inspect rendered material'
   inspect.onclick=()=>showPass(r,{image:r.material_image,material:r.material,observation:r.observation})
   desc.append(inspect)
   paragraph(desc,'One Cycles comparison · No AI visual review'+(r.preview.startsWith('saved-preview/')?' · Rendered after the original run':''),'muted gap')
  }
 }else if(active&&['B0','B1','B2','ALL'].includes(r.method)&&r.action==='suggest'&&r.material&&!r.passes?.length&&!r.comparison_image){
  paragraph(desc,r.preview_error?'Cycles could not render this edit. '+r.preview_error:'This run has saved settings but no comparison image.','notice')
  const retry=document.createElement('button')
  retry.className='small gap';retry.textContent='Render saved settings'
  retry.onclick=()=>request('renderSaved',{job:r.id})
  desc.append(retry)
  paragraph(desc,'Uses the saved scene and material without calling Qwen again.','muted gap')
 }
 if(r.action==='extract'){
  paragraph(desc,'CHORD estimated the base color, normal, roughness and metalness maps.','lab-note')
  if(r.estimated)table(diff,[['Estimated roughness',num(r.estimated.roughness)],['Estimated metalness',num(r.estimated.metalness)]])
 }else if(r.material){
  const showBase=r.action==='suggest'&&r.method!=='B0'&&r.initial
  const auto=showBase&&r.automatic_proposal
  const fromChord=r.start_source==='chord'
  const value=settingValue
  table(diff,[['Setting',...(showBase?[fromChord?'CHORD start':'Start']:[]),...(auto?['AI plan']:[]),'Result'],...keys.map((k,i)=>[names[i],...(showBase?[value(k,r.initial[k])]:[]),...(auto?[value(k,auto[k])]:[]),value(k,r.material[k])])])
  if(showBase){
   paragraph(diff,fromChord?'Every workflow starts from the original CHORD maps with neutral controls.':'Earlier run · Start shows the editor settings used at that time.','muted gap')
   const locked=Object.entries(r.locked||{})
   if(locked.length)paragraph(diff,'Locked values · '+locked.map(([k,v])=>fieldTitle(k)+' '+value(k,v)).join(', '),'muted')
  }
  if(r.method==='B0')paragraph(diff,'Roughness and metalness are map averages. The render preserves the per-pixel values. Coat roughness is inactive at zero coat.','muted gap')
  const manual=Object.entries(r.manual_overrides||{})
  if(manual.length)paragraph(diff,'You set '+manual.map(([k,v])=>fieldTitle(k)+' to '+num(v)).join(', ')+' before applying the plan.','muted')
  if(r.category_override)paragraph(diff,'You chose '+r.category_override+' as the material type.','muted')
  if(r.excluded_examples?.length)paragraph(diff,'You excluded '+r.excluded_examples.length+' saved example(s) from this suggestion.','muted')
  if(showBase)[...diff.querySelectorAll('tr')].slice(1).forEach((tr,i)=>tr.classList.toggle('changed',r.initial[keys[i]]!==r.material[keys[i]]))
  if(r.action==='export')paragraph(desc,'This export uses your saved editor values. Open the output folder to see the files.','muted')
 }
 if(r.review_error||r.comparison_error||(r.status==='failed'&&r.action==='suggest')){
  const retry=document.createElement('button');retry.className='small gap';retry.textContent=r.method==='B0'?'Retry CHORD baseline':'Retry suggestion'
  retry.onclick=()=>{if(workflows[r.method])proj.mode=r.method;if(r.method!=='B0')proj.prompt=r.request;q('prompt').value=proj.prompt;navigate('edit');request('suggest')};desc.append(retry)
 }
 passes(r)
 const warnings=r.guidance?.warnings||[]
 const checks=Object.entries(r.guidance?.bounds||{})
 if(r.source_percentiles&&r.guidance?.metal_request){
  const data=r.source_percentiles
  const d=detailBox(rules,'How the model judged metalness')
  paragraph(d,'CHORD estimated the original texture. Qwen chose the finish from your request and the image.')
  table(d,[['Source map','10th percentile','Median','90th percentile'],['Roughness',...data.roughness],['Metalness',...data.metalness]])
  for(const [i,turn] of r.calls.entries()){
   if(turn.finish_conflict)paragraph(d,'Call '+(i+1)+' · Requested a correction. '+turn.finish_conflict,'muted')
   else if(turn.verified_coverage||turn.decision?.coverage)paragraph(d,'Call '+(i+1)+' · '+(turn.verified_coverage||turn.decision.coverage)+' · '+turn.decision.observation)
  }
 }
 const changes=r.calls.flatMap((turn,i)=>[
   ...(turn.adjustments||[]).map(a=>['Call '+(i+1)+' · '+fieldTitle(a.property),a.from+' → '+a.to]),
   ...(turn.locks_reapplied||[]).map(key=>['Call '+(i+1)+' · '+fieldTitle(key),'Restored locked value'])])
 if(checks.length||warnings.length||changes.length){
  const d=detailBox(rules,'Request checks',true)
  for(const note of warnings)paragraph(d,note)
  if(checks.length)table(d,checks.map(([key,b])=>[fieldTitle(key),b.reason,b.min===b.max?b.min:b.min+' – '+b.max]))
  if(changes.length)table(d,changes)
 }
 if(r.guidance?.goal){
  const d=detailBox(rules,'How Qwen understood the request',true)
  paragraph(d,r.guidance.goal)
  paragraph(d,[r.guidance.category,...r.guidance.intents].join(' · '),'muted')
  if(r.selection)paragraph(d,'Qwen chose '+(r.retrieved||[]).length+' of '+r.selection.catalog_size+' shader notes.','muted')
  const area=r.guidance.metal_request?.area_target
  const surface=r.guidance.metal_request
  if(surface?.evidence)paragraph(d,'Qwen read “'+surface.evidence+'” as '+surface.finish+'.')
  if(area)paragraph(d,'Qwen read “'+area.quote+'” as '+(area.exposed_share*100).toFixed(1)+'% exposed metal.')
 }
 if(r.eligible_examples!=null){
  const list=r.examples||[]
  const d=detailBox(rules,'Retrieved examples · '+list.length,!!list.length)
  if(!list.length)paragraph(d,r.eligible_examples?'No close matches for this request.':'No eligible examples yet. Using shader notes.')
  for(const e of list){
   const card=document.createElement('div'),title=document.createElement('b')
   card.className='rule';title.textContent=referenceTitle(e,e.category+' · '+e.rating+'/5')
   card.append(title,document.createTextNode(e.caption))
   paragraph(card,'Roughness '+e.material.roughness+' · Metalness '+e.material.metalness+' · Brightness '+e.material.color_gain,'muted')
   d.append(card)
  }
 }
 if(r.retrieved?.length){
  const d=detailBox(rules,(r.method==='ALL'?'All shader notes':'Retrieved shader notes')+' · '+r.retrieved.length)
  for(const note of r.retrieved){
   const card=document.createElement('div'),title=document.createElement('b')
   card.className='rule';title.textContent=referenceTitle(note,note.topic||note.id)
   card.append(title,document.createTextNode(note.text));paragraph(card,note.source,'muted')
   if(note.semantic!=null)paragraph(card,'Text similarity '+note.semantic.toFixed(3)+(note.category_match?' · Category match':'')+(note.matched?.length?' · '+note.matched.join(', '):''),'muted')
   d.append(card)
  }
 }
 const d=detailBox(q('timing'),'Stage timings')
  const stageName=s=>({chord:'CHORD maps',bake:'Export maps',retrieval:'Reference search',qwen_plan:'AI plan',qwen_compare:'Compare renders',qwen_midpoint:'Compare with intermediate roughness',tie_measure:'Check tied settings',qwen_tie_break:'Visual tie check',blender:'Blender export',cycles_preview:'Cycles comparison'}[s]||
    (s.startsWith('blender_')?'Render pass '+(Number(s.slice(8))+1):s.replace('qwen_review_','AI review ').replaceAll('_',' ')))
 if(r.stages?.length)table(d,r.stages.map(t=>[stageName(t.name),t.seconds==null?'—':t.seconds+' s']))
 else paragraph(d,'No stage timings were recorded for this run.','muted')
 if(r.user_wait_s)paragraph(d,num(r.user_wait_s)+' s spent editing the plan, excluded from total time.','muted')
 if(r.calls?.length)table(d,r.calls.map(c=>[c.phase,num(c.input_tokens)+' in / '+num(c.output_tokens)+' out']))
}
function viewReference(){
 const item=refs.items.find(e=>e.id===q('references').value)
 q('library').hidden=!item;q('libempty').hidden=!!item
 if(!item)return
 q('refsource').src=item.source;q('refpreview').src=item.render
 q('refcaption').textContent=item.caption
 const eligible=item.rating>=refs.min_rating
 q('refstatus').textContent=!eligible?'Below the 4/5 rating threshold':item.enabled?'Available for retrieval':'Excluded from retrieval'
 q('toggle').textContent=item.enabled?'Exclude':'Include'
 q('toggle').hidden=!eligible
 q('toggle').onclick=()=>request('reference',{key:item.id,enabled:!item.enabled})
}
q('references').onchange=viewReference
function checkApproval(){
 q('approve').disabled=!ready||!q('caption').value.trim()||!q('rating').value
 q('savehint').textContent=!ready?'Generate maps before saving an example.':
   'Saves the texture, controls and a matching Cycles render locally. Blender runs if a fresh render is needed.'
}
let activeLab='runs',manualCategory=false,detectCounter=0
function matchCaption(){
 if(manualCategory||!proj)return
 const n=++detectCounter
 const caption=q('caption').value,fallback=(library[current().p]?.[0]||'')+' '+proj.name
 bridge.detectCategory(JSON.stringify({caption,fallback}),name=>{
  if(!manualCategory&&n===detectCounter)q('category').value=name
 })
}
q('category').onchange=()=>{manualCategory=true}
function showLab(name){
 activeLab=name
 all('.lab-tabs [data-lab]').forEach(btn=>btn.setAttribute('aria-pressed',String(btn.dataset.lab===name)))
 all('[data-panel]').forEach(panel=>panel.hidden=panel.dataset.panel!==name)
 if(name==='study')studyPanel.refresh()
 if(name==='library')matchCaption()
 document.querySelector('.lab-page').scrollTop=0
 message(({runs:'Select a run to inspect its settings and performance.',library:'Only enabled examples rated 4 or 5 guide suggestions.',study:'Studies use separate textures and keep editor projects unchanged.'})[name])
}
all('[data-lab]').forEach(el=>el.onclick=()=>showLab(el.dataset.lab))

q('rating').onchange=checkApproval;q('caption').oninput=()=>{checkApproval();matchCaption()}
function studyHint(){
 q('studyhint').textContent={
  full:'B0 CHORD only · B1 Qwen · B2 retrieval · B3 visual review · B4 best pass',
  compact:'B0 CHORD only · B1 Qwen · B4 best pass',
  notes:'B2 retrieved notes vs. ALL shader notes. Both exclude the example library.'
 }[q('profile').value]
}
q('profile').onchange=studyHint
function lab(){
 const s=current()
 q('labname').textContent=proj.name;q('currentname').textContent=proj.name
 q('example').textContent=s.ai?'Compare the AI suggestion with your latest settings.':'Compare your starting values with the current settings.'
 q('baseline').textContent=s.ai?'Suggested':'Initial'
 q('diff').innerHTML=names.map((nm,i)=>'<tr><td>'+nm+'</td><td>'+controlValue(keys[i],s.base[i])+'</td><td>'+controlValue(keys[i],s.v[i])+'</td></tr>').join('')
 const context=JSON.stringify([proj.id,proj.at,s.v,s.prompt,proj.prompt,proj.metal,proj.rough])
 if(context!==approvalContext){
  q('caption').value=s.prompt||proj.prompt;q('rating').value=''
  options(q('category'),refs.categories.map(k=>[k,k]),category)
  approvalContext=context;manualCategory=false;matchCaption()
 }
 checkApproval()
 q('count').textContent=refs.count?refs.count+' saved · '+refs.active+' available for retrieval · 4/5 or higher':
  'Examples stay on this computer.'
 options(q('references'),refs.items.map(e=>[e.id,e.category+' · '+e.rating+'/5 · '+e.caption]),focusRef||q('references').value)
 focusRef=null;viewReference()
 options(q('runs'),runs.map(r=>[r.id,stamp(r)+' · '+r.label+' · '+r.status]),selected?.id)
 q('runs').hidden=!runs.length
 studyHint();studyPanel.draw(study);showLab(activeLab)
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
 q('sample').hidden=proj.id!=='marble'
 q('lastscene').hidden=!sceneExport
}
function updateMethod(){
 const baseline=proj.mode==='B0'
 q('method').value=proj.mode
 q('methodhint').textContent=(baseline?'':'Starts from CHORD estimates. ')+workflows[proj.mode][1]
 q('prompthead').hidden=q('prompt').hidden=baseline
 q('chordhead').hidden=!baseline
 q('actionlabel').textContent=baseline?'Render CHORD only':'Suggest with AI'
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
 updateMethod()
 q('rough').value=proj.rough;q('metal').value=proj.metal
 q('masknote').textContent=proj.metal==='custom'?'White edits metalness. Black preserves the original map.':''
 fields.forEach(({input,out,pad},i)=>{
  slider(input,s.v[i]);out.textContent=controlValue(keys[i],s.v[i])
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
 if(target!=='edit')finishTrace()
 page=target;window.scrollTo(0,0)
 all('.screen').forEach(e=>e.scrollTop=0)
 message(({edit:'Local project · changes saved automatically',projects:'Local projects',lab:'Only approved examples rated 4 or 5 can guide future suggestions',presets:'Presets change unlocked properties',export:'Each export creates a new folder'})[page])
 render()
}
all('[data-to]').forEach(b=>b.onclick=()=>navigate(b.dataset.to))
all('[data-view]').forEach(b=>b.onclick=()=>{view=b.dataset.view;sync()})
all('[data-pane]').forEach(b=>b.onclick=()=>{pane=b.dataset.pane;render()})
all('[data-upload]').forEach(b=>b.onclick=()=>request('upload'))
all('[data-open]').forEach(b=>b.onclick=()=>request('open',{target:b.dataset.open,
 job:(b.id==='sx-lastscene'?sceneExport:b.closest('#sx-recent')?output:selected)?.id}))
q('shape').onchange=()=>{proj.shape=q('shape').selectedIndex;sync()}
q('light').oninput=()=>{proj.angle=q('light').valueAsNumber;slider(q('light'),proj.angle);q('deg').textContent=proj.angle+'°';updateStage()}
q('light').onchange=save
q('collapse').onclick=()=>{q('maps').hidden=!q('maps').hidden;if(q('maps').hidden)map=-1;render()}
q('back').onclick=()=>{map=-1;render()}
q('undo').onclick=()=>undoTo(proj.at-1);q('redo').onclick=()=>undoTo(proj.at+1)
q('restore').onclick=()=>{const s=current();apply(s.p,s.base,s.ai,s.ai?'Restored suggestion':'Restored starting values')}
q('approve').onclick=()=>request('approve',{caption:q('caption').value.trim(),category:q('category').value,rating:Number(q('rating').value)})
q('bench').onclick=()=>{
 const profile=q('profile').value,count={full:80,compact:48,notes:32}[profile]
 box('Run '+count+' experiments with fresh CHORD estimates? Allow several hours and several GB of disk space. Keep the laptop connected to power.',()=>request('benchmark',{profile}),'Start study')
}
q('prompt').oninput=()=>{proj.prompt=q('prompt').value;save()}
q('method').onchange=()=>{proj.mode=q('method').value;updateMethod();save()}
q('rough').onchange=()=>{proj.rough=q('rough').value;sync()}
q('metal').onchange=()=>{
 if(q('metal').value==='custom'&&!hasMask){q('metal').value=proj.metal;request('mask');return}
 proj.metal=q('metal').value;sync()
}
q('mask').onclick=()=>request('mask')
q('extract').onclick=()=>request('extract')
q('suggest').onclick=()=>{
 if(proj.mode!=='B0'&&!proj.prompt.trim()){q('prompt').focus();message('Enter a request first. Sliders work without a prompt.');return}
 request('suggest')
}
q('tokens').onclick=()=>request('saveTokens')
all('[data-package],#sx-size').forEach(el=>el.onchange=exportList)
q('build').onclick=()=>request('export',{options:{size:q('size').selectedIndex?2048:1024,include:all('[data-package]').map(el=>el.checked)}})
q('dismiss').onclick=()=>{q('result').close();navigate('edit')}
q('lablink').onclick=()=>{q('result').close();activeLab='runs';navigate('lab')}
document.addEventListener('keydown',e=>{
 if(busy||!proj||document.querySelector('dialog[open]')||/INPUT|TEXTAREA|SELECT/.test(e.target.tagName))return
 if(e.ctrlKey&&page==='edit'&&['z','y'].includes(e.key.toLowerCase())){
  e.preventDefault();undoTo(proj.at+(e.key.toLowerCase()==='z'&&!e.shiftKey?-1:1))
 }
})
let hasMask=false
async function receive(raw){
 const data=JSON.parse(raw)
 if(data.cancelled){working('');updateStage();return}
 const action=data.action
 if(action==='saveTokens'){
  working('')
  message('Saved '+num(data.count)+(data.count===1?' run':' runs')+' to '+data.filename)
  return
 }
 if(action==='renderSaved'){
  working('')
  runs=data.jobs
  q('runs').value=data.job
  viewRun()
  message('Comparison saved · Original run measurements unchanged')
  return
 }
 if(action==='refresh'){
  runs=data.jobs;selectRun(runs[0])
  if(page==='lab')lab()
  return
 }
 proj=data.project;view=proj.view;catalog=data.projects;library=data.presets
 ready=!!data.maps.normal;hasMask=!!data.mask
 refs=data.references;category=data.category;workflows=data.workflows;runs=data.jobs;study=data.study
 hardware=data.gpu||{}
 focusRef=data.reference
 options(q('method'),Object.entries(workflows).map(([key,choice])=>[key,choice[0]]),proj.mode)
 if(action==='approve')q('rating').value=''
 output=runs.find(x=>x.action==='export'&&x.status==='complete')
 sceneExport=runs.find(x=>x.action==='export'&&x.status==='complete'&&x.include?.[0])
 selectRun(runs.find(x=>x.id===(data.job||selected?.id))||runs[0])
 await preview.load(data)
 if(action==='upload'||action==='mask')finishTrace()
 q('name').textContent=proj.name;q('filelabel').textContent=proj.file;q('prompt').value=proj.prompt
 working('')
 if(['init','upload','project','extract','suggest','mask'].includes(action)){
  map=-1;pane='props'
  if(action==='suggest'&&selected?.method!=='B0'){view='edited';save()}
  navigate('edit')
 }else render()
 if(action==='upload'||action==='extract'||action==='project'){
  preview.draw({...proj,view},current().v,map,frames,divider())
 }
 if(action==='upload'){
  activeLab='runs';checkGPU()
  message(data.warning?'Draft saved · Retry Generate maps when the GPU is available':'Texture ready · CHORD maps loaded')
  if(data.warning)box('Your texture is saved. Use Generate maps to retry.\n'+data.warning)
  return
 }
 if(action==='dismissPlan'){message('Plan cancelled · material unchanged');return}
 if(action==='benchmark')message(study.current?.status==='paused'?'Study paused · resume from Study':'Study complete · results saved')
 if(action==='benchmark'||action==='suggest')checkGPU()
 if(action==='suggest'||action==='export'){
  const r=selected
  message('Completed · '+r.elapsed_s.toFixed(1)+' s')
  q('resulttitle').textContent=action==='export'?'Export complete':r.method==='B0'?'CHORD only · Editor unchanged':r.label+' · Applied'
  q('render').hidden=!data.comparison
  if(data.comparison)q('render').src=data.comparison
  const summary=r.preview_error?'Settings saved. Cycles could not render the comparison. Open Lab to retry without extra Qwen tokens.':
   ['B0','B1','B2','ALL'].includes(r.method)&&!r.passes?.length?'One Cycles comparison · No AI visual review':
   r.selected_pass?'Selected pass '+r.selected_pass+' of '+r.passes.length+(r.comparison_error?' · Comparison fallback':''):''
  const checks=[...(r.guidance?.warnings||[]),r.review_error?'Review interrupted. Kept a validated pass. See Lab for details.':''].join(' ')
  const explanation=r.method==='B4'&&r.selected_pass?[trialSummary(r),r.selection_reason].filter(Boolean).join(' '):r.observation
  q('choice').textContent=[summary,checks,explanation,action==='export'?'Saved in data/runs/'+r.id+'/export':r.revisions+' revisions','Run tokens · '+runTokens(r),r.elapsed_s.toFixed(1)+' s'].filter(Boolean).join('  /  ')
  q('result').querySelector('[data-open=scene]').hidden=!r.include?.[0]
  openDialog(q('result'))
 }else if(action==='approve'){message('Approved example saved locally')}
 else if(action==='reference'){message('Updated example retrieval preferences')}
 else if(action==='mask'){message('Metalness mask loaded')}
 else if(action==='extract'){message('CHORD maps ready · edits now reuse the cached maps')}
}
function failure(error){
 finishTrace();working('');message('Operation stopped · edits preserved')
 box(String(error))
}
new QWebChannel(qt.webChannelTransport,function(channel){
 bridge=channel.objects.desktop
 bridge.progress.connect(text=>{
  if(studying){
   q('studywork').textContent=text
   if(text.startsWith('Study · ')||text.startsWith('Preparing reference'))studyPanel.refresh('')
  }else if(picking){
   // Keep the current image visible during file preparation and cache hits.
   // Only fresh model inference needs a progress dialog.
   if(!root.inert){root.inert=true;finishTrace(true);checkGPU()}
   message(text)
   if(text.startsWith('CHORD'))working(text)
  }else if(!q('wait').open)working(text)
  else q('busy').textContent=text
 })
 bridge.proposal.connect(raw=>{try{showProposal(raw)}catch(e){bridge.decide('{"action":"cancel"}');failure(e)}})
 bridge.frame.connect(raw=>traceResult(raw).catch(e=>{finishTrace();failure(e)}))
 studyPanel.connect(bridge,request,s=>study=s,box,openDialog)
 checkGPU()
 setInterval(()=>{if(!document.hidden&&page==='edit'&&!busy&&!document.querySelector('dialog[open]'))checkGPU()},8000)
 bridge.failed.connect(failure)
 bridge.result.connect(raw=>receive(raw).catch(failure))
 request('init')
})
})()
