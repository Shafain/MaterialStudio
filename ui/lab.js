"use strict";
// Study summaries are local files. Updating the chart never starts an experiment.
const studyPanel=(()=>{
 const q=id=>document.querySelector('#sx-'+id)
 let api,loadStudy,displayError,openDialog,answer,reviewer,chosen='',pending=false,inApp=false,pausing=false
 const descriptions={
  B0:'Preset uses fixed rules on the estimated texture maps.',
  B1:'Qwen reads your request and texture once.',
  B2:'Retrieval adds the most relevant shader notes and any matching examples.',
  B3:'Review lets Qwen inspect a render and revise it up to twice. It keeps the last pass.',
  B4:'Best visual result respects your constraints. From version 9, Qwen compares tied finishes directly and can test an intermediate roughness. Versions 6–8 used finish checks for ties.',
  ALL:'All shader notes uses the full guide. The editor renders one comparison without AI visual review.'
 }
 const guides={
  median_success_s:'Seconds per successful run, including CHORD and Blender. Reference preparation is timed separately.',
  median_qwen_tokens_per_success:'Qwen input and output combined, including image tokens and retries. Presets use no Qwen tokens.',
  median_embedding_tokens_per_success:'Tokens used by Nomic to look up references during a run. Initial preparation is excluded.',
  median_chord_tokens_per_success:'CLIP tokens for the built-in map labels, excluding padding. Each trial runs CHORD once, so the same model normally uses the same number of tokens.',
  highest_device_mib:'Highest GPU memory use recorded during any trial. Other applications on this laptop are included.',
  valid_exports:'Completed exports with all required files. A valid export can still look wrong.',
  corrections:'Total number of extra renders after the first suggestion across successful trials. Only review workflows make corrections.'
 }
 const num=n=>n==null?'—':n.toLocaleString(undefined,{maximumFractionDigits:2})
 const total=(rows,k)=>rows.reduce((sum,[,row])=>sum+(row[k]||0),0)
 const text=(tag,txt,cls='')=>{const n=document.createElement(tag);n.textContent=txt;n.className=cls;return n}
 const label={B0:'Preset',B1:'Qwen',B2:'Retrieval',B3:'Review',B4:'Best pass',ALL:'All notes'}
 function table(el,columns,rows){
  el.replaceChildren()
  const t=document.createElement('table'),head=t.createTHead().insertRow(),body=t.createTBody()
  columns.forEach(v=>head.append(text('th',v)))
  for(const row of rows){const tr=body.insertRow();for(const value of row)tr.insertCell().textContent=value}
  el.append(t)
 }
 function draw(data){
  const state=data.current||{},list=data.list||[],rows=Object.entries(data.results||{})
  const rawB0=data.results?.B0?.workflow==='B0 · CHORD only'
  chosen=state.key||''
  const select=q('studyselect')
  if([...select.options].map(o=>o.value).join()!==list.map(r=>r.key).join()){
   select.replaceChildren()
   list.forEach(r=>select.add(new Option(r.planned+' trials · '+(r.key==='recorded'?'Course results':r.key),r.key)))
  }
  select.hidden=!list.length;select.value=chosen
  const recorded=chosen==='recorded'
  q('studyfiles').dataset.open=recorded?'recorded':'study'
  q('studyfiles').textContent=recorded?'Report and CSV':'Study files'
  q('reviewform').hidden=recorded
  const running=inApp||state.status==='running',paused=!running&&['paused','interrupted'].includes(state.status)
  const occupied=running||list.some(s=>s.status==='running'&&s.key!==chosen)
  if(!running)pausing=false
  q('pause').hidden=!running;q('pause').disabled=pausing
  q('pause').textContent=pausing?'Pausing after this trial…':'Pause after current trial'
  q('resume').hidden=!paused;q('resume').disabled=occupied
  q('bench').disabled=occupied
  q('profile').disabled=occupied
  q('fresh').hidden=running
  q('existing').hidden=!running&&!paused
  q('existinglabel').textContent=running?'The GPU is in use. You can leave this screen open to watch progress. Pausing saves all completed work.':
    'Continue this study using its original textures, settings and references.'
  q('studyaction').textContent=running?'Study in progress':paused?'Continue or start a new study':'New study'
  q('studytitle').textContent=chosen?({full:'Five workflows',compact:'Three workflows',notes:'Shader notes'})[state.profile]:'Experiment results'
  q('studybadge').textContent=inApp?'running':state.status||'Ready'
  const done=total(rows,'attempts'),failed=total(rows,'failed'),plan=state.planned||0
  q('progress').hidden=!plan;q('progress').max=plan||1;q('progress').value=done
  q('progressnote').textContent=plan?[done+' of '+plan+' finished',total(rows,'valid_exports')+' valid',failed+' failed',(plan-done)+' remaining',running&&state.method?'Running '+state.method:''].filter(Boolean).join(' · '):''
  q('dashboard').hidden=!rows.length;q('studyempty').hidden=!!rows.length
  const h=data.ratings||{}
  q('reviewstart').disabled=running||!total(rows,'valid_exports')
  q('reviewer').disabled=q('reviewstart').disabled
  q('reviewcount').textContent=recorded?'These measurements are read-only. Run a local study to collect ratings for your own renders.':running?'Available once the study finishes or pauses.':
    h.trials?h.trials+' rated renders · '+h.reviewers+' reviewers':'No human ratings yet.'
  const k=q('measure').value,isRating=k.startsWith('rating')
  const values=rows.map(([id,r])=>isRating?h.methods?.[id]?.scores[Number(k.slice(-1))]:r[k])
  const max=isRating?5:Math.max(1,...values.filter(v=>v!=null))
  q('graphlabel').textContent=isRating?'Mean human rating':k.startsWith('median')?'Median per valid export':q('measure').selectedOptions[0].text
  const bars=q('bars');bars.replaceChildren()
  for(const [i,[id,r]] of rows.entries()){
   const line=text('div','','bar-row'),track=text('div','','track'),fill=text('span','','fill')
   const value=values[i],unit=k==='median_success_s'?' s':k==='highest_device_mib'?' MiB':isRating?' / 5':''
   fill.style.width=100*(value||0)/max+'%';track.append(fill)
   line.append(text('div',id+' · '+(id==='B0'&&rawB0?'CHORD only':label[id])),track,text('b',num(value)+(value==null?'':unit)));bars.append(line)
  }
  q('graphnote').textContent=isRating?'Each image counts once. A dash means it has no human ratings yet.':guides[k]
  if(k==='median_chord_tokens_per_success'){
   const estimated=total(rows,'reconstructed_chord_counts')
   const missing=total(rows,'valid_exports')-total(rows,'successes_with_chord_counts')
   if(estimated)q('graphnote').textContent+=' Counts for '+estimated+' exports were reconstructed from the recorded model versions.'
   if(missing)q('graphnote').textContent+=' Missing counts for '+missing+' exports are excluded.'
  }
  const explain=q('methodlist')
  explain.replaceChildren(...rows.map(([id])=>text('p',id+' · '+(id==='B0'&&rawB0?
   'CHORD uses only the input texture. The prompt is reserved for evaluation.':descriptions[id]),'muted')))
  table(q('study'),['Method','Planned','Valid','Failed','Pending','Rated'],rows.map(([id,r])=>[id,r.planned,r.valid_exports,r.failed,r.pending,h.methods?.[id]?.rated||0]))
  const more=q('study-stages')
  table(more,['Method','CHORD','Qwen','Cycles*','Review errors','OOM'],rows.map(([id,r])=>[id,
   ...[r.median_chord_s,r.median_qwen_s,r.median_blender_s].map(v=>v==null?'—':num(v)+' s'),
   r.review_failures+r.comparison_failures,r.oom_incidents]))
  more.append(text('div','Median stage times. *Cycles includes map baking during review. OOM counts memory errors, including recovered ones.','muted'))
  if(state.preparation)more.append(text('div','Reference preparation · '+num(state.preparation.elapsed_s)+' s · '+num(state.preparation.embedding_input_tokens)+' embedding tokens','muted'))
  if(state.error)more.append(text('div',state.error,'lab-note'))
  q('measure').onchange=()=>draw(data)
 }
 function refresh(key=chosen){
  if(!api||pending)return
  pending=true
  api.getStudy(key,raw=>{
   pending=false
   if(!raw)return
   const data=JSON.parse(raw)
   loadStudy(data);draw(data)
  })
 }
 function pause(){
  api.pauseStudy(chosen)
  pausing=true
  q('pause').disabled=true;q('pause').textContent='Pausing after this trial…'
 }
 let requestID=0
 function rate(submission=null){
  const id=++requestID
  q('nextscore').disabled=true
  q('scores').inert=true
  api.rate(JSON.stringify({study:chosen,reviewer,answer:submission}),async raw=>{
   if(id!==requestID)return
   const status=JSON.parse(raw)
   if(status.error){q('blind').close();displayError(status.error);return}
   if(!status.id){
    q('blind').close();refresh();displayError('You have rated all '+status.total+' available renders. Your scores are saved locally.');return
   }
   try{
    await Promise.all([status.texture,status.render].map(url=>{
     const pic=new Image();pic.src=url;return pic.decode()
    }))
   }catch{
    if(id===requestID){q('blind').close();displayError('Could not read this texture or render. Check the study files.')}
    return
   }
   if(id!==requestID)return
   answer={id:status.id,scores:[0,0,0]}
   q('scores').inert=false
   q('blindprogress').textContent=reviewer+' · '+(status.done+1)+' of '+status.total
   q('blindprompt').textContent=status.prompt
   q('blindsource').src=status.texture;q('blindrender').src=status.render
   q('scores').replaceChildren()
   ;['Request match','Physical realism','Detail preserved'].forEach((label,i)=>{
    const row=text('div','','score-row');row.append(text('span',label))
    for(let n=1;n<=5;n++){
     const btn=text('button',String(n))
     btn.setAttribute('aria-label',label+' '+n);btn.setAttribute('aria-pressed','false')
     btn.onclick=()=>{
      answer.scores[i]=n
      row.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b===btn)))
      q('nextscore').disabled=answer.scores.includes(0)
     }
     row.append(btn)
    }
    q('scores').append(row)
   })
   openDialog(q('blind'))
  })
 }
 function connect(bridge,request,save,box,show){
  api=bridge;loadStudy=save;displayError=box;openDialog=show
  q('studyselect').onchange=()=>refresh(q('studyselect').value)
  q('resume').onclick=()=>box('Continue unfinished trials with the saved inputs and reference materials?',()=>request('benchmark',{resume:chosen}),'Resume')
  q('pause').onclick=pause
  q('reviewstart').onclick=()=>{
   reviewer=q('reviewer').value.trim()
   if(!/^[a-zA-Z0-9_-]{1,32}$/.test(reviewer)){box('Enter a reviewer ID such as R1. Use letters, numbers, hyphens or underscores.');return}
   rate()
  }
  q('reviewclose').onclick=()=>q('blind').close()
  q('blind').onclose=()=>{requestID++;refresh()}
  q('nextscore').onclick=()=>rate(answer)
  setInterval(()=>{if(!document.hidden&&!document.querySelector('dialog[open]')&&q('dashboard').closest('[data-panel]').offsetWidth)refresh()},6000)
 }
 function busy(active,key=''){
  inApp=active;pausing=false
  q('studywork').hidden=!active
  q('studyselect').disabled=active
  if(active){
   chosen=key
   q('studywork').textContent='Preparing study…'
   q('existing').hidden=false;q('fresh').hidden=true
   q('pause').hidden=false;q('pause').disabled=false;q('resume').hidden=true
   q('reviewstart').disabled=true
  }
  for(const b of document.querySelectorAll('header nav button,.lab-page [data-to],.lab-tabs button,.lab-page #sx-studyfiles'))b.disabled=active
 }
 return {connect,draw,refresh,busy}
})()
