import { forward, sample, tokenize, train } from './transformer-model.mjs';
import { explain } from './transformer-explanations.mjs';
import { scene, label, pct } from './transformer-scenes.mjs';
import { setupGuide } from './transformer-guide.mjs';

const $ = id => document.getElementById(id);
const icon = d => `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${d}"/></svg>`;
const icons = {
  prev: 'M19 12H5m6-6-6 6 6 6',
  next: 'M5 12h14m-6-6 6 6-6 6',
  reset: 'M4 4v6h6M4 10a8.5 8.5 0 1 1 .8 6',
  minus: 'M6 5v14m12-14L8 12l10 7z',
  plus: 'M18 5v14M6 5l10 7-10 7z',
  play: 'M7 4v16l12-8z',
  pause: 'M8 5v14M16 5v14'
};
// Short names double as stable deep links. The last two numbers set frame count and timing.
const stages = [
  ['Tokens','Tokenization','M3 7V4h18v3m-9-3v16m-4 0h8',10,530],
  ['Embeddings','Embedding space','M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10',36,100],
  ['Position','Rotary position encoding','M3 12a9 9 0 1 0 9-9M12 7v5l4 2M3 4v5h5',30,110],
  ['Attention','Attention from “will”','M12 7v3M5 17c0-5 7-4 7-10 0 6 7 5 7 10M12 11v6M10 5a2 2 0 1 0 4 0 2 2 0 1 0-4 0M3 19h4m3 0h4m3 0h4',4,850],
  ['Matrix math','Mix the two heads','M7 3H3v18h4M17 3h4v18h-4M8 8h2m4 0h2m-8 8h2m4 0h2',5,780],
  ['Network','Gated feed-forward network','M4 5 12 12 4 19M20 5 12 12l8 7M4 5h16M4 19h16M12 3v18',4,870],
  ['Softmax','Next-token probabilities','M3 20h18M6 16V9m6 7V4m6 12V7',3,1050],
  ['Generation','Generate a continuation','M3 6h14M3 12h10m-10 6h8m5-5 5 4-5 4',3,950],
  ['Training','Update the output weights','M4 4v16h16M7 16l4-6 4 2 5-8M16 4h4v4',20,165]
].map(([name,title,path,frames,delay])=>({name,title,path,frames,delay,slug:name.toLowerCase().replace(' ','-')}));
const defaults = {
  noun:'team',step:0,level:'intuition',head:0,coord:0,mode:'greedy',focus:4,
  angle:0.65,elevation:0.42,rate:0.15,target:4,temp:1,k:9,topP:0.9,draw:0.68
};
const m = {...defaults};
let timer;
const maximum = () => m.step===7 && m.mode==='sample' ? 2 : stages[m.step].frames;
function evaluate(){
  const {ids, stages:merges}=tokenize(m.noun);
  m.stages=merges;
  m.f=forward(ids);
  const secondIds=[...ids,m.f.greedy[2]];
  m.second=forward(secondIds);
  m.third=forward([...secondIds,m.second.greedy[3]]);
  m.focus=m.f.greedy[2];
  adjust();
  $('winner').textContent=label(m.focus);
  $('confidence').textContent=pct(m.f.probs[2][m.focus]);
  for (const b of document.querySelectorAll('[data-noun]')) b.setAttribute('aria-pressed',b.dataset.noun===m.noun);
}
function adjust(){
  m.training=train(m.f,m.target,m.rate);
  m.sample=sample(m.f.logits[2],m.temp,m.k,m.topP,m.draw);
}
function lesson(){
  const info=explain(m);
  $('counter').textContent='Step '+(m.step+1)+' of 9   /   '+stages[m.step].name;
  $('question').textContent=info.title;
  $('lesson').innerHTML=info[m.level];
  $('handoff').textContent=info.handoff;
  for(const b of $('layers').children)b.setAttribute('aria-pressed',b.dataset.level===m.level);
}
function paint(){
  const [graph,caption]=scene(m);
  const focused=document.activeElement?.dataset?.focus;
  $('art').innerHTML=graph;
  if(focused!==undefined)$('art').querySelector('[data-focus="'+focused+'"]')?.focus({preventScroll:true});
  $('caption').innerHTML=caption;
  $('scrub').max=maximum();
  $('scrub').value=m.frame;
  $('frame').textContent=m.frame+' / '+maximum();
  $('minus').disabled=m.frame===0;
  $('plus').disabled=m.frame===maximum();
}
function playing(){
  $('play').innerHTML=icon(timer?icons.pause:icons.play);
  const action=timer?'Pause':m.frame===maximum()?'Replay calculation':'Play calculation';
  $('play').setAttribute('aria-label',action);
  $('play').title=action;
}
function stop(){
  clearInterval(timer);
  timer=undefined;
  playing();
}
function frame(n){
  m.frame=Math.max(0,Math.min(maximum(),n));
  stop();
  paint();
}
$('play').onclick=()=>{
  if(timer){stop();return;}
  if(m.frame===maximum())frame(0);
  timer=setInterval(()=>{
    m.frame++;
    paint();
    if(m.frame===maximum())stop();
  },stages[m.step].delay);
  playing();
};
for(const [id,d] of [['minus',icons.minus],['plus',icons.plus],['rewind',icons.reset]])$(id).innerHTML=icon(d);
$('minus').onclick=()=>frame(m.frame-1);
$('plus').onclick=()=>frame(m.frame+1);
$('rewind').onclick=()=>frame(0);
$('scrub').oninput=e=>frame(+e.target.value);
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
const format=(key,v)=>key==='k'?v:key==='topP'?Math.round(v*100)+'%':v.toFixed(key==='draw'?4:2);
function slider(key,title,min,max,by){
  return `<label>${title}<input type="range" min="${min}" max="${max}" step="${by}" value="${m[key]}" data-control="${key}" aria-label="${title}"><output>${format(key,m[key])}</output></label>`;
}
function select(key,choices){
  return choices.map(([value,title])=>`<button data-key="${key}" data-choice="${value}" aria-pressed="${value===m[key]}">${title}</button>`).join('');
}
function controls(){
  let pick='',more='';
  if(m.step===1)pick='<button data-view>Reset view</button>';
  if(m.step===3)pick=select('head',[[0,'Head A'],[1,'Head B']]);
  if(m.step===4)pick=select('coord',[0,1,2,3].map(n=>[n,'x'+(n+1)]));
  if(m.step===7){
    pick=select('mode',[['greedy','Greedy'],['sample','Sample']]);
    if(m.mode==='sample')more=slider('temp','Temperature',0.1,3,.05)+slider('k','Top k',1,9,1)+
        slider('topP','Top p',.01,1,.01)+slider('draw','Draw',0,.9999,.0001);
  }
  if(m.step===8){
    pick='<span class="micro">Target</span>'+select('target',[4,5,6].map(n=>[n,label(n)]));
    more=slider('rate','Learning rate',0,1,.01);
  }
  $('picker').innerHTML=pick;
  $('extras').innerHTML=more;
  $('art').toggleAttribute('data-orbit',m.step===1);
}
$('extras').oninput=e=>{
  const input=e.target,key=input.dataset.control;
  m[key]=+input.value;
  input.nextElementSibling.textContent=format(key,m[key]);
  adjust();frame(maximum());lesson();
};
$('picker').onclick=e=>{
  const b=e.target.closest('button');
  if(!b)return;
  if(b.hasAttribute('data-view')){
    m.angle=defaults.angle;m.elevation=defaults.elevation;frame(maximum());return;
  }
  const {key,choice}=b.dataset;
  m[key]=key==='mode'?choice:+choice;
  for(const item of $('picker').querySelectorAll('button'))item.setAttribute('aria-pressed',item===b);
  if(key==='mode'){
    controls();
    $('picker').querySelector('[aria-pressed=true]').focus({preventScroll:true});
  }
  adjust();frame(maximum());lesson();
};
$('art').onclick=e=>{
  const bar=e.target.closest('[data-focus]');
  if(!bar)return;
  m.focus=+bar.dataset.focus;m.level='calculation';
  frame(maximum());lesson();
};
let drag;
$('art').onpointerdown=e=>{
  if(m.step!==1)return;
  stop();drag={x:e.clientX,y:e.clientY,angle:m.angle,elevation:m.elevation};
  $('art').setPointerCapture(e.pointerId);
};
$('art').onpointermove=e=>{
  if(!drag||m.step!==1)return;
  m.angle=drag.angle+(e.clientX-drag.x)*.013;
  m.elevation=Math.max(-.9,Math.min(.9,drag.elevation+(e.clientY-drag.y)*.009));
  paint();
};
$('art').onlostpointercapture=()=>{drag=null;};
$('layers').onclick=e=>{
  if(e.target.dataset.level){m.level=e.target.dataset.level;lesson();}
};
const nav=$('path');
nav.innerHTML=stages.map((s,i)=>`<button data-index="${i}" aria-label="Step ${i+1}, ${s.name}"><i>${icon(s.path)}</i>${s.name}</button>`).join('');
function reveal(){
  const current=nav.children[m.step];
  const r=current.getBoundingClientRect(), bar=nav.getBoundingClientRect();
  nav.scrollLeft+=r.left+r.width/2-bar.left-bar.width/2;
}
function show(step,scroll=false,writeHash=true){
  m.step=step;
  for(const [i,b] of [...nav.children].entries()){
    b.classList.toggle('done',i<step);
    if(i===step)b.setAttribute('aria-current','step');
    else b.removeAttribute('aria-current');
  }
  $('scene-name').textContent=stages[step].title;
  $('prev').disabled=step===0;
  $('next').innerHTML=(step===8?'Back to tokens':'Next · '+stages[step+1].name)+icon(step===8?icons.reset:icons.next);
  controls();frame(maximum());lesson();reveal();
  $('status').textContent=$('counter').textContent+'. '+$('question').textContent;
  if(writeHash)history.replaceState(null,'','#'+stages[step].slug);
  if(scroll && (nav.getBoundingClientRect().top<3||nav.getBoundingClientRect().bottom>innerHeight*.55)){
    const top=document.querySelector('.walkthrough').getBoundingClientRect().top;
    window.scrollBy({top,behavior:'instant'});
  }
}
nav.onclick=e=>{
  const b=e.target.closest('button');
  if(b)show(+b.dataset.index,true);
};
$('prev').innerHTML=icon(icons.prev)+' Previous';
$('prev').onclick=()=>show(m.step-1,true);
$('next').onclick=()=>show((m.step+1)%stages.length,true);
$('prediction').onclick=()=>show(6,true);
$('reset').innerHTML=icon(icons.reset)+' Reset model';
$('reset').setAttribute('aria-label','Reset model');
$('reset').onclick=()=>{Object.assign(m,defaults);evaluate();show(0);$('main').scrollIntoView({block:'start'});};
$('about').onclick=()=>$('about-model').showModal();
for(const b of document.querySelectorAll('[data-noun]'))b.onclick=()=>{
  m.noun=b.dataset.noun;evaluate();show(m.step);
  $('status').textContent='The '+m.noun+' will. Top prediction '+$('winner').textContent+' at '+$('confidence').textContent;
};
function fromURL(){
  const stage=stages.findIndex(s=>location.hash==='#'+s.slug);
  if(stage>=0)show(stage,false,false);
}
window.addEventListener('hashchange',fromURL);
window.addEventListener('resize',reveal);
evaluate();
show(0,false,false);
fromURL();
setupGuide(step=>{show(step,true); nav.children[step].focus({preventScroll:true});});
