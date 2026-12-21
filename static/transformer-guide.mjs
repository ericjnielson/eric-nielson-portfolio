import foundations from './llm-foundations.mjs';
import learning from './llm-learning.mjs';
import systems from './llm-systems.mjs';
import agents from './llm-agents.mjs';

export const groups = [...foundations, ...learning, systems[0], ...agents, systems[1]];
const $ = id => document.getElementById(id);
const esc = text => text.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const percent = x => (100*x).toFixed(1)+'%';
const bar = (label,x,value) => `<div class="demo-bar"><span>${label}</span><i><b style="width:${100*x}%"></b></i><strong>${value}</strong></div>`;
const tile = (label,active) => `<span class="tile ${active?'active':''}">${label}</span>`;

// Each example is independent of the parameters used in the walkthrough.
// [control label, minimum, maximum, increment, initial value, render]
export const demos = [
  ['Angle between two vectors',0,180,5,45,deg=>{
    const a=deg*Math.PI/180, c=Math.cos(a);
    const x=100+76*c, y=90-76*Math.sin(a);
    const svg=`<svg viewBox="0 0 200 106" width="200" aria-hidden="true">
      <path d="M24 90a76 76 0 0 1 152 0" stroke="#465b73" stroke-dasharray="3 4" fill="none"/>
      <path d="M100 90H176" stroke="#8cb9ff" stroke-width="5" />
      <path d="M100 90L${x} ${y}" stroke="#62edcf" stroke-width="3"/>
      <path d="M${x} ${y} V90" stroke="#b3bbc7" stroke-dasharray="3 3"/>
      <circle cx="100" cy="90" r="4" fill="white"/><circle cx="${x}" cy="${y}" r="5" fill="#62edcf"/></svg>`;
    return [deg+'°',svg,`cos(${deg}°) = ${c.toFixed(3)}`,'The blue vector stays fixed. Turn the green vector through 90° to see their similarity change sign.'];
  }],
  ['Query heads sharing each key and value',0,3,1,2,power=>{
    const shared=2**power, kv=8/shared, name=kv===8?'MHA':kv===1?'MQA':'GQA';
    return [shared+' of 8',bar('Query heads',1,8)+bar('KV heads',kv/8,kv),
      `${name} · 8 ÷ ${shared} = ${kv} KV head${kv===1?'':'s'}`,
      `With equal head sizes, the KV cache needs ${percent(kv/8)} of the space used by ordinary multi-head attention.`];
  }],
  ['Experts selected for one token',1,4,1,2,k=>{
    const gates=[.56,.24,.12,.08], values=[4,2,1,-1];
    const sum=gates.slice(0,k).reduce((a,b)=>a+b,0);
    const weights=gates.map((v,i)=>i<k?v/sum:0);
    const result=weights.reduce((a,b,i)=>a+b*values[i],0);
    return [k+' of 4',weights.map((w,i)=>bar('Expert '+(i+1),w,percent(w))).join(''),
      `Weighted feature = ${result.toFixed(3)}`,'The router keeps the largest scores and rescales them to sum to one. The four experts would return 4, 2, 1 and −1 for this feature.'];
  }],
  ['LoRA rank',1,128,1,16,r=>{
    const full=1024**2, low=2048*r;
    return [r,bar('Full matrix',1,full.toLocaleString('en-US'))+bar('LoRA pair',low/full,low.toLocaleString('en-US')),
      `2 × 1,024 × ${r} = ${low.toLocaleString('en-US')}`,
      `Training the two thin matrices updates ${percent(low/full)} as many weights as tuning the entire 1,024 × 1,024 matrix. The original weights stay frozen.`];
  }],
  ['New probability ÷ old probability',0,2,.05,1.5,r=>{
    const clipped=Math.min(r,1.2);
    return [r.toFixed(2),bar('Unclipped',r/2,r.toFixed(2))+bar('PPO objective',clipped/2,clipped.toFixed(2)),
      `min(${r.toFixed(2)}, clip(${r.toFixed(2)}, 0.8, 1.2)) = ${clipped.toFixed(2)}`,
      'This action has advantage +1. Above a ratio of 1.2 the clipped objective stops rewarding further increases. A negative advantage reverses which end matters.'];
  }],
  ['Tokens cached for one sequence',512,16384,512,4096,t=>{
    const mib=2*32*t*8*128*2/2**20;
    return [t.toLocaleString('en-US'),bar('Keys',mib/2048,mib/2+' MiB')+bar('Values',mib/2048,mib/2+' MiB'),
      `2 × 32 × ${t} × 8 × 128 × 2 bytes = ${mib} MiB`,
      'Each of 32 layers stores keys and values for eight KV heads, 128 numbers per head and two bytes per number. Doubling the sequence doubles cache storage.'];
  }],
  ['Retrieved passages kept',1,6,1,3,k=>{
    const docs=[true,true,false,true,false,false], hits=docs.slice(0,k).filter(Boolean).length;
    return [k+' of 6',docs.map((good,i)=>tile('P'+(i+1)+(good?' ✓':''),i<k)).join(''),
      `${k} × 250 = ${k*250} input tokens`,
      `Checks mark useful passages. The highlighted selection includes ${hits} of the 3 relevant reports. Every additional passage consumes context, even when it adds no evidence.`];
  }],
  ['Correct flags among 10 predicted fouls',0,10,1,8,n=>{
    const precision=n/10, recall=n/16;
    return [n,bar('Precision',precision,percent(precision))+bar('Recall',recall,percent(recall)),
      `Precision = ${n}/10 · Recall = ${n}/16`,
      `The referee recorded 16 fouls. The model flagged 10 plays, including ${10-n} false alarms. It missed ${16-n} actual fouls.`];
  }],
  ['Denoising round',0,4,1,2,t=>{
    const words=['The','team','won','in','overtime','.'], order=[1,3,2,3,4,1];
    return [t+' of 4',words.map((word,i)=>tile(order[i]<=t?word:'[mask]',order[i]<=t)).join(''),
      `${order.filter(n=>n<=t).length} of 6 positions filled`,
      'This example fixes the most confident positions first, including punctuation. A different schedule can revise accepted tokens or fill several gaps at once.'];
  }]
];

function mountDemo(index){
  const [name,min,max,inc,initial,render]=demos[index];
  $('guide-demo').innerHTML=`<div class="demo-controls"><label for="demo-input">${name}</label>
    <output id="demo-value" for="demo-input"></output>
    <input id="demo-input" type="range" min="${min}" max="${max}" step="${inc}" value="${initial}"></div>
    <div id="demo-chart"></div><div class="demo-text"><code id="demo-math"></code><p id="demo-note"></p></div>`;
  const input=$('demo-input');
  function draw(){
    const [value,chart,math,note]=render(+input.value);
    $('demo-value').textContent=value;
    $('demo-chart').innerHTML=chart;
    $('demo-math').textContent=math;
    $('demo-note').textContent=note;
    input.setAttribute('aria-valuetext',String(value));
  }
  input.oninput=draw;
  draw();
}

const fold = text => text.toLowerCase().replace(/[^a-z0-9]+/g,' ').trim()
  .replace(/(flash|paged) attention/g,'$1attention').replace(/fine tuning/g,'finetuning');
const acronyms = new Set('ann rag mha gqa mqa rm ce cot rl arm kv bon bos'.split(' '));
export function findTopics(query){
  const terms=fold(query).split(' ');
  return groups.map(g=>g.topics.filter(topic=>{
    const text=fold([g.title,...topic].join(' '));
    return terms.every(term=>acronyms.has(term)?text.split(' ').includes(term):text.includes(term));
  }));
}

export function setupGuide(openStage){
  const nav=$('guide-nav'), menu=$('guide-select'), search=$('guide-search');
  let index=0, matches=findTopics(''), previous=0;
  $('topic-count').textContent=matches.flat().length;
  nav.innerHTML=groups.map((g,i)=>`<button data-group="${i}"><small>${i+1}</small>${esc(g.title)}<span></span></button>`).join('');
  menu.innerHTML=groups.map((g,i)=>`<option value="${i}">${esc(g.title)}</option>`).join('');

  function select(i){
    index=i;
    const group=groups[i], total=matches.flat().length, searching=!!search.value.trim();
    for(const [j,b] of [...nav.children].entries()){
      const n=matches[j].length;
      b.disabled=menu.options[j].disabled=n===0;
      b.setAttribute('aria-pressed',j===i);
      b.lastElementChild.textContent=n;
      menu.options[j].textContent=groups[j].title+' ('+n+')';
    }
    menu.selectedIndex=i;
    $('to-step').hidden=!group||i===8;
    $('to-diffusion').hidden=i!==8;
    $('guide-demo').hidden=searching||!group;
    $('group-title').textContent=group?.title??'No matching topics';
    $('group-intro').textContent=!group?'Try a shorter search or clear the search box.':
      searching?(matches[i].length===total
        ?`${total} ${total===1?'match':'matches'} in this group. Clear the search to explore the interactive examples.`
        :`Showing ${matches[i].length} of ${total} matches. Choose another group to see more results.`):group.intro;
    $('guide-status').textContent=total+' topics. '+$('group-title').textContent;
    if(!group){$('guide-topics').replaceChildren();return;}
    if(!searching)mountDemo(i);
    $('to-step').textContent='View step '+(group.step+1)+' ↑';
    $('guide-topics').innerHTML=matches[i].map(([name,explanation,math,example],j)=>
      `<details ${j===0?'open':''}><summary>${esc(name)}</summary>
        <div class="topic"><p>${esc(explanation)}</p><div><code>${esc(math)}</code><p>${esc(example)}</p></div></div>
      </details>`).join('');
  }
  nav.onclick=e=>{
    const b=e.target.closest('button');
    if(b)select(+b.dataset.group);
  };
  menu.onchange=()=>select(menu.selectedIndex);
  $('to-step').onclick=()=>openStage(groups[index].step);
  search.oninput=()=>{
    if(!search.value.trim()){matches=findTopics('');select(previous);return;}
    matches=findTopics(search.value);
    select(matches.findIndex(group=>group.length));
  };
  search.onfocus=()=>{if(!search.value.trim()&&index>=0)previous=index;};
  select(0);
}
