import { params, train, vocab } from './transformer-model.mjs';
import { embeddingPlot, rotationPlot } from './transformer-geometry.mjs';

const blue = '#8cb9ff', mint = '#62edcf', gold = '#f3b86a', white = '#eef4ff';
const tones = [blue, mint, gold], faded = '#a6b5ca', lineColor = '#3d516c';
const num = (v,n=3) => v.toFixed(n).replace('-', '−');
export const pct = p => num(100*p,1)+'%';
export const label = id => id===8 ? 'end' : vocab[id].trim();
const svg = (alt,body,h=266) =>
  `<svg viewBox="0 0 540 ${h}" role="img" aria-label="${alt}" font-family="Inter, sans-serif">${body}</svg>`;
const text = (x,y,str,c=white,sz=15,weight=500,anchor='middle') =>
  `<text x="${x}" y="${y}" font-weight="${weight}" text-anchor="${anchor}" font-size="${sz}" fill="${c}">${str}</text>`;
const path = (d,color=lineColor,w=1.6,opacity=1) =>
  `<path d="${d}" fill="none" stroke="${color}" opacity="${opacity}" stroke-width="${w}" stroke-linecap="round"/>`;
const rect = (x,y,w,h,bg,r=7,stroke='none') =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${bg}" rx="${r}" stroke="${stroke}"/>`;
const dot = (x,y,r,color) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${color}"/>`;
const chip = (x,y,w,str,c,sz=16,h=34) =>
  rect(x-w/2,y-h/2,w,h,c+'17',8,c+'90') + text(x,y+sz*.34,str,c,sz,600);
const down = (x,y,c) => path(`M${x-4} ${y-5}l4 5 4-5`,c);
const words = f => f.ids.map(label);
const group = (rows, fn) => rows.map(fn).join('');

function pieces({ stages, frame, f }) {
  const form = stages[frame];
  const count = form.join(' ').split(' ').length;
  const columns = [86,270,454];
  let diagram = text(270,20,'CHARACTERS',faded,12,600);
  form.forEach((row,i) => {
    const x = columns[i], color=tones[i], chars=stages[0][i].split(' ');
    const merged = row.split(' ');
    chars.forEach((ch,j) => {
      const center = x+(j-(chars.length-1)/2)*31;
      diagram += rect(center-13,34,26,32,color+'12',6,color+'66')+
        text(center,55,ch,color,17,600)+
        path(`M${center} 67 C${center} 88 ${x} 82 ${x} 110`,color,1.35,.66);
    });
    diagram += down(x,110,color);
    const token=merged.join('  ');
    diagram += chip(x,135,145,token,color,merged.length===1?22:16,43);
    diagram += path(`M${x} 158v39`,color,1.6,merged.length===1 ? .95 : .23)+down(x,198,color);
    diagram += chip(x,222,86,merged.length===1?'ID  '+f.ids[i]:'…',merged.length===1?color:faded);
  });
  return [svg('Characters merge into token pieces. '+rowLabel(form)+' maps to '+f.ids.join(', ')+' when complete.',diagram,252),
    `<b>${count} pieces</b> after ${frame} of 10 merges. ${frame===10?'Press play to see each pair join.':'An ID appears when a word is complete.'}`];
}
function rowLabel(form) { return form.join(' ').replaceAll('_','space '); }

function attention({ f, frame, head }) {
  const a=f.heads[head], w=a.weights[2], active=Math.min(frame,3);
  const xs=[85,270,455], names=words(f), values=f.V.map(v=>v[head*2]);
  let d=text(270,17,'QUERY',faded,12,600) + chip(270,45,110,'will',gold,18,35);
  xs.forEach((x,i)=>{
    const on=i<active;
    const c=tones[i];
    const width=on?2+13*w[i]:1.5;
    d+=path(`M${270+(i-1)*29} 66 C${270+(i-1)*40} 100 ${x} 93 ${x} 154`,c,width,on?.72:.24);
    d+=rect(x-40,102,80,29,'#10151f',7)+text(x,122,on?pct(w[i]):'…',c,16,650);
    d+=chip(x,173,121,names[i],c,18);
    d+=text(x,215,'Value  '+num(values[i]),faded,15);
    d+=text(x,243,on?'→  '+num(w[i]*values[i]):'—',c,17,600);
  });
  return [svg('Attention shares for “will”. '+names.map((name,i)=>name+' '+pct(w[i])).join(', '),d),
    frame===4?`Sum of contributions <b>${num(a.context[2][0])}</b> · Head ${head?'B':'A'}, first feature`:
      'Line thickness shows attention. Each share multiplies the value below it.'];
}

function matrix({ f, coord, frame }) {
  const row=f.C[2], weights=params.O.map(r=>r[coord]);
  let d='',sum=0;
  ['Head output','Weight '+(coord+1),'Product','Running sum'].forEach((s,j)=>d+=text(74+j*130,24,s,faded,14,550));
  row.forEach((v,i)=>{
    const y=57+i*44, c=i<2?blue:mint, w=weights[i], on=i<frame;
    sum+=v*w;
    d+=text(11,y+5,(i<2?'A':'B')+(i%2+1),c,13)+chip(82,y,86,num(v),c,15);
    d+=text(142,y+6,'×',faded,18)+chip(204,y,87,num(w,1),gold,15);
    d+=text(265,y+6,'=',faded,17)+chip(334,y,95,on?num(v*w):'…',on?c:faded,15);
    d+=text(462,y+6,on?num(sum):'—',on?white:faded,16,650);
  });
  const orig=f.X[2][coord],change=f.O[2][coord];
  d+=rect(7,213,526,45,'#1a2d35',8)+text(270,241,frame===5?
    `Residual    ${num(orig)} + (${num(change)}) ≈ ${num(f.R[2][coord])}`:'Add the original feature after the last product',mint,16,600);
  return [svg('Four products for output feature '+(coord+1)+' and the residual addition',d),
    'The first two inputs come from head A. The last two come from head B.'];
}

function network({ f, frame }) {
  const vals=[f.M[2],f.U[2],f.Z[2],f.D[2]];
  const names=['Rescaled','Signal','Gated','Change'],colors=[blue,gold,mint,blue];
  let links='',nodes='';
  vals.forEach((layer,i)=>{
    const x=64+137*i,c=colors[i];
    nodes+=text(x,24,names[i],c,15,600);
    layer.forEach((v,j)=>{
      const y=60+47*j;
      if(i>0)for(let k=0;k<4;k++){
        if(i===2 && k!==j)continue;
        const scale=i===1?params.U[k][j]:i===2?f.S[2][j]:params.D[k][j];
        links+=path(`M${x-100} ${60+k*47}L${x-37} ${y}`,scale<0?gold:mint,1+Math.abs(scale)*4,frame>=i ? .62 : .12);
      }
      nodes+=rect(x-38,y-15,76,30,'#10151f',7)+chip(x,y,76,frame>=i?num(v):'…',frame>=i?c:faded,15,30);
    });
  });
  nodes+=text(270,252,frame===4?'Add residual and normalize   →   ['+f.F[2].map(v=>num(v,2)).join(', ')+']':'Gate 1     '+num(f.U[2][0])+' × ('+num(f.S[2][0])+') ≈ '+num(f.Z[2][0]),mint,15,600);
  return [svg('Signals, gated activations and changes for all four features of “will”',links+nodes),
    'Lines show weights or gate multipliers. Mint is positive, gold is negative.'];
}

function probabilities({f,focus,frame}){
  const scores=f.logits[2],probs=f.probs[2],max=Math.max(...scores);
  const ids=probs.map((_,id)=>id).sort((i,j)=>probs[j]-probs[i]);
  const vals=[scores,scores.map(v=>v-max),scores.map(v=>Math.exp(v-max)),probs][frame];
  const min=Math.min(0,...vals), span=Math.max(0,...vals,...(frame>=2?[1]:[]))-min;
  // Use a shared zero line for all signed bars in this frame.
  const bars=ids.map(id=>{
    const v=vals[id], left=(Math.min(v,0)-min)/span*100;
    const shown=frame===3?pct(v):num(v);
    return `<button class="prob" data-focus="${id}" aria-pressed="${focus===id}"><span>${label(id)}</span><span class="track" style="background-image:linear-gradient(90deg,transparent ${-min/span*100}%,#8a99ad ${-min/span*100}%,transparent calc(${-min/span*100}% + 2px))"><span class="bar" style="margin-left:${left}%;width:${100*Math.abs(v)/span}%;${v<0?'background:'+gold:''}"></span></span><span>${shown}</span></button>`;
  }).join('');
  const hint=['Raw scores for every candidate','Subtract the largest score','Exponentiate each difference','Divide by the sum to get probabilities'][frame];
  return ['<div class="chart">'+bars+'</div>',hint+'. Select a word to inspect its calculation.'];
}
function greedy({f,second,third,frame}){
  let d='', cumulative=1;
  [f,second,third].forEach((pass,i)=>{
    const id=pass.greedy.at(-1),prob=pass.probs.at(-1)[id],y=41+62*i;
    cumulative*=prob;
    const prefix=pass.ids.map(i=>vocab[i]).join('');
    d+=rect(7,y-23,526,46,'#192331',9)+text(29,y+6,prefix,i<=frame?white:faded,18,550,'start');
    d+=text(300,y+6,'→',faded,22)+chip(376,y,92,i<frame?label(id):'…',i<frame?mint:faded,17);
    d+=text(477,y+6,i<frame?pct(prob):'—',i<frame?mint:faded,16,600);
  });
  d+=text(270,224,frame===3?third.ids.map(i=>vocab[i]).join(''):'Append each prediction to the input',mint,22,600);
  return [svg('Three greedy decoding passes, ending at the stop marker',d,246),
    frame===3?'Path probability under unfiltered sampling, including the end marker &nbsp; <b>'+pct(cumulative)+'</b>':'The next pass can reuse keys and values for earlier words.'];
}

function sampling({f,frame,sample,draw}) {
  const {probs,id}=sample;
  const ids=probs.map((_,i)=>i).filter(i=>probs[i]>0).sort((a,b)=>probs[b]-probs[a]||a-b);
  let d=text(270,25,'FILTERED PROBABILITY',faded,13,600),total=0;
  const colors=[blue,mint,gold,'#c6a7ff','#f293af','#bee087','#ec9e7b','#9086f1','#e8da8c'];
  ids.forEach((i,j)=>{
    const width=490*probs[i];
    d+=rect(25+total*490,61,width,43,colors[j],1);
    if(width>52)d+=text(25+total*490+width/2,88,label(i),'#10151f',15,650);
    total+=probs[i];
  });
  d+=text(25,125,'0',faded)+text(515,125,'1',faded);
  if(frame>=1){
    const x=25+draw*490;
    d+=path(`M${x} 50V112`,white,3)+dot(x,47,6,white)+text(270,148,'Draw  '+num(draw,4),white,16,550);
  }
  d+=text(270,192,frame>=2?'Selected    '+label(id)+'    ·    '+pct(probs[id]):'Each token gets a slice of the bar.',mint,19,600);
  return [svg('Sampling from a unit interval. '+ids.map(i=>label(i)+' '+pct(probs[i])).join(', '),d,206),
    'One draw from the original prompt. Adjust the draw to cross a boundary.'];
}

function learning({ f, frame, target, rate, training }){
  const n=20, start=f.probs[2][target];
  const curve=Array.from({length:n+1},(_,i)=>train(f,target,rate*i/n).probs[target]);
  const x=i=>53+i*22.8,y=v=>191-153*v;
  let d=text(52,20,'P('+label(target)+')',mint,14,600,'start')+
    text(510,20,'Loss    '+num(training.loss)+'  →  '+num(-Math.log(curve[frame])),faded,14,550,'end');
  for(let i=0;i<=4;i++){
    d+=path('M53 '+y(i/4)+'H510',lineColor,1,.6)+text(46,y(i/4)+5,i*25+'%',faded,13,500,'end')+
      text(x(i*5),213,i*25+'%',faded,13);
  }
  const trace=curve.map((p,i)=>(i?'L':'M')+x(i)+' '+y(p));
  d+=path(trace.join(' '),mint,2,.22)+path(trace.slice(0,frame+1).join(' '),mint,3);
  d+=path(`M${x(frame)} 191V${y(curve[frame])}`,mint,1.2,.58)+dot(x(frame),y(curve[frame]),5.5,mint);
  d+=text(270,244,'Fraction of one training step',faded,14);
  return [svg('Target probability as the output weights move through a single update',d,253),
    'Probability of “'+label(target)+'” &nbsp; '+pct(start)+' → <b>'+pct(curve[frame])+'</b> &nbsp; · &nbsp; '+(frame*5)+'% of step'];
}

export function scene(m){
  switch(m.step){
    case 0:return pieces(m);
    case 1:return [embeddingPlot(m.f,m.angle+m.frame/36*Math.PI*2,m.elevation),
      'Drag to rotate · <b>'+m.noun+'</b> &nbsp; ['+m.f.X[1].join(', ')+'] · x4 is omitted from the plot.'];
    case 2:return [rotationPlot(m.f,m.frame/30),
      'Query rotation <b>'+num(m.frame/15,2)+' rad</b> · Key rotation <b>'+num(m.frame/30,2)+' rad</b>'];
    case 3:return attention(m);
    case 4:return matrix(m);
    case 5:return network(m);
    case 6:return probabilities(m);
    case 7:return m.mode==='sample'?sampling(m):greedy(m);
    case 8:return learning(m);
  }
}
