(() => {
'use strict';
const q=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)],data=window.research;
function pressed(sel,btn){all(sel).forEach(b=>b.setAttribute('aria-pressed',String(b===btn)))}
function menu(open){
 q('.menu').setAttribute('aria-expanded',String(open));q('.nav').classList.toggle('open',open)
}
q('.menu').onclick=()=>menu(!q('.nav').classList.contains('open'));
all('nav a').forEach(a=>a.onclick=()=>menu(false));
document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false)});
const modal=q('#figure'),diagram=q('.diagram'),overview=q('.diagram img');
const figureSrc=window.embeddedAssets?.['method.webp']||'method.webp';
function loadFigure(){
 if(!overview.hasAttribute('src')||(overview.complete&&!overview.naturalWidth))overview.src=figureSrc
}
const nearMethod=new IntersectionObserver(([entry])=>{
 if(!entry.isIntersecting)return;
 loadFigure();nearMethod.disconnect()
},{rootMargin:'220px 0px'});
nearMethod.observe(diagram);
diagram.onfocus=loadFigure;
diagram.onclick=()=>{
 loadFigure();
 const image=modal.querySelector('img');
 if(!image.naturalWidth)image.src=figureSrc;
 modal.showModal();document.body.classList.add('lock')
};
q('#figure button').onclick=()=>modal.close();
modal.onclick=e=>{if(e.target===modal)modal.close()};
modal.onclose=()=>document.body.classList.remove('lock');
let copyTimer;
q('#copy').onclick=async()=>{
 const code=q('code'),s=q('#copy span');
 let ok=false;
 try{await navigator.clipboard.writeText(code.textContent);ok=true}
 catch{
  const range=document.createRange();range.selectNodeContents(code);getSelection().removeAllRanges();getSelection().addRange(range);
  try{ok=document.execCommand('copy')}catch{}
  if(ok)getSelection().removeAllRanges()
 }
 s.textContent=ok?'Copied':'Select & copy';clearTimeout(copyTimer);
 copyTimer=setTimeout(()=>s.textContent='Copy BibTeX',2200)
};
if(data.scenes){
 const pics=q('#poses'),labels=q('#picks'),toggle=q('#show');
 let scene,enabled=true,selection;
 const player=window.makePosePlayer();
 const colors=['#ffac6a','#71f1ec','#ffd772','#cfadff','#8dfbbb','#ff9393','#b8e8ff'];
 function overlay(show){
  enabled=show;pics.style.visibility=show?'visible':'hidden';toggle.setAttribute('aria-pressed',String(show));
  toggle.querySelector('span').textContent=show?'Hide boxes':'Show boxes'
 }
 function pick(i,notify=true){
  const o=scene.items[i];pressed('#picks button',labels.children[i]);
  q('#dims').textContent=o.size.map(n=>n.toFixed(1)).join(' × ')+' cm';
  all('#poses g').forEach((g,j)=>{
   const color=colors[j%colors.length];g.setAttribute('stroke',color);g.setAttribute('stroke-width',j===i?'3.5':'2');
   g.setAttribute('opacity',j===i?'1':'.75');
   labels.children[j].style.boxShadow='inset 0 -3px 0 '+color
  });
  selection=o;player.select(o,labels.children[i].textContent);
  if(notify)window.compareInstance(o.name,o.sample);
  overlay(true)
 }
 function load(k,index){
  scene=data.scenes[k];
  window.posePhotos.display(q('#rgb'),'scene-'+scene.sn+'.webp',([photo])=>{
    photo.alt='REAL275 scene '+scene.sn+', frame 0000';
    q('#rgb img').replaceWith(photo);player.draw()
  });
  labels.replaceChildren();pics.replaceChildren();
  const seen={};
  scene.items.forEach((o,i)=>{
   const b=document.createElement('button');const rep=scene.items.filter(a=>a.name===o.name).length>1;
   seen[o.name]=(seen[o.name]||0)+1;
   b.textContent=o.name+(rep?' '+seen[o.name]:'');b.onclick=()=>pick(i);
   labels.append(b);
   let d='';
   o.uv.forEach((v,j)=>{for(const bit of [1,2,4])if(!(j&bit))d+='M'+v.join(',')+' L'+o.uv[j+bit].join(',')});
   const g=document.createElementNS('http://www.w3.org/2000/svg','g');
   const [y,x,y2,x2]=o.box;
   g.innerHTML='<title>'+b.textContent+'</title><rect x="'+x+'" y="'+y+'" width="'+(x2-x)+'" height="'+(y2-y)+'" fill="transparent" stroke="none"/><path d="'+d+'" stroke="#090f23" opacity=".56" stroke-width="4.4" fill="none"/><path d="'+d+'" fill="none" stroke-linejoin="round" stroke-linecap="round"/>';
   g.onclick=()=>pick(i);pics.append(g);
  });
  pick(index??Math.max(0,scene.items.findIndex(o=>o.name===q('[data-object][aria-pressed=true]').dataset.object)),index===undefined);
  pressed('[data-scene]',q('[data-scene="'+k+'"]'))
 }
 q('.see').onclick=()=>window.compareInstance(selection.name,selection.sample);
 toggle.onclick=()=>overlay(!enabled);
 all('[data-scene]').forEach(b=>b.onclick=()=>load(+b.dataset.scene));
 window.showScene=ex=>load(ex.scene,ex.item);
 const mug=data.objects.Mug;
 window.showScene(mug.examples[mug.pair[0]])
}else{
 const divider=q('#divider'),wipe=q('#wipe');
 divider.oninput=()=>{wipe.style.setProperty('--split',divider.value+'%');divider.setAttribute('aria-valuetext',divider.value+' percent uniform weights')};
 function paths(p){
  let lines='';
  p.forEach(([x,y],i)=>{for(const t of [1,2,4])if(!(t&i))lines+='M'+x+','+y+'L'+p[i+t].join(',')});
  return lines
 }
 function box(p,color,gt){
  let d=paths(p);
  return '<g class="'+(gt?'truth':'prediction')+'" stroke-linejoin="round" fill="none" '+(gt?'stroke-dasharray="10 7"':'')+'><path d="'+d+'" stroke="#091018" opacity=".62" stroke-width="'+(gt?5.8:9)+'"/><path d="'+d+'" stroke="'+color+'" stroke-width="'+(gt?3.4:5.6)+'"/></g>'
 }
 function setCase(btn){
  const item=data.cases[+btn.dataset.case];pressed('[data-case]',btn);
  window.posePhotos.display(wipe,item.img,images=>{
    const [x,y,a]=item.crop;
    ['#before','#after'].forEach((s,j)=>{
      const img=images[j];
      img.alt=item.name+(j?' with calibrated weights':' with uniform weights');
      Object.assign(img.style,{width:100*item.w/a+'%',height:100*item.h/a+'%',left:-100*x/a+'%',top:-100*y/a+'%'});
      q(s+' img').replaceWith(img);
      q(s+' svg').innerHTML=box(item.boxes[j+1],j===0?'#ff613b':'#21ffdc',false)+box(item.boxes[0],'white',true)
    });
    q('#uDeg').textContent=item.r[0].toFixed(1)+'°';q('#fDeg').textContent=item.r[1].toFixed(1)+'°'
  });
  if(wipe.getAttribute('aria-busy')==='true'){
    q('#uDeg').textContent='–';q('#fDeg').textContent='–'
  }
  divider.value=50;divider.oninput()
 }
 all('[data-case]').forEach(btn=>btn.onclick=()=>setCase(btn));
 all('[data-layout]').forEach(btn=>btn.onclick=()=>{
  pressed('[data-layout]',btn);wipe.classList.toggle('overlay',btn.dataset.layout==='wipe');
  divider.value=50;divider.oninput()
 });
 q('.gt').onclick=()=>q('.gt').setAttribute('aria-pressed',String(!wipe.classList.toggle('noGT')));
 setCase(q('[data-case]'));
 const plot=q('#plot'),colors=['#007872','#da5d27','#6952ba'],names=['Full calibration','No learned correction','Uniform weights'];
 const x=i=>78+110*i,y=t=>260-t*2.89;
 function change(idx){
  const values=data.bins[idx];
  q('#readout').innerHTML=names.map((name,i)=>'<div><i style="background:'+colors[i]+';border-radius:'+(i===0?'100%':0)+';transform:rotate('+(i===2?45:0)+'deg)"></i>'+name+'<b>'+values[i+1].toFixed(2)+'%</b></div>').join('');
  pressed('#plot button',plot.children[idx+1])
 }
 let svg='<svg viewBox="0 0 578 310" role="img" aria-label="Category-balanced success percentage by median NOCS error">';
 for(let n=0;n<=80;n+=20)svg+='<text x="45" y="'+(y(n)+5)+'" text-anchor="end" fill="#465163" font-size="18">'+n+'</text><path d="M53 '+y(n)+'h515" stroke="#cdd2db"/>';
 data.bins.forEach((d,j)=>{svg+='<text x="'+x(j)+'" y="294" font-size="18" fill="#354154" text-anchor="middle">'+d[0].toFixed(3)+'</text>'});
 colors.forEach((c,i)=>{
  svg+='<polyline points="'+data.bins.map((d,j)=>x(j)+','+y(d[i+1])).join(' ')+'" fill="none" stroke-width="3.5" stroke="'+c+'" stroke-dasharray="'+['none','8 5','3 4'][i]+'"/>';
  data.bins.forEach((d,j)=>{
   let X=x(j),Y=y(d[i+1]);
   svg+='<g transform="translate('+X+' '+Y+')" fill="'+c+'" stroke="white" stroke-width="1.2">'+['<circle r="8"/>','<rect x="-5" y="-5" width="10" height="10"/>','<rect x="-4" y="-4" width="8" height="8" transform="rotate(45)"/>'][i]+'</g>'
  })
 });
 plot.innerHTML=svg+'</svg>';
 data.bins.forEach((d,i)=>{
  const b=document.createElement('button');b.setAttribute('aria-label','Median NOCS error '+d[0].toFixed(3));b.style.left=(x(i)-37)/578*100+'%';b.style.width=74/578*100+'%';b.onclick=()=>change(i);plot.append(b)
 });
 change(2)
}
})();
