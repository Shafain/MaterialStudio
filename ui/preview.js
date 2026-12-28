// CPU material inspector. Uses the same estimates and controls as the Cycles job.
const preview=(()=>{
const q=s=>document.getElementById('sx-'+s), canvas=q('sphere'), g=canvas.getContext('2d')
const src=q('src'), n=src.width, W=canvas.width,H=canvas.height
const makeCanvas=(w,h)=>{const c=document.createElement('canvas');c.width=w;c.height=h;return c}
const clamp=(x,l=0,h=1)=>Math.min(h,Math.max(l,x))
const shapes=[]
function layout(id){
 if(shapes[id])return shapes[id]
 const result=[],A=.69,B=.39,sa=Math.sin(A),ca=Math.cos(A),sb=Math.sin(B),cb=Math.cos(B)
 for(let py=0;py<H;py++)for(let px=0;px<W;px++){
  const x=(px-W/2)/219,y=(H/2-10-py)/219
  let a=x,b=y,d=0,u=0,v=0,edge=1
  if(id===0){
   if(x*x+y*y>=1)continue
   d=Math.sqrt(1-x*x-y*y);u=.5+Math.atan2(x,d)/Math.PI;v=.5-Math.asin(y)/Math.PI;edge=clamp(d*11)
  }else if(id===1){
   if(Math.max(Math.abs(x),Math.abs(y))>.96)continue
   u=.5+x/1.92;v=.5-y/1.92;d=1;a=0;b=0
  }else{
   const p=[x*ca+y*sa*sb,y*cb,x*sa-y*ca*sb],r=[-sa*cb,sb,ca*cb]
   let side=-1,z=20
   for(let i=0;i<3;i++){let tt=(Math.sign(r[i])*.68-p[i])/r[i];if(tt<z){z=tt;side=i}}
   const m=p.map((val,k)=>val+z*r[k])
   if(m.some(val=>Math.abs(val)>.68001))continue
   const e=m.map(val=>Math.sign(val)*Math.max(0,Math.abs(val)-.649)),dist=Math.hypot(...e)
   e.forEach((v,k)=>e[k]=v/dist)
   a=e[0]*ca+e[2]*sa;b=e[0]*sa*sb+e[1]*cb-e[2]*ca*sb;d=Math.max(0,-e[0]*sa*cb+e[1]*sb+e[2]*ca*cb)
   u=.5+(side===0?m[2]:m[0])/1.36;v=.5-(side===1?m[2]:m[1])/1.36
  }
  result.push((py*W+px)*4,a,b,d,Math.floor(clamp(v,0,.99999)*n)*n+Math.floor(clamp(u,0,.99999)*n),edge)
 }
 return shapes[id]=new Float32Array(result)
}
const work=makeCanvas(W,H),wg=work.getContext('2d'),rgba=wg.createImageData(W,H)

let pix,base,dx,dy,hx,hy,height,rawR,rawM,mask,means,ready=false,v,p
const flat=makeCanvas(n,n), planes=['basecolor','normal','roughness','metalness','height']
async function decode(url){
 const image=new Image(); image.src=url;await image.decode()
 const can=makeCanvas(n,n),ctx=can.getContext('2d')
 ctx.drawImage(image,0,0,n,n)
 return ctx.getImageData(0,0,n,n)
}
async function load(payload){
 // Decode the complete set first. Swap all canvases in one paint.
 const available=!!payload.maps.normal
 const [tex,input,opacity]=await Promise.all([
  decode(payload.source),
  available?Promise.all(planes.map(name=>decode(payload.maps[name]))):[],
  payload.mask?decode(payload.mask):null
 ])
 src.getContext('2d').putImageData(tex,0,0);pix=tex.data;ready=available
 base=ready?input[0].data:pix
 means=payload.means||[.5,0]
 mask=opacity?.data||null
 dx=new Float32Array(n*n);dy=new Float32Array(n*n)
 hx=new Float32Array(n*n);hy=new Float32Array(n*n)
 height=new Float32Array(n*n); rawR=new Float32Array(n*n);rawM=new Float32Array(n*n)
 for(let k=0;k<n*n;k++){
  const off=4*k
  if(ready){
   dx[k]=input[1].data[off]/127.5-1;dy[k]=input[1].data[off+1]/127.5-1
   height[k]=input[4].data[off]/255;rawR[k]=input[2].data[off]/255;rawM[k]=input[3].data[off]/255
  }else{
   height[k]=(.28*pix[off]+.6*pix[off+1]+.12*pix[off+2])/255
   rawR[k]=.5+(.4-height[k])*.2
  }
 }
 for(let y=0;y<n;y++)for(let x=0;x<n;x++){
  let k=y*n+x;hx[k]=height[k-(x?1:0)]-height[k+(x<n-1?1:0)];hy[k]=height[k+(y<n-1?n:0)]-height[k-(y?n:0)]
  if(!ready){dx[k]=hx[k]*.64;dy[k]=hy[k]*.64}
 }
}
function roughAt(k){return p.rough==='detail'?clamp(v[0]+rawR[k]-means[0]):v[0]}
function metalAt(k){
 if(p.metal==='mask')return clamp(v[1]+rawM[k]-means[1])
 if(p.metal==='custom'&&mask)return rawM[k]+mask[k*4]/255*(v[1]-rawM[k])
 return v[1]
}
function drawMap(c,idx){
 const ctx=c.getContext('2d'),data=ctx.createImageData(c.width,c.height)
 for(let j=0;j<c.height;j++)for(let i=0;i<c.width;i++){
  const k=Math.floor(j*n/c.height)*n+Math.floor(i*n/c.width),o=(j*c.width+i)*4
  if(idx===0){for(let a=0;a<3;a++)data.data[o+a]=base[k*4+a]*Math.sqrt(v[3])}
  else if(idx===1){
   const nx=dx[k]*v[2],ny=dy[k]*v[2],nz=Math.sqrt(Math.max(.0001,1-dx[k]*dx[k]-dy[k]*dy[k])),scale=127.5/Math.hypot(nx,ny,nz)
   data.data[o]=127.5+scale*nx;data.data[o+1]=127.5+scale*ny;data.data[o+2]=127.5+scale*nz
  }else{
   const mono=idx===2?roughAt(k):idx===3?metalAt(k):height[k]
   data.data[o]=data.data[o+1]=data.data[o+2]=255*mono
  }
  data.data[o+3]=255
 }
 ctx.putImageData(data,0,0)
}
function draw(project,values,map,frames,split=.5){
 if(!pix)return
 p=project;v=values
 const {shape,angle,view}=p
 frames.forEach((c,i)=>drawMap(c,i))
 g.clearRect(0,0,W,H)
 if(map>=0){
  drawMap(flat,map);g.drawImage(flat,(W-H+30)/2,15,H-30,H-30)
  return
 }
 const [rough,metal,str,brightness,depth,coat,cr]=v
 const shade=rgba.data;shade.fill(0)
 const rad=angle*Math.PI/180,Lx=Math.sin(rad),Lz=Math.cos(rad),cut=view==='original'?W:view==='split'?clamp(.5+(split-.5)*Math.max(1,canvas.clientWidth*H/(Math.max(1,canvas.clientHeight)*W)))*W:0
 const geom=layout(shape),pix4=[0,0,0]
 for(let i=0;i<geom.length;i+=6){
  const o=geom[i],k=geom[i+4],edited=(o/4)%W>=cut,r=edited?clamp(roughAt(k),.025,1):.65
  const m=edited?metalAt(k):0,s=edited?str:0,c=edited?coat:0
  let a=geom[i+1]+dx[k]*s,b=geom[i+2]+dy[k]*s,d=geom[i+3]
  if(edited){ a+=hx[k]*depth; b+=hy[k]*depth }
  const norm=1/Math.sqrt(a*a+b*b+d*d+.000001)
  a*=norm;b*=norm;d*=norm
  const rx=2*a*d,ry=2*b*d,rz=2*d*d-1
  const lx=rx*Lz-rz*Lx,lz=rx*Lx+rz*Lz
  const nl=clamp(.84*(a*Lx+d*Lz)+b*.54)
  const diffuse=Math.sqrt(Math.max(.01,(.16+.24*b+.24*d+.69*nl+.055*shape)*(edited?brightness:1)+.085))
  const fres=(1-d)**3,soft=r*r
  const lpx=lx*.966+(ry-.52)*.258, lpy=-lx*.258+(ry-.52)*.966
  const lamp=Math.max(Math.abs(lpx)-.37,Math.abs(lpy)-.215)
  const wide=clamp(.6-lamp/(.044+soft*1.75))*clamp(lz*4)
  const sweep=clamp(.5-Math.max(Math.abs(lx-.735)-.053,Math.abs(ry-.06)-.49)/(.036+soft*.95))*clamp(lz*4)
  const hotspot=clamp(.51-lamp/(.012+cr*cr*2.3))*clamp(lz*4)
  const roll=Math.max(0,lz*.83+ry*.557)
  const gloss=(.31*wide+.23*sweep)*(1-r)**2+.47*c*hotspot*(1-cr)+.56*Math.pow(roll,6/(.012+soft))*(1-r*.72)
  const rim=Math.pow(Math.max(0,-rx*.78+ry*.28-rz*.553),10/(.8+r))*.43
  const spec=gloss+.29*fres+.195*Math.pow(Math.max(0,rx*.65+ry*.49-rz*.58),6)+rim
  const env=.65+.52*ry+.27*Math.sin(ry*7)+.3*rz+.49*wide
  for(let k2=0;k2<3;k2++){
    const color=(edited?base:pix)[4*k+k2]
    const lighting=diffuse*(1-.85*m)+env*m
    const reflect=spec*((1-m)*245+m*(color*1.28+26))*(1+.17*(k2-1)*(rim+fres))
    const value=lighting*color+reflect
    shade[o+k2]=value>195?195+60*(1-Math.exp((195-value)/60)):value
  }
  shade[o+3]=geom[i+5]*255
 }
 wg.putImageData(rgba,0,0)
 g.save();g.translate(W/2,shape===2?H-16:H-38);g.scale(1,.122)
 const sh=g.createRadialGradient(0,0,5,0,0,249);sh.addColorStop(0,'#030408eb');sh.addColorStop(1,'#02030700')
 g.fillStyle=sh;g.fillRect(-250,-250,500,500);g.restore();g.drawImage(work,0,0)
 if(view==='split'){
  // The draggable divider is an accessible range control above both preview modes.
  g.font='500 21px Segoe UI,sans-serif';g.fillStyle='#eef2f8';g.textAlign='center';g.fillText('Original',98,45);g.fillText('Edited',W-98,45)
 }
}

return {load,draw}
})()
