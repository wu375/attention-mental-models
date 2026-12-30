import assert from 'node:assert/strict';
import {compute,makeWeights,variant} from '../js/model.js';
const near=(a,b)=>assert(Math.abs(a-b)<1e-9,`${a} != ${b}`);
const dot=(a,b)=>a.reduce((sum,x,i)=>sum+x*b[i],0);
let count=0;
for(const kind of ['mamba2','gdn'])for(const words of [['the'],['the','cat'],'the cat sat on the mat'.split(' '),'one two three four five six seven eight nine ten'.split(' ')]){
 const spec=variant(kind),steps=compute(words,spec,makeWeights(spec));
 for(const [t,s] of steps.entries()){
  assert(s.a>0&&s.a<1);
  if(kind==='mamba2')near(s.a,Math.exp(-.6*s.dt));
  if(kind==='gdn'){
   near(dot(s.k,s.k),1);
   s.pred.forEach((v,i)=>near(v,dot(s.Sd[i],s.k)));
   s.predAfter.forEach((v,i)=>near(v,s.pred[i]+s.beta*s.err[i]));
   near(s.lossAfter,(1-s.beta)**2*s.loss);
   // Independent paper Eq. 8: alpha*S_old*(I-beta*k*k^T) + beta*v*k^T.
   s.S.forEach((row,i)=>row.forEach((v,j)=>near(v,s.a*s.S0[i][j]-s.a*s.beta*dot(s.S0[i],s.k)*s.k[j]+s.beta*s.v[i]*s.k[j])));
   // Another key is affected according to its dot product with the write key.
   const other=[.2,-.4,.1,.3,-.2,.7];
   s.S.forEach((row,i)=>near(dot(row,other)-dot(s.Sd[i],other),s.beta*s.err[i]*dot(s.k,other)));
  }else{
   // Expanded recurrence: past writes, each weighted by every intervening retention factor.
   s.S.forEach((row,i)=>row.forEach((v,j)=>near(v,steps.slice(0,t+1).reduce((sum,old,u)=>sum+old.dt*old.v[i]*old.k[j]*steps.slice(u+1,t+1).reduce((a,x)=>a*x.a,1),0))));
  }
  s.S.forEach((row,i)=>row.forEach((v,j)=>{near(s.Sd[i][j],s.a*s.S0[i][j]);near(v,s.Sd[i][j]+s.dS[i][j]);}));
  s.o.forEach((v,i)=>near(v,dot(s.S[i],s.q)));
  count++;
 }
}
console.log(`${count} token states verified against expanded Mamba recurrence and Gated DeltaNet paper Eq. 8; unit-key gap contraction and cross-key effects verified.`);
