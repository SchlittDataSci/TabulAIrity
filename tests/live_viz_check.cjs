// DOM/event integration, independent of D3 layout and browser rendering.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const { JSDOM } = require('jsdom');
const html = fs.readFileSync(process.argv[2], 'utf8');
const dom = new JSDOM(html, {runScripts:'outside-only', pretendToBeVisual:true, url:'http://localhost/'});
const w=dom.window, errors=[];
w.console.log=()=>{};
w.console.error=(...messages)=>errors.push(messages.join(' '));
w.EventSource=class {close(){}};
w.addEventListener('error',event=>errors.push(event.message));
const script=[...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)]
  .map(match=>match[1]).find(source=>source.includes('function handleEvent'));
w.eval(script + `\nwindow.check={handleEvent,signalActivity,advanceActivityPulse,constrainViewport,palette,colorForNode,snapshot:()=>({nodes,edges,chatnets}),render:()=>renderGraph(true)};`);
const send=(type,payload,seq)=>w.check.handleEvent({type,payload,seq});
const definition=(id,shape,labels)=>({chatnet_id:id,title:'Workflow '+id,shape_fingerprint:shape,
  nodes:labels.map(label=>({id:label,label,prompt:'recall: value',fx:label==='batch'?'expandIterable':'pass'})),
  edges:labels.slice(1).map((label,i)=>({id:'edge'+i,canonical:'Start-'+label,source:'Start',target:label,label:'null'}))});
const pause=()=>new Promise(resolve=>w.setTimeout(resolve,10));
(async()=>{
 try{
  const transform=(x,y,k)=>({x,y,k,translate(dx,dy){return transform(this.x+dx*this.k,this.y+dy*this.k,this.k);}});
  const viewport=[[0,0],[800,600]],bounds=[[0,0],[100,100]];
  for(const k of [.15,1,4]){
    // A small graph must move with a background drag, not snap to its center.
    const t=transform(80,50,k);
    const moved=w.check.constrainViewport(t,viewport,bounds);
    assert.equal(moved.x,80); assert.equal(moved.y,50); assert.equal(moved.k,k);
    for(const direction of [-1,1]){
      const limited=w.check.constrainViewport(transform(direction*100000,direction*100000,k),viewport,bounds);
      assert.ok(limited.x+bounds[1][0]*k>0 && limited.x+bounds[0][0]*k<800,'extreme pan leaves graph visible horizontally');
      assert.ok(limited.y+bounds[1][1]*k>0 && limited.y+bounds[0][1]*k<600,'extreme pan leaves graph visible vertically');
      assert.equal(limited.k,k,'panning does not change wheel zoom scale');
    }
  }
  const actionColors=['#f5c842','#ff8c42','#ff4d4d','#2ecc71','#3a7bd5'];
  assert.ok(w.check.palette.every(color=>!actionColors.includes(color)));
  assert.equal(w.check.colorForNode({state:'idle',chatnet_id:'missing'}),'#a78bfa');
  assert.equal(w.check.colorForNode({state:'processing'}),'#ff8c42');
  send('graph_link',{parent_chatnet_id:2,parent_node_id:'batch',child_chatnet_id:3,child_node_id:'Start'});
  send('graph_load',definition(1,'unused',['Start','location']));
  send('graph_load',definition(2,'root',['Start','batch','compounding_factors']));
  send('graph_load',definition(3,'child',['Start','country']));
  assert.equal(w.check.snapshot().nodes.length,0,'construction-only wrappers stay off canvas');
  send('node_queued',{chatnet_id:2,node_id:'Start',run_id:'root'});
  await pause();
  let state=w.check.snapshot();
  assert.equal(state.nodes.length,5);
  assert.equal(state.edges.filter(e=>e.relation).length,1,'early nested links survive missing definitions');
  assert.equal(state.chatnets.has('1'),false);
  for(const run of ['a','b']){
    send('node_queued',{chatnet_id:3,node_id:'country',run_id:run});
    send('node_start',{chatnet_id:3,node_id:'country',run_id:run});
  }
  send('node_complete',{chatnet_id:3,node_id:'country',run_id:'a'},41);
  send('node_complete',{chatnet_id:3,node_id:'country',run_id:'a'},41);
  await pause();
  let country=state.nodes.find(n=>n.label==='country');
  assert.equal(country.state,'processing');
  assert.equal(country.activeCount,1);
  assert.equal(country.completedCount,1,'replay does not count a completion twice');
  assert.equal(country.pulsePending,1,'completion signals activity while other calls remain active');
  const busy={},quiet={};
  w.check.signalActivity(quiet,'node_complete');
  for(let tick=0;tick<100;tick++){
    if(tick%10===0)w.check.signalActivity(busy,'node_complete');
    w.check.advanceActivityPulse(busy,100000+tick*10);
    w.check.advanceActivityPulse(quiet,100000+tick*10);
  }
  assert.equal(busy.pulsesShown,10);
  assert.equal(quiet.pulsesShown,1,'ten completions produce ten times the activity pulses');
  assert.equal(country.state,'processing','pulses do not wait for every overlapping call to finish');
  const pulseCount=country.pulsePending;
  w.check.handleEvent({type:'node_complete',replay:true,payload:{chatnet_id:3,node_id:'country',run_id:'historical'}});
  assert.equal(country.pulsePending,pulseCount,'historical activity restores state without stale flashes');
  send('node_snapshot',{chatnet_id:3,node_id:'country',active:['b'],queued:[],completed:1500,failed:0});
  assert.equal(country.completedCount,1500);
  send('graph_load',definition(4,'child',['Start','country']));
  send('node_queued',{chatnet_id:4,node_id:'country',run_id:'c'});
  send('node_start',{chatnet_id:4,node_id:'country',run_id:'c'});
  await pause();
  assert.equal(w.check.snapshot().nodes.length,5,'prompt variants share visible nodes');
  assert.equal(country.activeCount,2,'alias origins retain independent active counts');
  const merged=definition(5,'composite',['Start','batch','compounding_factors','summary']);
  merged.merged_from=[2];
  send('graph_load',merged);
  send('node_queued',{chatnet_id:5,node_id:'Start',run_id:'merged'});
  send('graph_link',{parent_chatnet_id:5,parent_node_id:'batch',child_chatnet_id:3,child_node_id:'Start'});
  await pause();
  state=w.check.snapshot();
  assert.equal(state.chatnets.has('2'),false);
  assert.equal(state.chatnets.has('5'),true);
  assert.equal(state.nodes.length,6);
  assert.equal(state.edges.filter(e=>e.relation).length,1);
  w.check.render();
  assert.ok(w.document.getElementById('fallbackList').textContent.includes('6 nodes'));
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({status:'passed',environment:'jsdom event integration; no visual browser QA',
    checks:['hide unexecuted wrappers','retain out-of-order nested links','deduplicate graph variants',
      'aggregate overlapping node runs','deduplicate replayed events','restore historical counters',
      'replace merged sources and reconnect child links','render fallback topology',
      'completion flashes during overlapping runs','ten-to-one activity pulse frequency',
      'free pan for small graphs at all zoom scales','extreme pan retains graph visibility',
      'purple lavender pink base palette with unchanged activity colors']}));
 } finally {dom.window.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
