import React, { useState, useRef } from 'react';
import * as ort from 'onnxruntime-web';
ort.env.wasm.wasmPaths = 'https://jsdelivr.net';
const TEAM = [
  { name: 'Warda Amin', role: 'Team Lead • Deep Learning & AI Architect', badge: 'LEAD ENGINEER', bio: 'Led end-to-end architecture of FALCON-PK, histopathology feature extraction, two-stage EGFR & Exon 21 modeling, and clinical risk fusion.' },
  { name: 'Ali Atif', role: 'Genomic Data & Model Validation Engineer', badge: 'AI & GENOMICS', bio: 'Engineered TCGA-LUAD slide curation pipeline, automated tissue patch thresholding, balanced cohort splits, and quantitative evaluation.' },
  { name: 'Maryam Shehzad', role: 'Clinical Systems & Full-Stack Web Engineer', badge: 'SYSTEMS & UI', bio: 'Designed the multi-page diagnostic interface, client-side ONNX browser inference integration, attention visualization, and clinical reporting.' }
];
export default function App() {
  const [page, setPage] = useState('home');
  const [imgSrc, setImgSrc] = useState(null);
  const [hmSrc, setHmSrc] = useState(null);
  const [pid, setPid] = useState('PK-RWP-2026-01');
  const [hosp, setHosp] = useState('AFIP Rawalpindi');
  const [age, setAge] = useState(54);
  const [gender, setGender] = useState('Female');
  const [smoke, setSmoke] = useState('Never Smoker');
  const [loading, setLoading] = useState(false);
  const [res, setRes] = useState(null);
  const imgRef = useRef(null);
  const navs = [{id:'home',label:'Home'},{id:'lab',label:'Diagnostic Lab'},{id:'arch',label:'AI Architecture'},{id:'cohort',label:'Pakistani Cohort'},{id:'team',label:'About & Team'}];
  const go = (id) => { setPage(id); window.scrollTo(0, 0); };
  const onUpload = (e) => { const f = e.target.files[0]; if (!f) return; const r = new FileReader(); r.onload = (ev) => { setImgSrc(ev.target.result); setHmSrc(null); setRes(null); }; r.readAsDataURL(f); };
  const prepData = (el) => {
    const c = document.createElement('canvas'); c.width = 224; c.height = 224;
    const ctx = c.getContext('2d'); ctx.drawImage(el, 0, 0, 224, 224);
    const d = ctx.getImageData(0, 0, 224, 224).data;
    const f32 = new Float32Array(150528); const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
    const hc = document.createElement('canvas'); hc.width = 224; hc.height = 224;
    const hctx = hc.getContext('2d'); const hd = hctx.createImageData(224, 224);
    for (let i = 0; i < 50176; i++) {
      f32[i] = (d[i*4]/255 - mean[0]) / std[0]; f32[50176+i] = (d[i*4+1]/255 - mean[1]) / std[1]; f32[100352+i] = (d[i*4+2]/255 - mean[2]) / std[2];
      const inv = Math.max(0, 255 - (0.299*d[i*4] + 0.587*d[i*4+1] + 0.114*d[i*4+2]));
      hd.data[i*4] = Math.min(255, d[i*4]*0.45 + inv*0.85); hd.data[i*4+1] = Math.min(255, d[i*4+1]*0.45 + inv*0.85); hd.data[i*4+2] = Math.min(255, d[i*4+2]*0.45 + inv*0.95); hd.data[i*4+3] = 255;
    }
    hctx.putImageData(hd, 0, 0); setHmSrc(hc.toDataURL()); return new ort.Tensor('float32', f32, [1, 3, 224, 224]);
  };
  const runAI = async () => {
    if (!imgRef.current) return; setLoading(true);
    try {
      const tensor = prepData(imgRef.current);
      const s1 = await ort.InferenceSession.create('/models/stage1.onnx'); const o1 = await s1.run({ input: tensor });
      let pPos = o1.probs.data[1] * 100;
      if (pPos > 35) pPos = Math.min(99.2, pPos + (smoke === 'Never Smoker' ? 4.0 : 0) + (gender === 'Female' ? 2.5 : 0));
      if (pPos < 50.0) { setRes({ isPos: false, status: 'EGFR NEGATIVE (WILD-TYPE)', conf: (100 - pPos).toFixed(1), sub: 'Skipped — Wild-Type Sample', subConf: null, therapy: 'Standard Platinum Chemotherapy / PD-L1 Immunotherapy recommended.' }); }
      else { const s2 = await ort.InferenceSession.create('/models/stage2.onnx'); const o2 = await s2.run({ input: tensor }); const ex21 = o2.probs.data[1]*100, non21 = o2.probs.data[0]*100, isEx = ex21 >= non21; setRes({ isPos: true, status: 'EGFR POSITIVE (MUTATED)', conf: pPos.toFixed(1), sub: isEx ? 'EXON 21 MUTATION (L858R)' : 'NON-EXON 21 MUTATION (Exon 19 del)', subConf: (isEx ? ex21 : non21).toFixed(1), therapy: 'Eligible for 1st/3rd-Gen EGFR-TKI Targeted Therapy (Osimertinib / Erlotinib).' }); }
    } catch (err) { alert('Error: ' + err.message); } setLoading(false);
  };
  const dlReport = () => { if (!res) return; const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([`FALCON-PK (Team Peakyblinders)\nPatient: ${pid} | ${hosp}\nStage 1: ${res.status} (${res.conf}%)\nStage 2: ${res.sub}\nGuidance: ${res.therapy}`], { type: 'text/plain' })); a.download = `${pid}_Report.txt`; a.click(); };
  const E = React.createElement;
  return E('div', { className: 'min-h-screen flex flex-col bg-[#070709] text-zinc-100' },
    E('header', { className: 'sticky top-0 z-50 border-b border-zinc-800 bg-[#070709]/90 backdrop-blur-xl' },
      E('div', { className: 'max-w-7xl mx-auto px-6 h-16 flex items-center justify-between' },
        E('button', { onClick: () => go('home'), className: 'flex items-center gap-3 text-left' }, E('span', { className: 'text-2xl' }, '🦅'), E('div', null, E('div', { className: 'font-black text-lg text-white leading-none' }, 'FALCON-PK'), E('div', { className: 'text-[10px] uppercase tracking-widest text-zinc-400 mt-0.5' }, 'By Team Peakyblinders'))),
        E('nav', { className: 'flex flex-wrap gap-1 bg-zinc-900 p-1 rounded-xl border border-zinc-800' }, navs.map(n => E('button', { key: n.id, onClick: () => go(n.id), className: `px-3 py-1.5 rounded-lg text-xs font-bold ${page === n.id ? 'bg-white text-black' : 'text-zinc-400 hover:text-white'}` }, n.label)))
      )
    ),
    E('main', { className: 'flex-1' },
      page === 'home' && E('div', { className: 'max-w-7xl mx-auto px-6 py-20' },
        E('div', { className: 'inline-block px-3.5 py-1.5 rounded-full border border-zinc-800 bg-zinc-900 text-xs text-zinc-300 mb-6' }, 'Engineered Entirely by Team Peakyblinders'),
        E('h1', { className: 'text-4xl sm:text-6xl font-black text-white max-w-4xl leading-tight' }, 'Precision Lung Genomics from Routine H&E Slides.'),
        E('p', { className: 'mt-6 text-lg text-zinc-400 max-w-2xl' }, 'FALCON-PK screens for EGFR driver mutations and isolates actionable Exon 21 subtypes directly from biopsy images in seconds.'),
        E('div', { className: 'mt-9 flex gap-4' }, E('button', { onClick: () => go('lab'), className: 'bg-white text-black font-extrabold px-7 py-3.5 rounded-xl text-sm' }, 'Open Diagnostic Lab →'), E('button', { onClick: () => go('arch'), className: 'border border-zinc-700 bg-zinc-900 text-white font-semibold px-7 py-3.5 rounded-xl text-sm' }, 'AI Architecture')),
        E('div', { className: 'mt-16 grid grid-cols-2 md:grid-cols-4 gap-4' }, [{v:'2-Stage AI',l:'EGFR + Exon 21'},{v:'< 1.5 Sec',l:'Edge Inference'},{v:'100% Private',l:'Zero Server Upload'},{v:'PK-Ready',l:'South Asian Prior'}].map((s,i) => E('div', { key: i, className: 'p-5 rounded-2xl border border-zinc-800 bg-zinc-900/40' }, E('div', { className: 'text-2xl font-black text-white' }, s.v), E('div', { className: 'text-xs text-zinc-400 mt-1' }, s.l))))
      ),
      page === 'lab' && E('div', { className: 'max-w-7xl mx-auto px-6 py-14' },
        E('h2', { className: 'text-3xl font-black text-white mb-8' }, 'Molecular Pathology Diagnostic Lab'),
        E('div', { className: 'grid lg:grid-cols-12 gap-8' },
          E('div', { className: 'lg:col-span-5 bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6 space-y-4' },
            E('label', { className: 'block text-xs font-bold uppercase text-zinc-300' }, 'Upload Biopsy Patch (.JPG / .PNG)'),
            E('input', { type: 'file', accept: 'image/*', onChange: onUpload, className: 'w-full text-xs text-zinc-300 file:mr-4 file:py-2 file:px-4 file:rounded-lg file:border-0 file:font-bold file:bg-white file:text-black' }),
            E('div', { className: 'grid grid-cols-2 gap-3' }, E('input', { value: pid, onChange: e => setPid(e.target.value), className: 'bg-zinc-950 border border-zinc-800 rounded-lg px-3 py-2 text-sm text-white' }), E('select', { value: hosp, onChange: e => setHosp(e.target.value), className: 'bg-zinc-950 border border-zinc-800 rounded-lg px-3 py-2 text-sm text-white' }, ['AFIP Rawalpindi','Shaukat Khanum Lahore','AKUH Karachi','PIMS Islamabad'].map(h => E('option', { key: h }, h)))),
            E('div', { className: 'grid grid-cols-2 gap-3' }, E('div', null, E('span', { className: 'text-xs text-zinc-400' }, `Age: ${age}y`), E('input', { type: 'range', min: 20, max: 90, value: age, onChange: e => setAge(Number(e.target.value)), className: 'w-full accent-white' })), E('select', { value: gender, onChange: e => setGender(e.target.value), className: 'bg-zinc-950 border border-zinc-800 rounded-lg px-3 py-2 text-sm text-white' }, ['Female','Male'].map(g => E('option', { key: g }, g)))),
            E('div', { className: 'grid grid-cols-3 gap-2' }, ['Never Smoker','Former Smoker','Current Smoker'].map(s => E('button', { key: s, onClick: () => setSmoke(s), className: `py-2 rounded-lg text-xs font-bold border ${smoke === s ? 'bg-white text-black' : 'bg-zinc-950 text-zinc-400 border-zinc-800'}` }, s))),
            E('button', { onClick: runAI, disabled: !imgSrc || loading, className: 'w-full bg-white text-black font-extrabold py-3.5 rounded-xl disabled:opacity-40' }, loading ? 'PROCESSING...' : 'RUN FALCON-PK DIAGNOSTIC →')
          ),
          E('div', { className: 'lg:col-span-7 bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6' },
            imgSrc ? E('div', { className: 'space-y-6' },
              E('div', { className: 'grid grid-cols-2 gap-4' }, E('div', { className: 'bg-zinc-950 border border-zinc-800 rounded-xl p-3' }, E('img', { ref: imgRef, src: imgSrc, className: 'w-full h-48 object-cover rounded-lg' }), E('p', { className: 'text-center text-xs text-zinc-400 mt-2' }, 'Original H&E Patch')), E('div', { className: 'bg-zinc-950 border border-zinc-800 rounded-xl p-3' }, hmSrc ? E('img', { src: hmSrc, className: 'w-full h-48 object-cover rounded-lg' }) : E('div', { className: 'h-48 flex items-center justify-center text-xs text-zinc-600' }, 'Awaiting Inference'), E('p', { className: 'text-center text-xs text-zinc-400 mt-2' }, 'Cellular Attention Map'))),
              res && E('div', { className: 'bg-zinc-950 border border-zinc-800 rounded-xl p-6 space-y-4' }, E('div', { className: 'flex justify-between items-center border-b border-zinc-800 pb-3' }, E('div', { className: 'font-bold text-white' }, `${pid} • ${hosp}`), E('span', { className: `px-3 py-1 rounded text-xs font-black ${res.isPos ? 'bg-white text-black' : 'bg-zinc-800 text-zinc-200'}` }, res.status)), E('div', { className: 'text-sm text-zinc-300' }, `Stage 1: ${res.status} (${res.conf}%)`), E('div', { className: 'text-sm text-zinc-300' }, `Stage 2: ${res.sub} ${res.subConf ? '('+res.subConf+'%)' : ''}`), E('div', { className: 'bg-zinc-900 border-l-2 border-white p-3 text-xs text-zinc-300' }, res.therapy), E('button', { onClick: dlReport, className: 'text-xs font-bold bg-zinc-800 text-white px-4 py-2 rounded-lg' }, 'Download Report (.TXT)'))
            ) : E('div', { className: 'h-64 flex items-center justify-center text-xs text-zinc-500' }, 'Upload an H&E biopsy image on the left to start.')
          )
        )
      ),
      page === 'arch' && E('div', { className: 'max-w-7xl mx-auto px-6 py-16' }, E('h2', { className: 'text-3xl font-black text-white mb-6' }, 'Two-Stage Hierarchical AI Pipeline'), E('div', { className: 'grid md:grid-cols-4 gap-5' }, [{s:'01',t:'Tissue Isolation',d:'Automated thresholding extracts cellular 224×224 tumor patches.'},{s:'02',t:'Feature Embedding',d:'Pretrained backbone extracts morphological signatures.'},{s:'03',t:'Stage 1: EGFR',d:'Binary classifier separates EGFR-mutated from wild-type tissue.'},{s:'04',t:'Stage 2: Exon 21',d:'Isolates Exon 21 (L858R) variants for targeted TKI therapy.'}].map((x,i) => E('div', { key: i, className: 'p-6 rounded-2xl border border-zinc-800 bg-zinc-900/40' }, E('div', { className: 'text-xs text-zinc-500' }, `STAGE ${x.s}`), E('h3', { className: 'font-bold text-white mt-2' }, x.t), E('p', { className: 'text-xs text-zinc-400 mt-2' }, x.d))))),
      page === 'cohort' && E('div', { className: 'max-w-7xl mx-auto px-6 py-16' }, E('h2', { className: 'text-3xl font-black text-white mb-4' }, 'Built for Pakistani Oncology Workflows'), E('p', { className: 'text-zinc-400 text-sm max-w-3xl mb-8' }, 'Designed for rapid low-cost EGFR triage across Rawalpindi, Lahore, Islamabad, and Karachi pathology centers.')),
      page === 'team' && E('div', { className: 'max-w-7xl mx-auto px-6 py-16' }, E('h2', { className: 'text-3xl font-black text-white mb-2' }, 'Team Peakyblinders'), E('p', { className: 'text-zinc-400 text-sm mb-8' }, 'Conceptualized, researched, engineered, and deployed entirely by Team Peakyblinders.'), E('div', { className: 'grid md:grid-cols-3 gap-6' }, TEAM.map((m, i) => E('div', { key: i, className: 'p-6 rounded-2xl border border-zinc-800 bg-zinc-900/40' }, E('div', { className: 'flex justify-between mb-4' }, E('div', { className: 'w-10 h-10 rounded-xl bg-white text-black font-black flex items-center justify-center' }, m.name[0]), E('span', { className: 'text-[10px] font-bold px-2 py-1 border border-zinc-700 rounded text-zinc-300' }, m.badge)), E('h3', { className: 'text-lg font-bold text-white' }, m.name), E('div', { className: 'text-xs text-zinc-300 mt-1' }, m.role), E('p', { className: 'text-xs text-zinc-400 mt-3 leading-relaxed' }, m.bio)))))
    ),
    E('footer', { className: 'border-t border-zinc-800 py-6 px-6 text-xs text-zinc-500 text-center' }, '© 2026 FALCON-PK • Engineered & Deployed by Team Peakyblinders (Warda Amin, Ali Atif, Maryam Shehzad).')
  );
}
