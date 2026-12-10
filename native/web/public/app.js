// ---------------------------------------------------------------------------
// CNNbuddy native web UI — vanilla JS, no framework, no build step.
// Talks to the C++ engine through POST /api/engine (NDJSON for train).
// One language per part: this file only lays out and clicks; all CNN logic,
// shape math, training and export live in the C++ core.
// ---------------------------------------------------------------------------
'use strict';

const FAMILY = {
  conv2d: '#42a5f5', activation: '#ab47bc', maxpool: '#ef6c00',
  avgpool: '#ef6c00', batchnorm: '#66bb6a', dropout: '#fdd835',
  dense: '#ef5350', flatten: '#ef6c00', gap: '#ef6c00',
  start: '#9e9e9e', end: '#9e9e9e', note: '#9e9e9e',
};

const state = {
  layers: [], records: [], params: 0, selected: -1,
  dataset: 'synthetic', datasets: [], presets: [],
  epochs: 3, samples: 800, busy: false,
};

const $ = (id) => document.getElementById(id);
const logEl = $('log');

function setStatus(t) { $('status').textContent = t; }
function pushLog(line, cls) {
  const d = document.createElement('div');
  if (cls) d.className = cls;
  d.textContent = line;
  logEl.appendChild(d);
  while (logEl.childNodes.length > 600) logEl.removeChild(logEl.firstChild);
  logEl.scrollTop = logEl.scrollHeight;
}

async function engine(req) {
  const r = await fetch('/api/engine', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
  return r.json();
}

// NDJSON train: returns when the stream ends.
async function engineStream(req, onLine) {
  const r = await fetch('/api/engine', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...req, stream: true }),
  });
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, i).trim();
      buf = buf.slice(i + 1);
      if (line) onLine(line);
    }
  }
  if (buf.trim()) onLine(buf.trim());
}

// --- model of the world -----------------------------------------------------

const TOOL_TYPES = [
  ['conv2d', 'Conv2D'], ['activation', 'ReLU'], ['maxpool', 'MaxPool'],
  ['avgpool', 'AvgPool'], ['batchnorm', 'BatchNorm'], ['dropout', 'Dropout'],
  ['dense', 'Dense'], ['flatten', 'Flatten'], ['gap', 'Global Avg Pool'],
  ['start', 'Start'], ['end', 'End'], ['note', 'Note'],
];

function makeLayer(type) {
  const p = { conv2d: { filters: 32, kernel: 3, stride: 1, padding: 1 },
    activation: { kind: 'relu' }, maxpool: { size: 2, stride: 2 },
    avgpool: { size: 2, stride: 2 }, dropout: { rate: 0.3 },
    dense: { units: 128 }, note: {} }[type] || {};
  const label = (TOOL_TYPES.find((t) => t[0] === type) || [, type])[1];
  return { type, label, params: p };
}

function layersPayload() {
  return state.layers.map((l) => ({ type: l.type, label: l.label, params: l.params }));
}

async function refreshSim() {
  const r = await engine({ op: 'check', layers: layersPayload(), meta: datasetMeta(state.dataset) });
  state.records = r.records || [];
  state.params = r.params || 0;
  render();
}

function datasetMeta(name) {
  const d = state.datasets.find((x) => x.id === name);
  if (!d || !d.available) return { in_channels: 1, input_size: 28 };
  return {
    in_channels: d.channels || 1,
    input_size: d.imageSize || 28,
  };
}

// --- rendering ---------------------------------------------------------------

function render() {
  // toolbox
  $('tools').innerHTML = '';
  for (const [type, name] of TOOL_TYPES) {
    const el = document.createElement('div');
    el.className = 'tool';
    el.innerHTML = `<i style="background:${FAMILY[type] || '#999'}"></i>${name}`;
    el.onclick = () => { state.layers.push(makeLayer(type)); state.selected = state.layers.length - 1; afterEdit('added ' + name); };
    $('tools').appendChild(el);
  }

  // stack
  const stack = $('stack');
  stack.innerHTML = '';
  $('empty').style.display = state.layers.length ? 'none' : 'block';
  state.layers.forEach((l, i) => {
    if (i > 0) {
      const c = document.createElement('div');
      c.className = 'conn'; c.textContent = '↓';
      stack.appendChild(c);
    }
    const rec = state.records[i] || {};
    const row = document.createElement('div');
    row.className = 'layer' + (i === state.selected ? ' sel' : '');
    const color = FAMILY[l.type] || '#999';
    const summary = summarize(l);
    const flat = (v) => (Array.isArray(v) ? v.join(' ') : v || '');
    const shapes = rec.ok
      ? `${flat(rec.inShape)} → ${flat(rec.outShape)}`
      : (rec.error ? '!' : '');
    row.innerHTML =
      `<div class="box" style="background:${color}"><span>${i} ${l.label}</span>` +
      `<span style="font-weight:normal">${summary}</span></div>` +
      `<div class="shape">${shapes}</div>`;
    row.onclick = () => { state.selected = i; render(); };
    stack.appendChild(row);
  });

  // datasets
  const ds = $('datasets'); ds.innerHTML = '';
  for (const d of state.datasets) {
    const el = document.createElement('div');
    const on = state.dataset === d.id;
    el.className = 'item' + (on ? ' on' : '') + (d.available ? '' : ' off');
    const tag = d.available ? '<span class="ok">[ok]</span>' : '<span class="no">[--]</span>';
    el.innerHTML = `<span class="nm">${d.name}</span>${tag}`;
    if (d.available) el.onclick = () => { state.dataset = d.id; refreshSim(); };
    else el.title = d.why || 'not fetched yet';
    ds.appendChild(el);
  }

  // presets
  const ps = $('presets'); ps.innerHTML = '';
  for (const p of state.presets) {
    const el = document.createElement('div');
    el.className = 'item';
    el.innerHTML =
      `<span class="bar" style="background:${p.trains ? '#2e7d32' : '#ef6c00'}"></span>` +
      `<span class="nm">${p.name}</span>` +
      `<span class="tag${p.trains ? '' : ' sim'}">${p.trains ? 'run' : 'sim'}</span>`;
    el.onclick = () => loadPreset(p.id);
    ps.appendChild(el);
  }

  $('epochs').textContent = state.epochs;
  $('samples').textContent = state.samples;
  $('params').textContent = 'params: ' + state.params.toLocaleString('en-US');
  $('blocks-n').textContent = state.layers.length + ' blocks';
  const empty = !state.layers.length;
  $('btn-check').disabled = empty || state.busy;
  $('btn-train').disabled = empty || state.busy;
  $('btn-export').disabled = empty || state.busy;
  $('btn-clear').disabled = empty || state.busy;
}

function summarize(l) {
  const p = l.params || {};
  const n = (k, d) => (p[k] !== undefined ? p[k] : d);
  switch (l.type) {
    case 'conv2d': return `f${n('filters', 32)} k${n('kernel', 3)} s${n('stride', 1)} P${n('padding', 1)}`;
    case 'activation': return p.kind || 'relu';
    case 'maxpool': case 'avgpool': return `${n('size', 2)}x${n('size', 2)} S${n('stride', 2)}`;
    case 'dropout': return 'rate ' + n('rate', 0.3);
    case 'dense': return 'units ' + n('units', 128);
    case 'batchnorm': return 'bn';
    default: return '';
  }
}

// --- actions -----------------------------------------------------------------

async function afterEdit(status) {
  if (status) setStatus(status);
  await refreshSim();
}

async function loadPreset(id) {
  const p = state.presets.find((x) => x.id === id);
  if (!p) return;
  state.layers = p.layers.map((l) => ({ type: l.type, label: l.label, params: { ...l.params } }));
  state.selected = -1;
  setStatus('loaded ' + p.name);
  await refreshSim();
}

function shiftLog(dir) {
  logEl.scrollTop += dir * 60;
}

async function doAction(act) {
  switch (act) {
    case 'ep+': state.epochs = Math.min(20, state.epochs + 1); render(); return;
    case 'ep-': state.epochs = Math.max(1, state.epochs - 1); render(); return;
    case 'sp+': state.samples = Math.min(4000, state.samples + 200); render(); return;
    case 'sp-': state.samples = Math.max(200, state.samples - 200); render(); return;
    case 'up': case 'down': {
      const i = state.selected, j = act === 'up' ? i - 1 : i + 1;
      if (i < 0 || j < 0 || j >= state.layers.length) return;
      [state.layers[i], state.layers[j]] = [state.layers[j], state.layers[i]];
      state.selected = j;
      await afterEdit('moved');
      return;
    }
    case 'del':
      if (state.selected < 0) return;
      state.layers.splice(state.selected, 1);
      state.selected = Math.min(state.selected, state.layers.length - 1);
      await afterEdit('removed');
      return;
    case 'clear':
      state.layers = []; state.selected = -1;
      await afterEdit('cleared');
      return;
    case 'check': {
      setStatus('checking…');
      const r = await engine({ op: 'check', layers: layersPayload(), meta: datasetMeta(state.dataset) });
      if (r.builds) {
        const st = `check: builds ok, ~${r.params} params` +
          (r.trainability && r.trainability.trains ? ', trains here' : ', shapes only') +
          (r.exports ? ', exports' : ', export blocked');
        pushLog('[check] ' + st);
        setStatus(st);
        if (r.exportWhy) pushLog('[check] ' + r.exportWhy);
        if (r.trainability && !r.trainability.trains) {
          const uns = r.trainability.unsupported || [];
          for (const u of uns)
            pushLog(`[check] not trainable in native v1: ${u.type} - ${u.why}`, 'bad');
          if (!uns.length && r.trainability.why) pushLog('[check] ' + r.trainability.why);
        }
      } else {
        setStatus('check failed');
        pushLog('[check] ' + r.problem, 'bad');
      }
      return;
    }
    case 'train': {
      if (state.busy) return;
      state.busy = true; render();
      logEl.innerHTML = '';
      setStatus('training on ' + state.dataset);
      const req = { op: 'train', layers: layersPayload(), epochs: state.epochs,
        samples: state.samples };
      if (state.dataset === 'synthetic') req.meta = datasetMeta('synthetic');
      else req.dataset = state.dataset;
      try {
        await engineStream(req, (line) => {
          let o = null;
          try { o = JSON.parse(line); } catch { pushLog(line); return; }
          if (o.progress) { pushLog(o.progress); return; }
          if (o.ok === false) { pushLog('[train] ' + (o.reason || 'failed'), 'bad'); return; }
          if (o.ok) {
            const h = o.history || [];
            const lastEp = h[h.length - 1];
            const summary = lastEp
              ? `final val acc ${(lastEp.valAcc * 100).toFixed(1)}% (${Number(o.seconds).toFixed(1)}s)`
              : 'done';
            pushLog('[train] ' + summary, 'hi');
          }
        });
        setStatus('train finished — see log for the final line');
      } catch (e) {
        pushLog('[train] stream failed: ' + e, 'bad');
        setStatus('train failed');
      }
      state.busy = false; render();
      return;
    }
    case 'export': {
      setStatus('exporting…');
      const r = await engine({ op: 'export', layers: layersPayload(),
        dataset: state.dataset === 'synthetic' ? 'mnist-style input' : state.dataset,
        meta: datasetMeta(state.dataset) });
      if (!r.ok) { pushLog('[export] ' + r.reason, 'bad'); setStatus('export refused'); return; }
      const head = String(r.code || '').split('\n').slice(0, 10);
      for (const l of head) pushLog('  | ' + l);
      pushLog(`[export] ${r.bytes} bytes written (PyTorch, architecture only)`);
      setStatus('exported — copy from the log / use the desktop window for a file');
      return;
    }
    default: return;
  }
}

document.addEventListener('click', (e) => {
  const b = e.target.closest('[data-act]');
  if (b && !b.disabled) doAction(b.dataset.act);
});

// --- boot --------------------------------------------------------------------

(async function boot() {
  setStatus('loading engine facts…');
  try {
    const ds = await engine({ op: 'datasets' });
    state.datasets = ds.datasets || [];
    const pr = await engine({ op: 'presets' });
    state.presets = pr.presets || [];
    setStatus('ready — click a block, then Check / Train / Export');
    pushLog('CNNbuddy native web (C++ core) - everything runs on this PC');
    pushLog('datasets come from native/tools/fetch_datasets.py; synthetic works offline');
  } catch (e) {
    setStatus('engine unavailable');
    pushLog('cannot reach engine: ' + e, 'bad');
  }
  render();
})();
