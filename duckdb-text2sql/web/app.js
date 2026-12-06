// Browser demo: wllama runs the GGUF model, DuckDB-Wasm runs the SQL. Data and the exact training
// prompt come from data/manifest.json, built by `python -m text2sql.web_demo web/data`.
import { Wllama } from 'https://cdn.jsdelivr.net/npm/@wllama/wllama@4.0.0/esm/index.js';
import * as duckdb from 'https://cdn.jsdelivr.net/npm/@duckdb/duckdb-wasm@1.33.1-dev57.0/+esm';

const WLLAMA_WASM = 'https://cdn.jsdelivr.net/npm/@wllama/wllama@4.0.0/esm/wasm/wllama.wasm';
const TIMEOUT_MS = 10000;
const $ = (id) => document.getElementById(id);

const manifest = await (await fetch('data/manifest.json')).json();
// ?model=<url> loads another GGUF (used for local testing)
const modelUrl = new URL(new URLSearchParams(location.search).get('model') || manifest.model_url, location.href).href;

// ---- DuckDB: one in-memory database per example database, rebuilt from schema + Parquet
async function startDuckDB() {
  const bundle = await duckdb.selectBundle(duckdb.getJsDelivrBundles());
  const workerUrl = URL.createObjectURL(new Blob([`importScripts("${bundle.mainWorker}");`], { type: 'text/javascript' }));
  const db = new duckdb.AsyncDuckDB(new duckdb.VoidLogger(), new Worker(workerUrl));
  await db.instantiate(bundle.mainModule, bundle.pthreadWorker);
  URL.revokeObjectURL(workerUrl);
  await db.open({ query: { castBigIntToDouble: true, castDecimalToDouble: true } });
  const conn = await db.connect();
  for (const [name, d] of Object.entries(manifest.databases)) {
    await conn.query(`ATTACH ':memory:' AS ${name}`);
    await conn.query(`USE ${name}`);
    await conn.query(d.schema);
    for (const t of d.tables) {
      const file = `${name}_${t.name}.parquet`;
      await db.registerFileURL(file, new URL(`data/${t.file}`, location.href).href, duckdb.DuckDBDataProtocol.HTTP, false);
      await conn.query(`INSERT INTO ${t.name} SELECT * FROM read_parquet('${file}')`);
    }
  }
  await conn.query('SELECT json_serialize_sql(\'SELECT 1\')'); // loads the json extension before locking
  await conn.query('SET enable_external_access = false');
  await conn.query('SET lock_configuration = true');
  return conn;
}

async function isSingleSelect(conn, sql) {
  const stmt = await conn.prepare('SELECT json_serialize_sql(?::VARCHAR) AS j');
  try {
    const parsed = JSON.parse((await stmt.query(sql)).getChildAt(0).get(0));
    return !parsed.error && parsed.statements.length === 1;
  } finally {
    await stmt.close();
  }
}

async function runSql(conn, dbName, sql) {
  await conn.query(`USE ${dbName}`);
  if (!(await isSingleSelect(conn, sql))) throw new Error('Not run: the demo only runs a single SELECT query.');
  const timer = setTimeout(() => conn.cancelSent(), TIMEOUT_MS);
  try {
    const reader = await conn.send(sql);
    let fields = null;
    const rows = [];
    for await (const batch of reader) {
      fields ??= batch.schema.fields;
      for (const r of batch.toArray()) {
        rows.push(fields.map((f) => r[f.name]));
        if (rows.length > manifest.max_rows) break;
      }
      if (rows.length > manifest.max_rows) { await conn.cancelSent(); break; }
    }
    return { fields: fields || [], rows };
  } finally {
    clearTimeout(timer);
  }
}

function cell(v, type) {
  if (v === null || v === undefined) return 'NULL';
  const t = String(type);
  if (/^(Date|Timestamp)/.test(t)) {
    // epoch milliseconds (a bigint in the column's own unit for some Arrow versions)
    const per = { SECOND: 1e-3, MILLISECOND: 1, MICROSECOND: 1e3, NANOSECOND: 1e6 }[t.match(/<(\w+)/)?.[1]] || 1;
    const ms = v instanceof Date ? v.getTime() : typeof v === 'bigint' ? Number(v) / per : v;
    const iso = new Date(ms).toISOString().replace(/\.000Z$|Z$/, '');
    return t.startsWith('Date') ? iso.slice(0, 10) : iso.replace('T', ' ');
  }
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : String(Number(v.toFixed(4)));
  if (typeof v === 'bigint') return v.toString();
  if (typeof v === 'object') {
    const j = typeof v.toJSON === 'function' ? v.toJSON() : v;
    return JSON.stringify(j, (_, x) => (typeof x === 'bigint' ? x.toString() : x));
  }
  return String(v);
}

// Same rules as text2sql.prompt.extract_sql
function extractSql(text) {
  const fence = text.match(/```(?:sql|duckdb)?\s*\n?([\s\S]*?)```/i);
  let sql = fence ? fence[1] : text;
  if (!fence) {
    const start = text.search(/\b(WITH|SELECT|FROM)\b/i);
    if (start >= 0) sql = text.slice(start);
  }
  return sql.trim().replace(/;+$/, '').trim();
}

// ---- UI
const dbSelect = $('db');
for (const name of Object.keys(manifest.databases)) dbSelect.add(new Option(name, name));
function showDb() {
  const d = manifest.databases[dbSelect.value];
  $('schema').textContent = d.schema.replaceAll(';;', ';').replaceAll(', ', ',\n    ').replaceAll('(', '(\n    ');
  const box = $('examples');
  box.replaceChildren(...d.examples.map((q) => {
    const b = document.createElement('button');
    b.className = 'link';
    b.textContent = q;
    b.onclick = () => { $('question').value = q; };
    return b;
  }));
}
dbSelect.onchange = showDb;
showDb();

const conn = startDuckDB();
conn.catch((e) => { $('model-status').textContent = 'DuckDB failed to start: ' + e.message; });

let wllama = null;
async function loadModel() {
  $('load').disabled = true;
  $('progress').hidden = false;
  $('model-status').textContent = 'Loading the model...';
  try {
    const w = new Wllama({ default: WLLAMA_WASM }, { suppressNativeLog: true });
    await w.loadModelFromUrl(modelUrl, {
      n_ctx: 4096,
      progressCallback: ({ loaded, total }) => {
        $('progress').value = total ? loaded / total : 0;
        $('model-status').textContent = `Downloading: ${(loaded / 1e6).toFixed(0)} of ${(total / 1e6).toFixed(0)} MB`;
      },
    });
    wllama = w;
    try { localStorage.setItem('model-loaded', '1'); } catch {}
    $('progress').hidden = true;
    $('model-panel').hidden = true;
    $('run').disabled = false;
    $('run-hint').textContent = '';
  } catch (e) {
    $('model-status').textContent = 'Could not load the model: ' + e.message;
    $('load').disabled = false;
  }
}
$('load').onclick = loadModel;
try { if (localStorage.getItem('model-loaded')) loadModel(); } catch {}

function setStatus(text, error = false) {
  $('status').textContent = text;
  $('status').className = 'status' + (error ? ' error' : '');
}

function showTable(fields, rows) {
  const table = $('table');
  const head = document.createElement('tr');
  for (const f of fields) head.appendChild(Object.assign(document.createElement('th'), { textContent: f.name }));
  const body = rows.map((r) => {
    const tr = document.createElement('tr');
    r.forEach((v, i) => {
      const td = Object.assign(document.createElement('td'), { textContent: cell(v, fields[i].type) });
      if (typeof v === 'number' || typeof v === 'bigint') td.className = 'num';
      tr.appendChild(td);
    });
    return tr;
  });
  table.replaceChildren(head, ...body);
  $('table-wrap').hidden = false;
}

async function run() {
  const question = $('question').value.trim();
  if (!question || !wllama) return;
  const d = manifest.databases[dbSelect.value];
  $('run').disabled = true;
  $('result-panel').hidden = false;
  $('table-wrap').hidden = true;
  $('sql').textContent = '';
  setStatus('Generating...');
  const start = performance.now();
  try {
    const out = await wllama.createCompletion({
      prompt: d.prompt_head + question + d.prompt_tail,
      max_tokens: manifest.max_new_tokens, temperature: 0, stop: manifest.stop,
    });
    const sql = extractSql(out.choices[0].text);
    $('sql').textContent = sql;
    setStatus('Running...');
    const { fields, rows } = await runSql(await conn, dbSelect.value, sql);
    const more = rows.length > manifest.max_rows;
    showTable(fields, rows.slice(0, manifest.max_rows));
    const n = Math.min(rows.length, manifest.max_rows);
    setStatus(`${n}${more ? '+' : ''} row${n === 1 ? '' : 's'}${more ? ` (showing the first ${manifest.max_rows})` : ''}`
              + ` | ${((performance.now() - start) / 1000).toFixed(1)} s`);
  } catch (e) {
    setStatus('Error: ' + String(e.message || e).split('\n')[0], true);
  } finally {
    $('run').disabled = false;
  }
}
$('run').onclick = run;
$('question').addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) run(); });
