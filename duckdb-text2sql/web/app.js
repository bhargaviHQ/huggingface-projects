// Browser demo: wllama runs the GGUF model, DuckDB-Wasm runs the SQL. Data and the exact training
// prompt come from data/manifest.json, built by `python -m text2sql.web_demo web/data`.
import { CacheManager, Wllama } from 'https://cdn.jsdelivr.net/npm/@wllama/wllama@4.0.0/esm/index.js';
import * as duckdb from 'https://cdn.jsdelivr.net/npm/@duckdb/duckdb-wasm@1.33.1-dev57.0/+esm';
import { buildPrompt, cell, extractSql, readerFor, schemaDdl, tableName } from './lib.js';
import { SAMPLING, resample, retryNote } from './resample.js';
import { pickTables, prunedSchema } from './retrieve.js';

const WLLAMA_WASM = 'https://cdn.jsdelivr.net/npm/@wllama/wllama@4.0.0/esm/wasm/wllama.wasm';
const TIMEOUT_MS = 10000;
const N_CTX = 4096; // model context in tokens: prompt plus generated SQL
// With more tables than this, only the ones that best match the question go into the prompt (retrieve.js).
// 5 kept every table the reference SQL needs for 93% of Spider questions on 40-table schemas.
const PRUNE_K = 5;
// Queries sampled when the first one fails or returns nothing (resample.js)
const RESAMPLES = 5;
const $ = (id) => document.getElementById(id);

const manifest = await (await fetch('data/manifest.json')).json();
// ?model=<url> loads another GGUF (used for local testing)
const modelUrl = new URL(new URLSearchParams(location.search).get('model') || manifest.model_url, location.href).href;

// ---- DuckDB. Each database runs in its own DuckDB instance: `load` fills it, then file access is
// turned off and the configuration locked, so generated SQL cannot read or change anything else.
async function openDatabase(load) {
  const bundle = await duckdb.selectBundle(duckdb.getJsDelivrBundles());
  const workerUrl = URL.createObjectURL(new Blob([`importScripts("${bundle.mainWorker}");`], { type: 'text/javascript' }));
  const db = new duckdb.AsyncDuckDB(new duckdb.VoidLogger(), new Worker(workerUrl));
  await db.instantiate(bundle.mainModule, bundle.pthreadWorker);
  URL.revokeObjectURL(workerUrl);
  await db.open({ query: { castBigIntToDouble: true, castDecimalToDouble: true } });
  const conn = await db.connect();
  try {
    await load(db, conn);
  } catch (e) {
    await db.terminate();
    throw e;
  }
  await conn.query('SELECT json_serialize_sql(\'SELECT 1\')'); // loads the json extension before locking
  await conn.query('SET enable_external_access = false');
  await conn.query('SET lock_configuration = true');
  return { db, conn };
}

// The example databases, rebuilt from schema + Parquet, one attached in-memory database each
function openExamples() {
  return openDatabase(async (db, conn) => {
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
  });
}

// The visitor's own files, one table per file, in a fresh instance each time files are chosen.
// The browser reads the files through DuckDB's virtual file system; nothing leaves the page.
async function openFiles(files) {
  const tables = [];
  let schema = '';
  let ddl = [];
  const opened = await openDatabase(async (db, conn) => {
    for (const [i, f] of [...files].entries()) {
      const reader = readerFor(f.name);
      if (!reader) throw new Error(`${f.name} is not a CSV, Parquet or JSON file`);
      const name = tableName(f.name, tables.map((t) => t.name));
      const vfile = `upload_${i}.${f.name.split('.').pop().toLowerCase()}`;
      await db.registerFileHandle(vfile, f, duckdb.DuckDBDataProtocol.BROWSER_FILEREADER, true);
      try {
        await conn.query(`CREATE TABLE ${name} AS SELECT * FROM ${reader}('${vfile}')`);
      } catch (e) {
        throw new Error(`could not read ${f.name}: ${String(e.message || e).split('\n')[0]}`);
      }
      const rows = (await conn.query(`SELECT count(*)::INTEGER AS n FROM ${name}`)).getChildAt(0).get(0);
      tables.push({ name, file: f.name, rows });
    }
    const sqls = (await conn.query('SELECT sql FROM duckdb_tables() ORDER BY table_name')).getChildAt(0).toArray();
    schema = schemaDdl(sqls);
    // table names, columns and CREATE statements, for pruning the schema to the tables a question needs
    const rows = (await conn.query(`SELECT t.table_name, t.sql, list(c.column_name ORDER BY c.column_index) AS columns
      FROM duckdb_tables() t JOIN duckdb_columns() c USING (table_name) GROUP BY ALL ORDER BY t.table_name`)).toArray();
    ddl = rows.map((r) => ({ name: r.table_name, sql: r.sql, columns: [...r.columns.toArray()] }));
  });
  return { ...opened, tables, schema, ddl };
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
  if (dbName) await conn.query(`USE ${dbName}`);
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

// ---- UI
const OWN = 'own-files';  // value of the database option for the visitor's own files
let own = null;           // { db, conn, tables, schema, ddl } once files are loaded
const dbSelect = $('db');
for (const name of Object.keys(manifest.databases)) dbSelect.add(new Option(name, name));

function showSchema(schema) {
  $('schema').textContent = schema.replaceAll(';;', ';').replaceAll(', ', ',\n    ').replaceAll('(', '(\n    ');
}

function showDb() {
  const box = $('examples');
  if (dbSelect.value === OWN) {
    showSchema(own.schema);
    $('prune-row').hidden = own.tables.length <= PRUNE_K;
    $('examples-label').textContent = 'The model never saw your data in training, so expect more mistakes than on the examples. '
      + 'Questions work best when they use the table and column names.';
    box.replaceChildren();
    return;
  }
  $('prune-row').hidden = true;
  const d = manifest.databases[dbSelect.value];
  showSchema(d.schema);
  $('examples-label').textContent = 'Examples (questions it answers correctly):';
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

$('files').onchange = async () => {
  const files = $('files').files;
  if (!files.length) return;
  $('files').disabled = true;
  $('files-status').textContent = 'Reading...';
  try {
    const next = await openFiles(files);
    if (own) await own.db.terminate();
    own = next;
    if (!dbSelect.querySelector(`option[value="${OWN}"]`)) dbSelect.add(new Option('your files', OWN));
    dbSelect.value = OWN;
    showDb();
    $('files-status').textContent = 'Loaded ' + own.tables.map((t) => `${t.name} (${t.rows} rows)`).join(', ') + '.';
  } catch (e) {
    $('files-status').textContent = 'Could not load: ' + String(e.message || e).split('\n')[0];
  } finally {
    $('files').disabled = false;
  }
};

const examples = openExamples();
examples.catch((e) => { $('model-status').textContent = 'DuckDB failed to start: ' + e.message; });

let wllama = null;
async function loadModel() {
  $('load').disabled = true;
  $('progress').hidden = false;
  $('model-status').textContent = 'Loading the model...';
  try {
    const w = new Wllama({ default: WLLAMA_WASM }, { suppressNativeLog: true });
    await w.loadModelFromUrl(modelUrl, {
      n_ctx: N_CTX,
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

// Frees the model from memory and deletes the cached download (it lives in the browser's
// storage for this site), so the next visit downloads it again.
$('forget').onclick = async () => {
  $('forget').disabled = true;
  try {
    if (wllama) await wllama.exit();
    wllama = null;
    await new CacheManager().clear();
    try { localStorage.removeItem('model-loaded'); } catch {}
    $('model-panel').hidden = false;
    $('load').disabled = false;
    $('model-status').textContent = 'Downloaded once, then cached by your browser.';
    busy(false);
    $('run-hint').textContent = 'Load the model first.';
    $('forget-status').textContent = 'Removed.';
  } catch (e) {
    $('forget-status').textContent = 'Could not remove it: ' + e.message;
  } finally {
    $('forget').disabled = false;
  }
};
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

// The selected database: its connection, the name to USE, and the prompt for a question
async function target(question) {
  if (dbSelect.value === OWN) {
    if (question && own.tables.length > PRUNE_K && $('prune').checked) {
      const picked = pickTables(question, own.ddl, PRUNE_K);
      return { conn: own.conn, name: null, picked,
               prompt: buildPrompt(manifest.prompt, prunedSchema(own.ddl, picked), question) };
    }
    return { conn: own.conn, name: null, prompt: buildPrompt(manifest.prompt, own.schema, question) };
  }
  const d = manifest.databases[dbSelect.value];
  return { conn: (await examples).conn, name: dbSelect.value, prompt: d.prompt_head + question + d.prompt_tail };
}

function busy(on) {
  $('run').disabled = on || !wllama;
  $('rerun').disabled = on;
}

function showResult({ fields, rows }, start) {
  const more = rows.length > manifest.max_rows;
  showTable(fields, rows.slice(0, manifest.max_rows));
  const n = Math.min(rows.length, manifest.max_rows);
  setStatus(`${n}${more ? '+' : ''} row${n === 1 ? '' : 's'}${more ? ` (showing the first ${manifest.max_rows})` : ''}`
            + ` | ${((performance.now() - start) / 1000).toFixed(1)} s`);
}

async function execute(t, sql, start) {
  setStatus('Running...');
  $('table-wrap').hidden = true;
  showResult(await runSql(t.conn, t.name, sql), start);
}

async function generate(prompt, sampling) {
  const out = await wllama.createCompletion({
    prompt, max_tokens: manifest.max_new_tokens, stop: manifest.stop, ...sampling,
  });
  return extractSql(out.choices[0].text);
}

const firstLine = (e) => String(e.message || e).split('\n')[0];

// The model's first query if it returns rows; otherwise the vote over RESAMPLES more
async function answer(t, start) {
  const sql = await generate(t.prompt, { temperature: 0 });
  $('sql').value = sql;
  setStatus('Running...');
  let first = null;
  let error = null;
  try {
    first = await runSql(t.conn, t.name, sql);
    if (first.rows.length) return showResult(first, start);
  } catch (e) {
    error = e;
  }
  const why = error ? `failed (${firstLine(error)})` : 'returned no rows';
  const best = await resample({
    n: RESAMPLES,
    generate: (i) => generate(t.prompt, { ...SAMPLING, seed: i + 1 }),
    run: (s) => runSql(t.conn, t.name, s),
    onTry: (i, n) => setStatus(`The first query ${why}. Trying again: ${i} of up to ${n}...`),
  });
  const note = retryNote(why, best, RESAMPLES);
  $('retried').hidden = false;
  $('retried').textContent = note.text;
  $('retried').className = 'small ' + (note.unsure ? 'unsure' : 'muted');
  if (best) {
    $('sql').value = best.sql;
    return showResult(best.result, start);
  }
  if (error) throw error;
  showResult(first, start);
}

async function run() {
  const question = $('question').value.trim();
  if (!question || !wllama) return;
  const t = await target(question);
  busy(true);
  $('result-panel').hidden = false;
  $('table-wrap').hidden = true;
  $('sql').value = '';
  $('picked').hidden = !t.picked;
  if (t.picked) $('picked').textContent = `Tables given to the model: ${t.picked.join(', ')}.`;
  $('retried').hidden = true;
  setStatus('Generating...');
  const start = performance.now();
  try {
    // A wide schema from the visitor's files can be longer than the model's context
    const tokens = (await wllama.tokenize(t.prompt)).length;
    if (tokens + manifest.max_new_tokens > N_CTX) {
      throw new Error(`the schema is too long for the model (the prompt is ${tokens} tokens, the limit is `
                      + `${N_CTX - manifest.max_new_tokens}). Try fewer files or files with fewer columns.`);
    }
    await answer(t, start);
  } catch (e) {
    setStatus('Error: ' + firstLine(e), true);
  } finally {
    busy(false);
  }
}

// Run the SQL box as edited by the visitor, with the same single-SELECT and row limits
async function rerun() {
  const sql = extractSql($('sql').value);
  if (!sql) return;
  $('retried').hidden = true;
  busy(true);
  try {
    await execute(await target(''), sql, performance.now());
  } catch (e) {
    setStatus('Error: ' + firstLine(e), true);
  } finally {
    busy(false);
  }
}
$('run').onclick = run;
$('rerun').onclick = rerun;
$('sql').addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) rerun(); });
$('question').addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) run(); });
