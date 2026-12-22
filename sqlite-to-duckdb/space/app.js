// The page: sends queries to worker.js and shows what comes back.
const MAX_BYTES = 50 * 1024 * 1024; // also checked in Python (verify.MAX_BYTES); here before reading the file
const QUERY_TIMEOUT_MS = 60000; // one Convert runs the query in SQLite and up to three conversions in DuckDB
const $ = (id) => document.getElementById(id);

let worker;
let pending = new Map();
let nextId = 0;
let database = null; // { name, file } or { name, example: true }
let info;
let busy = false;

function startWorker() {
  worker = new Worker('worker.js', { type: 'module' });
  pending = new Map();
  worker.onmessage = ({ data: { id, result, error } }) => {
    const p = pending.get(id);
    pending.delete(id);
    if (error === undefined) p.resolve(result); else p.reject(new Error(error));
  };
  worker.onerror = (e) => {
    for (const p of pending.values()) p.reject(new Error(e.message || 'the converter could not start'));
    pending.clear();
  };
}

function call(method, ...args) {
  return new Promise((resolve, reject) => {
    pending.set(++nextId, { resolve, reject });
    worker.postMessage({ id: nextId, method, args });
  });
}

function setStatus(text, error = false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', error);
}

function setBusy(on) {
  busy = on;
  $('convert').disabled = $('file').disabled = $('example').disabled = $('remove').disabled = on;
}

function showDatabase() {
  $('db-name').textContent = database ? `Using ${database.name}.` : '';
  $('remove').hidden = !database;
  $('schema-panel').hidden = Boolean(database); // the database has the schema
}

async function openDatabase() {
  if (!database) return;
  setStatus('Copying the database to DuckDB (the first one also downloads 17 MB; a 30 MB file takes about a minute)...');
  if (database.example) await call('openExample');
  else await call('openFile', new Uint8Array(await database.file.arrayBuffer()));
}

// Opens a database; on failure none is in use
async function useDatabase(db) {
  database = db;
  $('result').hidden = true; // it was about the previous database
  try {
    await openDatabase();
  } catch (e) {
    database = null;
    throw e;
  } finally {
    showDatabase();
  }
}

// A query that runs too long: stop the worker, start a new one and give it the same database
async function restart() {
  worker.terminate();
  startWorker();
  await openDatabase();
}

function table(el, columns, rows) {
  const head = document.createElement('tr');
  head.append(...columns.map((name, i) => {
    const th = document.createElement('th');
    th.scope = 'col';
    th.textContent = name;
    if (typeof rows[0]?.[i] === 'number') th.className = 'num';
    return th;
  }));
  el.replaceChildren(head, ...rows.map((row) => {
    const tr = document.createElement('tr');
    tr.append(...row.map((v) => {
      const td = document.createElement('td');
      td.textContent = v === null ? 'NULL' : String(v);
      if (v === null) td.className = 'null';
      if (typeof v === 'number') td.className = 'num';
      return td;
    }));
    return tr;
  }));
}

function show(a) {
  $('result').hidden = false;
  $('duckdb-sql').textContent = a.duckdb_sql;
  $('verdict').textContent = a.verdict ? [a.verdict_text, a.detail].filter(Boolean).join(' ')
    : 'Not checked: choose the SQLite database to compare the rows of both queries.';
  $('verdict').className = { same: 'ok', different: 'error', duckdb_error: 'error', sqlite_error: 'error' }[a.verdict] || '';
  $('no-rewrites').hidden = a.rewrites.length > 0;
  $('rewrites').replaceChildren(...a.rewrites.map(([name, reason]) => {
    const li = document.createElement('li');
    const code = document.createElement('code');
    code.textContent = name;
    li.append(code, `: ${reason}`);
    return li;
  }));
  $('rows').hidden = !a.sqlite_rows.length && !a.duckdb_rows.length;
  table($('sqlite-rows'), a.sqlite_columns, a.sqlite_rows);
  table($('duckdb-rows'), a.duckdb_columns, a.duckdb_rows);
}

async function convert() {
  setStatus(database ? 'Converting and running both queries...' : 'Converting...');
  $('result').hidden = true;
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error('timeout')), QUERY_TIMEOUT_MS);
  });
  try {
    const a = await Promise.race([call('convert', $('sql').value, $('schema').value), timeout]);
    if (a.error) return setStatus(a.error, true);
    show(a);
    setStatus('');
  } catch (e) {
    if (e.message !== 'timeout') throw e;
    await restart();
    setStatus(`Stopped after ${QUERY_TIMEOUT_MS / 1000} seconds.`, true);
  } finally {
    clearTimeout(timer);
  }
}

// Runs one action at a time and shows its error
async function run(action) {
  if (busy) return;
  setBusy(true);
  try {
    await action();
  } catch (e) {
    setStatus(e.message, true);
  } finally {
    setBusy(false);
  }
}

$('convert').onclick = () => run(convert);
$('sql').onkeydown = (e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) run(convert); };
$('example').onchange = () => run(async () => {
  const [, sql] = info.examples[$('example').value];
  $('sql').value = sql;
  $('schema').value = info.schema;
  $('file').value = '';
  if (!database?.example) await useDatabase({ name: 'the example database', example: true });
  await convert();
});
$('file').onchange = () => run(async () => {
  const [file] = $('file').files;
  if (!file) return;
  if (file.size > MAX_BYTES) throw new Error(`${file.name} is ${Math.round(file.size / 2 ** 20)} MB; the limit is 50 MB.`);
  await useDatabase({ name: file.name, file });
  setStatus('');
});
$('remove').onclick = () => run(async () => {
  await call('closeDatabase');
  database = null;
  $('file').value = '';
  showDatabase();
});

setBusy(true);
startWorker();
try {
  info = await call('info');
  $('example').append(...info.examples.map(([label], i) => new Option(label, i)));
  $('preview').textContent = `First ${info.previewRows} rows`;
  setStatus('');
  setBusy(false);
} catch (e) {
  setStatus(`The converter could not start: ${e.message}`, true);
}
