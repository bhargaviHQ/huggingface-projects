// Runs the page's examples in Pyodide under Node, without a browser:
//   uv run python -m sqlite_to_duckdb.web_build && npm install --no-save pyodide@314.0.8 && node space/check.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { loadPyodide, version } from 'pyodide';
import { PYODIDE_VERSION, createEngine, pythonMessage } from './engine.js';

const data = (name) => readFileSync(new URL(`data/${name}`, import.meta.url));

assert.equal(version, PYODIDE_VERSION);
const engine = await createEngine(await loadPyodide(), JSON.parse(data('manifest.json')), new Uint8Array(data('python.zip')));

const { examples, schema } = engine.info();
for (const [label, sql] of examples) {
  const a = engine.convert(sql, schema);
  assert.ok(a.duckdb_sql && !a.verdict && !a.error, label);
}
await assert.rejects(engine.openFile(new TextEncoder().encode('hello')),
  (e) => pythonMessage(e) === 'not a SQLite database file');
await engine.openExample();
for (const [label, sql] of examples) {
  const a = engine.convert(sql, '');
  assert.equal(a.verdict, label.startsWith('LIMIT') ? 'tie' : 'same', `${label}: ${a.detail}`);
  console.log(`${a.verdict}: ${label}`);
}
engine.closeDatabase();
assert.equal(engine.convert(examples[0][1], '').verdict, '');
