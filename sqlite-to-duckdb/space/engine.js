// The Python side of the page: sqlite_to_duckdb running in Pyodide. Used by worker.js in the browser and by
// check.mjs in Node. data/ is written by `python -m sqlite_to_duckdb.web_build`.
export const PYODIDE_VERSION = '314.0.8';

// python: a Pyodide instance; manifest and zip: data/manifest.json (parsed) and data/python.zip (bytes)
export async function createEngine(python, manifest, zip) {
  await python.loadPackage('duckdb', { messageCallback: () => {} });
  const { url, integrity } = manifest.sqlglot;
  const wheel = await fetch(url, { integrity });
  if (!wheel.ok) throw new Error(`could not download sqlglot: HTTP ${wheel.status}`);
  python.unpackArchive(await wheel.arrayBuffer(), 'wheel');
  python.unpackArchive(zip, 'zip', { extractDir: '/app' });
  python.runPython(`
import sys, tempfile
from pathlib import Path
sys.path.insert(0, "/app")
from sqlite_to_duckdb import demo
work, db = Path(tempfile.mkdtemp()), None

def open_db(path):
    global db
    db = None
    db = demo.open_database(path, work)
`);
  const call = (code, values = {}) => {
    const locals = python.toPy(values);
    try {
      return python.runPython(code, { locals });
    } finally {
      locals.destroy();
    }
  };
  // Copying a database needs pyarrow (17 MB with numpy and pandas), so it is loaded with the first one
  const arrow = () => python.loadPackage('pyarrow', { messageCallback: () => {} });

  return {
    info: () => JSON.parse(call('import json; json.dumps({"examples": demo.EXAMPLES, "schema": demo.EXAMPLE_SCHEMA, '
      + '"previewRows": demo.PREVIEW_ROWS})')),
    async openExample() {
      await arrow();
      call('open_db(demo.example_db(work / "example.sqlite"))');
    },
    async openFile(bytes) {
      await arrow();
      python.FS.writeFile('/tmp/upload.sqlite', bytes);
      call('open_db(Path("/tmp/upload.sqlite"))');
    },
    closeDatabase: () => call('globals()["db"] = None'),
    convert: (sql, schema) => JSON.parse(call('demo.to_json(demo.answer(sql, schema, db))', { sql, schema })),
  };
}

// The last line of a Python traceback without the exception's name: the message meant for people
export function pythonMessage(error) {
  const last = String(error.message || error).trim().split('\n').pop();
  return last.replace(/^[\w.]+(Error|Database|Exception): /, '');
}
