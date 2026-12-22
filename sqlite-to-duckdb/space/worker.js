// Runs the converter off the page's main thread. Python cannot time a query out in a browser (no threads), so
// the page stops this worker instead and starts a new one (app.js).
import { PYODIDE_VERSION, createEngine, pythonMessage } from './engine.js';

const CDN = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

async function data(name) {
  const r = await fetch(new URL(`data/${name}`, import.meta.url));
  if (!r.ok) throw new Error(`could not load data/${name}: HTTP ${r.status}`);
  return r;
}

const ready = (async () => {
  const { loadPyodide } = await import(`${CDN}pyodide.mjs`);
  const [python, manifest, zip] = await Promise.all([
    loadPyodide({ indexURL: CDN }),
    data('manifest.json').then((r) => r.json()),
    data('python.zip').then((r) => r.arrayBuffer()),
  ]);
  return createEngine(python, manifest, zip);
})();
ready.catch(() => {}); // reported by the first message

self.onmessage = async ({ data: { id, method, args } }) => {
  try {
    const engine = await ready;
    self.postMessage({ id, result: await engine[method](...args) });
  } catch (e) {
    self.postMessage({ id, error: pythonMessage(e) });
  }
};
