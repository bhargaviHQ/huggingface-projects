// Schema pruning for wide uploads: rank the tables for a question with BM25 over table and column names,
// move up the tables the top ones refer to through keys, and keep the first few.
//
// A port of BM25Retriever (lexical.py) and Expanded (expand.py) from the schema-retrieval project, which
// measured it on Spider questions over 40-table schemas. It must rank exactly as the Python does;
// retrieve.test.js checks that against rankings the Python wrote (tests/fixtures/retrieve_bm25.json).
//
// A table is { name, columns: [column names] }; tables are taken in name order, case ignored, as
// schema_retrieval.schema.Schema orders them.

const STOPWORDS = new Set((
  'a an and are as at be by did do does each for from had has have how i in is it its list me ' +
  'of on or show than that the their them there these they this those to was were what when ' +
  'where which who whose with all any give find return tell').split(' '));

const CAMEL = /(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])/;
const WORD = /[A-Za-z0-9]+/g;

export function stem(w) {
  if (w.length > 4 && w.endsWith('ies')) return w.slice(0, -3) + 'y';
  if (w.length > 4 && ['sses', 'shes', 'ches', 'xes'].some((s) => w.endsWith(s))) return w.slice(0, -2);
  if (w.length > 3 && w.endsWith('s') && !['ss', 'us', 'is'].some((s) => w.endsWith(s))) return w.slice(0, -1);
  return w;
}

export function tokenize(text) {
  const words = [];
  for (const chunk of text.match(WORD) ?? []) {
    for (const part of chunk.split(CAMEL)) {
      const w = part.toLowerCase();
      if (w && !STOPWORDS.has(w)) words.push(stem(w));
    }
  }
  return words;
}

export function queryTokens(text) {
  const words = tokenize(text);
  return words.concat(words.slice(1).map((w, i) => words[i] + w));
}

function bm25(docs, k1 = 1.2, b = 0.75) {
  const tf = docs.map((d) => {
    const m = new Map();
    for (const w of d) m.set(w, (m.get(w) ?? 0) + 1);
    return m;
  });
  const avg = docs.length ? docs.reduce((s, d) => s + d.length, 0) / docs.length : 0;
  const df = new Map();
  for (const d of docs) for (const w of new Set(d)) df.set(w, (df.get(w) ?? 0) + 1);
  const idf = new Map([...df].map(([w, f]) => [w, Math.log(1 + (docs.length - f + 0.5) / (f + 0.5))]));
  return (query) => tf.map((t, i) => {
    const norm = avg ? k1 * (1 - b + b * docs[i].length / avg) : k1;
    let s = 0;
    for (const w of query) {
      const f = t.get(w);
      if (f) s += idf.get(w) * f * (k1 + 1) / (f + norm);
    }
    return s;
  });
}

const KEY = /(_id|_code)$/i;
const CAMEL_KEY = /[a-z](ID|Id|Code)$/;

export function isKey(column) {
  return KEY.test(column) || CAMEL_KEY.test(column);
}

// table (lower case) -> tables it refers to, by the first-column naming convention
export function references(tables) {
  const owners = new Map();
  for (const t of tables) {
    if (t.columns.length && isKey(t.columns[0])) {
      const k = t.columns[0].toLowerCase();
      if (!owners.has(k)) owners.set(k, new Set());
      owners.get(k).add(t.name.toLowerCase());
    }
  }
  const refs = new Map();
  for (const t of tables) {
    const found = new Set();
    for (const c of t.columns) for (const o of owners.get(c.toLowerCase()) ?? []) found.add(o);
    found.delete(t.name.toLowerCase());
    refs.set(t.name.toLowerCase(), found);
  }
  return refs;
}

export function expand(ranking, refs, n = 3) {
  const order = new Map(ranking.map((t, i) => [t, i]));
  const out = [];
  const placed = new Set();
  ranking.forEach((t, i) => {
    const group = [t, ...(i < n ? [...(refs.get(t) ?? [])].sort((a, b) => order.get(a) - order.get(b)) : [])];
    for (const u of group) {
      if (!placed.has(u)) {
        out.push(u);
        placed.add(u);
      }
    }
  });
  return out;
}

function sortedTables(tables) {
  return [...tables].sort((a, b) => {
    const x = a.name.toLowerCase(), y = b.name.toLowerCase();
    return x < y ? -1 : x > y ? 1 : 0;
  });
}

// Table names, lower case, best first: BM25 with the table name (weight 2) and the column names as two fields
export function rankTables(question, tables) {
  const sorted = sortedTables(tables);
  const names = bm25(sorted.map((t) => tokenize(t.name)));
  const columns = bm25(sorted.map((t) => t.columns.flatMap((c) => tokenize(c))));
  const q = queryTokens(question);
  const n = names(q), c = columns(q);
  const scored = sorted.map((t, i) => ({ key: t.name.toLowerCase(), s: 2 * n[i] + c[i] }));
  return scored.sort((a, b) => b.s - a.s).map((x) => x.key);  // stable: ties keep name order
}

// The k tables to put in the prompt, lower case, in the order they were ranked
export function pickTables(question, tables, k = 5) {
  return expand(rankTables(question, tables), references(sortedTables(tables))).slice(0, k);
}

// CREATE TABLE statements of the picked tables only, in schema order like the full schema.
// `tables` are { name, columns, sql }, with sql as duckdb_tables() writes it.
export function prunedSchema(tables, picked) {
  const keep = new Set(picked);
  return sortedTables(tables).filter((t) => keep.has(t.name.toLowerCase())).map((t) => t.sql + ';').join('\n');
}
