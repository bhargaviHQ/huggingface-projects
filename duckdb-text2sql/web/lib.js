// Pure helpers for the browser demo, kept free of DOM and network code so Node can test them
// (node --test 'web/*.test.js').

// Same rules as text2sql.prompt.extract_sql
export function extractSql(text) {
  const fence = text.match(/```(?:sql|duckdb)?\s*\n?([\s\S]*?)```/i);
  let sql = fence ? fence[1] : text;
  if (!fence) {
    const start = text.search(/\b(WITH|SELECT|FROM)\b/i);
    if (start >= 0) sql = text.slice(start);
  }
  return sql.trim().replace(/;+$/, '').trim();
}

// One result cell as text. `type` is the Arrow type of the column.
export function cell(v, type) {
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

// A SQL table name for an uploaded file: "Sales 2024.csv" -> sales_2024. Names already in `taken`
// get a numeric suffix.
export function tableName(fileName, taken = []) {
  let base = fileName.replace(/\.[^.]*$/, '').toLowerCase().replace(/[^a-z0-9_]+/g, '_').replace(/^_+|_+$/g, '');
  if (!base) base = 'data';
  if (/^[0-9]/.test(base)) base = 't_' + base;
  let name = base;
  for (let i = 2; taken.includes(name); i++) name = `${base}_${i}`;
  return name;
}

// The file formats the upload accepts, by extension, and the DuckDB function that reads each.
export const READERS = { csv: 'read_csv', tsv: 'read_csv', txt: 'read_csv', parquet: 'read_parquet', json: 'read_json', jsonl: 'read_json', ndjson: 'read_json' };

export function readerFor(fileName) {
  return READERS[fileName.split('.').pop().toLowerCase()] ?? null;
}

// Same text as text2sql.schemas.schema_ddl, from the `sql` column of duckdb_tables()
// ordered by table name.
export function schemaDdl(tableSqls) {
  return tableSqls.map((s) => s + ';').join('\n');
}

// The training prompt for a schema and question, from the manifest's prompt template.
export function buildPrompt(template, schema, question) {
  return template.before_schema + schema + template.before_question + question + template.after_question;
}
