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
