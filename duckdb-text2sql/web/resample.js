// Second chances for a question whose first query failed or returned nothing: sample more queries, drop
// those that fail or return no rows, and take the result most of them agree on. Measured in
// ../../sql-repair on Spider-DuckDB validation, where showing the model its error did not help.
// Free of DOM, model and database code so Node can test it.

// Sampling settings of that measurement: temperature 1 with every cut-off switched off.
export const SAMPLING = { temperature: 1, top_p: 1, top_k: 0, min_p: 0 };

function norm(v) {
  if (v === null || v === undefined) return 'NULL';
  if (typeof v === 'number' || typeof v === 'bigint') return String(Math.round(Number(v) * 100) / 100 + 0);
  if (v instanceof Date) return v.toISOString();
  if (typeof v === 'object') {
    return JSON.stringify(typeof v.toJSON === 'function' ? v.toJSON() : v,
                          (_, x) => (typeof x === 'bigint' || typeof x === 'number' ? norm(x) : x));
  }
  return String(v);
}

// Equal for results with the same rows. Row order, column order and differences past two decimals are
// ignored, as in text2sql.compare.
export function resultKey(rows) {
  return JSON.stringify(rows.map((r) => JSON.stringify(r.map(norm).sort())).sort());
}

// Up to n samples. `generate(i)` returns the i-th query and `run(sql)` its { rows, ... }, or throws.
// Returns { sql, result, votes, tried } for the winner, or null if no query returned rows. Ties go to the
// result seen first. Stops early once the leader cannot be overtaken, so the answer is the one all n
// samples would give.
export async function resample({ generate, run, n, onTry = () => {} }) {
  const found = new Map(); // key -> { sql, result, votes }, in the order first seen
  for (let i = 0; i < n; i++) {
    onTry(i + 1, n);
    const sql = await generate(i);
    let result = null;
    try {
      if (sql) result = await run(sql);
    } catch { /* a failed query gets no vote */ }
    if (result?.rows.length) {
      const key = resultKey(result.rows);
      if (found.has(key)) found.get(key).votes++;
      else found.set(key, { sql, result, votes: 1 });
    }
    const ranked = [...found.values()].sort((a, b) => b.votes - a.votes); // stable: ties keep first seen
    const left = n - i - 1;
    if (ranked.length && (left === 0 || ranked[0].votes > (ranked[1]?.votes ?? 0) + left)) {
      return { ...ranked[0], tried: i + 1 };
    }
  }
  return null;
}

// Votes that count as agreement. With 5 samples after a failed first query, answers with 3 or more votes
// were right on 11 of 11 Spider-DuckDB questions but only 5 of 12 from BIRD, which is harder; with fewer
// votes, 25 of 59 and 60 of 263. So agreement helps, but never enough to leave out the advice to check.
export const AGREED_VOTES = 3;

// What the page says about a retry: { text, unsure }. `why` completes "The first query ...".
export function retryNote(why, best, n) {
  if (!best) return { text: `The first query ${why}. ${n} more tries did not return any rows either.`, unsure: false };
  const text = `The first query ${why}, so the model tried again: ${best.votes} of ${best.tried} new `
    + `${best.tried === 1 ? 'query' : 'queries'} gave this result.`;
  const reason = best.votes >= AGREED_VOTES
    ? 'queries that agree can still be wrong, more often so on hard questions.'
    : 'with this little agreement, about a quarter of the answers were right in tests.';
  return { text: `${text} Check the SQL: ${reason}`, unsure: true };
}
