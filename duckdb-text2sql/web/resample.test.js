import assert from 'node:assert/strict';
import { test } from 'node:test';

import { resample, resultKey, retryNote } from './resample.js';

// `answers` maps a query to its rows; a missing query fails
function setup(queries, answers) {
  const ran = [];
  return {
    ran,
    n: queries.length,
    generate: async (i) => queries[i],
    run: async (sql) => {
      ran.push(sql);
      if (!(sql in answers)) throw new Error('Binder Error');
      return { rows: answers[sql] };
    },
  };
}

test('resultKey ignores row order, column order and tiny differences, but counts duplicates', () => {
  assert.equal(resultKey([[1, 'a'], [2, 'b']]), resultKey([['b', 2n], ['a', 1.001]]));
  assert.notEqual(resultKey([['a']]), resultKey([['a'], ['a']]));
  assert.notEqual(resultKey([[null]]), resultKey([[0]]));
  assert.equal(resultKey([[-0.001]]), resultKey([[0]]));
  assert.equal(resultKey([[[1n, 2]]]), resultKey([[[1, 2n]]]));
});

test('the majority result wins and failed or empty queries get no vote', async () => {
  const s = setup(['bad', 'a', 'empty', 'b', 'b2'], { a: [[1]], empty: [], b: [[2]], b2: [[2]] });
  const { sql, votes, tried } = await resample(s);
  assert.deepEqual([sql, votes, tried], ['b', 2, 5]);
});

test('ties go to the result seen first', async () => {
  const s = setup(['a', 'b'], { a: [[1]], b: [[2]] });
  assert.equal((await resample(s)).sql, 'a');
});

test('stops once the leader cannot be overtaken', async () => {
  const s = setup(['a', 'a', 'a', 'b', 'b'], { a: [[1]], b: [[2]] });
  const { votes, tried } = await resample(s);
  assert.deepEqual([votes, tried, s.ran.length], [3, 3, 3]);
});

test('does not stop while a later result could still win', async () => {
  const s = setup(['a', 'a', 'b', 'b', 'b'], { a: [[1]], b: [[2]] });
  assert.equal((await resample(s)).sql, 'b');
});

test('null when nothing returns rows, after trying every sample', async () => {
  const s = setup(['bad', '', 'empty'], { empty: [] });
  assert.equal(await resample(s), null);
  assert.deepEqual(s.ran, ['bad', 'empty']);
});

test('retryNote always says to check a retried answer, and gives the reason', () => {
  const weak = retryNote('returned no rows', { votes: 2, tried: 5 }, 5);
  assert.ok(weak.unsure && weak.text.includes('2 of 5 new queries') && weak.text.includes('Check the SQL: with this little agreement'));
  const strong = retryNote('returned no rows', { votes: 3, tried: 3 }, 5);
  assert.ok(strong.unsure && strong.text.includes('Check the SQL: queries that agree can still be wrong'));
  assert.ok(!retryNote('failed (x)', null, 5).unsure);
  assert.ok(retryNote('failed (x)', null, 5).text.includes('5 more tries'));
});
