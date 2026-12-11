import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { expand, isKey, pickTables, prunedSchema, queryTokens, rankTables, references, stem, tokenize } from './retrieve.js';

test('tokenize splits names like lexical.tokenize', () => {
  assert.deepEqual(tokenize('Song_release_year'), ['song', 'release', 'year']);
  assert.deepEqual(tokenize('songReleaseYear'), ['song', 'release', 'year']);
  assert.deepEqual(tokenize('HTMLParser'), ['html', 'parser']);
  assert.deepEqual(tokenize('How many cities are there?'), ['many', 'city']);
  assert.deepEqual(queryTokens('high schoolers'), ['high', 'schooler', 'highschooler']);
  assert.deepEqual(['cities', 'classes', 'songs', 'status', 'bus'].map(stem), ['city', 'class', 'song', 'status', 'bus']);
});

test('isKey and references follow expand.py', () => {
  assert.ok(isKey('People_ID') && isKey('StuID') && isKey('breed_code') && isKey('MakeId'));
  assert.ok(!isKey('id') && !isKey('Name') && !isKey('valid') && !isKey('Code'));
  const tables = [{ name: 'people', columns: ['People_ID', 'Name'] },
                  { name: 'poker_player', columns: ['Poker_Player_ID', 'People_ID', 'Earnings'] }];
  assert.deepEqual(references(tables), new Map([['people', new Set()], ['poker_player', new Set(['people'])]]));
  assert.deepEqual(expand(['poker_player', 'x', 'people'], references(tables)), ['poker_player', 'people', 'x']);
});

test('pickTables keeps k tables, parents included', () => {
  const tables = [{ name: 'people', columns: ['People_ID', 'Name', 'Nationality'] },
                  { name: 'poker_player', columns: ['Poker_Player_ID', 'People_ID', 'Earnings'] },
                  { name: 'pets', columns: ['PetID', 'PetType'] }];
  assert.deepEqual(pickTables('What are the earnings of poker players?', tables, 2), ['poker_player', 'people']);
  assert.equal(rankTables('pet types', tables)[0], 'pets');
});

test('prunedSchema writes the picked tables in name order, like schemaDdl', () => {
  const tables = [{ name: 'b', columns: ['x'], sql: 'CREATE TABLE b(x INTEGER);' },
                  { name: 'a', columns: ['y'], sql: 'CREATE TABLE a(y INTEGER);' },
                  { name: 'c', columns: ['z'], sql: 'CREATE TABLE c(z INTEGER);' }];
  assert.equal(prunedSchema(tables, ['c', 'a']), 'CREATE TABLE a(y INTEGER);;\nCREATE TABLE c(z INTEGER);;');
});

test('rankings match the Python retriever on wide Spider schemas', () => {
  const fx = JSON.parse(readFileSync(new URL('../tests/fixtures/retrieve_bm25.json', import.meta.url)));
  assert.ok(fx.cases.length > 50);
  for (const c of fx.cases) {
    const tables = fx.schemas[c.schema];
    const ranking = expand(rankTables(c.question, tables), references(tables));
    assert.deepEqual(ranking, c.ranking, c.question);
  }
});
