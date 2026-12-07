import assert from 'node:assert/strict';
import { test } from 'node:test';

import { buildPrompt, cell, extractSql, readerFor, schemaDdl, tableName } from './lib.js';

test('extractSql follows text2sql.prompt.extract_sql', () => {
  assert.equal(extractSql('Here:\n```sql\nSELECT 1;\n```\nDone'), 'SELECT 1');
  assert.equal(extractSql('SELECT a FROM t;'), 'SELECT a FROM t');
  assert.equal(extractSql('Sure! SELECT 2'), 'SELECT 2');
  assert.equal(extractSql('```duckdb\nFROM t\n```'), 'FROM t');
  assert.equal(extractSql('```\nWITH x AS (SELECT 1) SELECT * FROM x;;\n```'), 'WITH x AS (SELECT 1) SELECT * FROM x');
  assert.equal(extractSql('no query here'), 'no query here');
});

test('cell formats numbers', () => {
  assert.equal(cell(3, 'Int32'), '3');
  assert.equal(cell(2.5, 'Float64'), '2.5');
  assert.equal(cell(1 / 3, 'Float64'), '0.3333');
  assert.equal(cell(12345678901234567890n, 'Int64'), '12345678901234567890');
});

test('cell formats null, text and nested values', () => {
  assert.equal(cell(null, 'Utf8'), 'NULL');
  assert.equal(cell(undefined, 'Utf8'), 'NULL');
  assert.equal(cell('Berlin', 'Utf8'), 'Berlin');
  assert.equal(cell(true, 'Bool'), 'true');
  assert.equal(cell({ toJSON: () => [1n, 2n] }, 'List<Int64>'), '["1","2"]');
});

test('cell formats dates and timestamps', () => {
  const ms = Date.UTC(2024, 0, 31, 13, 5, 9);
  assert.equal(cell(ms, 'Date32<DAY>'), '2024-01-31');
  assert.equal(cell(ms, 'Timestamp<MILLISECOND>'), '2024-01-31 13:05:09');
  assert.equal(cell(BigInt(ms) * 1000n, 'Timestamp<MICROSECOND>'), '2024-01-31 13:05:09');
  assert.equal(cell(new Date(ms), 'Timestamp<MICROSECOND>'), '2024-01-31 13:05:09');
  assert.equal(cell(ms + 250, 'Timestamp<MILLISECOND>'), '2024-01-31 13:05:09.250');
});

test('tableName makes a usable SQL name', () => {
  assert.equal(tableName('Sales 2024.csv'), 'sales_2024');
  assert.equal(tableName('my-data.v2.parquet'), 'my_data_v2');
  assert.equal(tableName('2024.csv'), 't_2024');
  assert.equal(tableName('...csv'), 'data');
  assert.equal(tableName('orders.csv', ['orders']), 'orders_2');
  assert.equal(tableName('orders.csv', ['orders', 'orders_2']), 'orders_3');
});

test('readerFor picks the DuckDB reader by extension', () => {
  assert.equal(readerFor('a.CSV'), 'read_csv');
  assert.equal(readerFor('a.parquet'), 'read_parquet');
  assert.equal(readerFor('a.jsonl'), 'read_json');
  assert.equal(readerFor('a.xlsx'), null);
});

test('schemaDdl and buildPrompt match the Python side', () => {
  // schemas.schema_ddl appends ';' to each statement from duckdb_tables()
  const schema = schemaDdl(['CREATE TABLE a(x INTEGER);', 'CREATE TABLE b(y VARCHAR);']);
  assert.equal(schema, 'CREATE TABLE a(x INTEGER);;\nCREATE TABLE b(y VARCHAR);;');
  const template = { before_schema: '<s>', before_question: '<q>', after_question: '<e>' };
  assert.equal(buildPrompt(template, schema, 'How many?'), '<s>' + schema + '<q>How many?<e>');
});
