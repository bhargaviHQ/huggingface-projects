# sqlite-to-duckdb

Converts a SQLite query to DuckDB, explains each change it makes, and, given the database, checks that both return the same rows. It reuses the conversion that built the [Spider-DuckDB](https://huggingface.co/datasets/bhargavis/spider-duckdb) and BIRD-DuckDB datasets in [`../duckdb-text2sql`](../duckdb-text2sql). Work in progress; see [ROADMAP.md](ROADMAP.md).
