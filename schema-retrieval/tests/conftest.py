import pytest

# The concert_singer schema exactly as it appears in Spider-DuckDB (note the ';;' and quoted names)
CONCERT_DDL = (
    'CREATE TABLE concert(concert_ID BIGINT, concert_Name VARCHAR, Theme VARCHAR, Stadium_ID VARCHAR, "Year" VARCHAR);;\n'
    'CREATE TABLE singer(Singer_ID BIGINT, "Name" VARCHAR, Country VARCHAR, Song_Name VARCHAR, '
    'Song_release_year VARCHAR, Age BIGINT, Is_male VARCHAR);;\n'
    'CREATE TABLE singer_in_concert(concert_ID BIGINT, Singer_ID VARCHAR);;\n'
    'CREATE TABLE stadium(Stadium_ID BIGINT, "Location" VARCHAR, "Name" VARCHAR, Capacity BIGINT, '
    'Highest BIGINT, Lowest BIGINT, Average BIGINT);;'
)


@pytest.fixture
def concert_ddl():
    return CONCERT_DDL
