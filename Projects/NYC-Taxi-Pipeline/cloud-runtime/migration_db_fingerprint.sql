-- psql -X -qAt -v ON_ERROR_STOP=1 -U airflow -d airflow -f this file.
-- Execute with all database writers stopped. No data rows are printed.
-- A sorted SHA256 of per-row SHA256 values preserves row multiplicities.
BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY;
SET LOCAL statement_timeout = '300s';
SET LOCAL lock_timeout = '5s';
SET LOCAL TIME ZONE 'UTC';
SET LOCAL DateStyle = 'ISO, YMD';
SET LOCAL IntervalStyle = 'iso_8601';
SET LOCAL extra_float_digits = 3;
SET LOCAL bytea_output = 'hex';
SET LOCAL search_path = pg_catalog;
SELECT json_build_object('kind','database','name',current_database(),
    'major', current_setting('server_version_num')::integer / 10000,
    'encoding', pg_encoding_to_char(encoding), 'collation', datcollate, 'ctype', datctype)
FROM pg_database WHERE datname=current_database();

-- Fail closed for user relation types that this verifier does not fingerprint.
SELECT json_build_object('kind','unsupported','relkind','large_object')
FROM pg_largeobject_metadata LIMIT 1;
SELECT json_build_object('kind','unsupported','relkind',c.relkind)
FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
WHERE n.nspname NOT IN ('pg_catalog','information_schema')
  AND left(n.nspname,3) <> 'pg_'
  AND c.relkind NOT IN ('r','i','S','v','c');

SELECT format($q$
SELECT json_build_object('kind','table','schema',%L,'name',%L,
    'rows',count(*),'sha256',encode(sha256(convert_to(
        coalesce(string_agg(h,'' ORDER BY h COLLATE "C"),''),'UTF8')),'hex'))
FROM (SELECT encode(sha256(convert_to(row_to_json(t)::text,'UTF8')),'hex') AS h
      FROM ONLY %I.%I AS t) AS hashed_rows
$q$, n.nspname,c.relname,n.nspname,c.relname)
FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
WHERE c.relkind='r' AND n.nspname NOT IN ('pg_catalog','information_schema')
  AND left(n.nspname,3) <> 'pg_'
ORDER BY n.nspname,c.relname
\gexec

SELECT format($q$
SELECT json_build_object('kind','sequence','schema',%L,'name',%L,
    'last_value',last_value,'is_called',is_called) FROM %I.%I
$q$,n.nspname,c.relname,n.nspname,c.relname)
FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
WHERE c.relkind='S' AND n.nspname NOT IN ('pg_catalog','information_schema')
  AND left(n.nspname,3) <> 'pg_'
ORDER BY n.nspname,c.relname
\gexec
COMMIT;
