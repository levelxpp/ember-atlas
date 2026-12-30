-- Run with: python src/run_sql.py   (tables: sites, sources, heat_long)

-- 1. Share of mine sites that were hot in 2021-23, by country
SELECT country, COUNT(*) AS sites,
       COUNT(*) FILTER (WHERE heat_2021 + heat_2022 + heat_2023 > 0) AS hot,
       ROUND(100.0 * COUNT(*) FILTER (WHERE heat_2021 + heat_2022 + heat_2023 > 0) / COUNT(*), 1) AS pct_hot
FROM sites GROUP BY country HAVING COUNT(*) >= 50 ORDER BY pct_hot DESC;

-- 2. Hottest mine sites of 2023 and their share of all coal-mine heat (CTE + window functions)
WITH y AS (SELECT site, country, ROUND(lat, 2) AS lat, ROUND(lon, 2) AS lon, heat_2023 FROM sites)
SELECT RANK() OVER (ORDER BY heat_2023 DESC) AS rnk, *, ROUND(100.0 * heat_2023 / SUM(heat_2023) OVER (), 1) AS pct_of_all
FROM y QUALIFY rnk <= 10 ORDER BY rnk;

-- 3. Biggest year-on-year jump in each big country (LAG)
WITH d AS (SELECT country, year, SUM(heat) AS heat FROM heat_long GROUP BY ALL),
     c AS (SELECT *, heat - LAG(heat) OVER (PARTITION BY country ORDER BY year) AS change FROM d)
SELECT country, year, heat, change FROM c
WHERE country IN ('India', 'China', 'Australia', 'South Africa', 'Russia', 'Indonesia')
QUALIFY ROW_NUMBER() OVER (PARTITION BY country ORDER BY change DESC NULLS LAST) = 1 ORDER BY change DESC;
