-- Each query starts with a "-- name:" line so sqlstore.py can find it.
-- The table is `collisions` (one row per police-reported injury collision).
-- ksi = 1 for fatal or serious, 0 for slight.

-- name: severity_by_speed_and_area
-- Share of fatal/serious collisions by speed limit and urban/rural.
-- HAVING drops tiny groups, where a percentage would just be noise.
SELECT speed_limit,
       CASE urban_or_rural_area WHEN '1' THEN 'Urban' WHEN '2' THEN 'Rural' ELSE 'Other' END AS area,
       COUNT(*)                          AS collisions,
       SUM(ksi)                          AS fatal_or_serious,
       ROUND(100.0 * SUM(ksi) / COUNT(*), 1) AS pct_fatal_or_serious
FROM collisions
GROUP BY speed_limit, area
HAVING COUNT(*) >= 200
ORDER BY speed_limit, area;

-- name: year_on_year
-- Collisions per year and change against the previous year, using LAG().
WITH yearly AS (
    SELECT collision_year AS year, COUNT(*) AS collisions, SUM(ksi) AS ksi
    FROM collisions GROUP BY collision_year
)
SELECT year, collisions, ksi,
       ROUND(100.0 * ksi / collisions, 1) AS pct_ksi,
       collisions - LAG(collisions) OVER (ORDER BY year) AS change_in_collisions
FROM yearly
ORDER BY year;

-- name: worst_hours
-- Hours of the day ranked by fatal/serious share (needs >= 1000 collisions).
SELECT hour, collisions, pct_ksi,
       RANK() OVER (ORDER BY pct_ksi DESC) AS severity_rank
FROM (
    SELECT hour, COUNT(*) AS collisions,
           ROUND(100.0 * SUM(ksi) / COUNT(*), 1) AS pct_ksi
    FROM collisions GROUP BY hour HAVING COUNT(*) >= 1000
)
ORDER BY severity_rank
LIMIT 8;

-- name: dark_vs_daylight_by_limit
-- Keep unknown light conditions separate from known darkness. Code 7 is
-- darkness with lighting unknown, so it belongs in the darkness group.
WITH counts AS (
    SELECT speed_limit,
           SUM(CASE WHEN light_conditions = '1' THEN 1 ELSE 0 END) AS daylight_n,
           SUM(CASE WHEN light_conditions IN ('4', '5', '6', '7') THEN 1 ELSE 0 END) AS dark_n,
           SUM(CASE WHEN light_conditions = '1' THEN ksi ELSE 0 END) AS daylight_ksi,
           SUM(CASE WHEN light_conditions IN ('4', '5', '6', '7') THEN ksi ELSE 0 END) AS dark_ksi,
           COUNT(*) AS total_n
    FROM collisions GROUP BY speed_limit
)
SELECT speed_limit, daylight_n, dark_n,
       total_n - daylight_n - dark_n AS unknown_light_n,
       ROUND(100.0 * daylight_ksi / daylight_n, 1) AS pct_ksi_daylight,
       ROUND(100.0 * dark_ksi / dark_n, 1) AS pct_ksi_dark,
       ROUND(100.0 * (1.0 * dark_ksi / dark_n - 1.0 * daylight_ksi / daylight_n), 1)
           AS dark_minus_daylight_pp
FROM counts
WHERE daylight_n >= 200 AND dark_n >= 200
ORDER BY speed_limit;
