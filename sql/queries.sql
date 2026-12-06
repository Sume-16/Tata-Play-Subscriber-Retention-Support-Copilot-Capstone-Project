--Q1. Revenue by plan
SELECT
    p.plan_name,
    SUM(rc.amount_inr)                AS total_revenue_inr,
    ROUND(AVG(rc.amount_inr), 2)      AS avg_recharge_inr,
    COUNT(DISTINCT rc.subscriber_id)  AS paying_subscribers
FROM recharges AS rc
INNER JOIN subscribers AS sb ON rc.subscriber_id = sb.subscriber_id
INNER JOIN plans       AS p  ON sb.plan_id       = p.plan_id
WHERE rc.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;


-- Q2. Subscribers who never successfully recharged

SELECT
    sb.subscriber_id,
    sb.city,
    sb.tenure_months
FROM subscribers AS sb
LEFT JOIN recharges AS rc
       ON rc.subscriber_id = sb.subscriber_id
      AND rc.status = 'success'
WHERE rc.recharge_id IS NULL
ORDER BY sb.subscriber_id;


-- Q3. Ranking subscribers within each city by total successful recharge amount(city leaderboard)
WITH totals AS (
    SELECT
        sb.subscriber_id,
        sb.city,
        SUM(rc.amount_inr) AS total
    FROM subscribers AS sb
    INNER JOIN recharges AS rc ON rc.subscriber_id = sb.subscriber_id
    WHERE rc.status = 'success'
    GROUP BY sb.subscriber_id, sb.city
)
SELECT
    city,
    subscriber_id,
    total,
    RANK()       OVER (PARTITION BY city ORDER BY total DESC)                 AS rnk,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total DESC)                 AS dense_rnk,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total DESC, subscriber_id)  AS row_num
FROM totals
ORDER BY city, row_num;


-- Q4. Running total of successful recharges for subscriber TP00010
SELECT
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;