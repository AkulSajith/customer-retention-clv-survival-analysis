-- Phase 1 customer-month panel.
-- Replaced by src.phase1: {{SOURCE_TABLE}}, {{OUTPUT_TABLE}}, {{DATASET_END_DATE}}.
CREATE OR REPLACE TABLE {{OUTPUT_TABLE}} AS
WITH
params AS (
    SELECT DATE '{{DATASET_END_DATE}}' AS dataset_end_date
),
eligible_transactions AS (
    SELECT t.*
    FROM {{SOURCE_TABLE}} AS t
    CROSS JOIN params AS p
    WHERE t.customer_id IS NOT NULL
      AND t.invoice_date IS NOT NULL
      AND CAST(t.invoice_date AS DATE) <= p.dataset_end_date
),
customer_first AS (
    SELECT
        customer_id,
        MIN(invoice_date) AS first_purchase_ts,
        CAST(DATE_TRUNC('month', MIN(invoice_date)) AS DATE) AS first_purchase_month
    FROM eligible_transactions
    WHERE is_valid_purchase
    GROUP BY customer_id
),
month_spine AS (
    SELECT
        c.customer_id,
        c.first_purchase_month,
        CAST(gs.month_start AS DATE) AS month_start,
        LAST_DAY(CAST(gs.month_start AS DATE)) AS month_end,
        LEAST(LAST_DAY(CAST(gs.month_start AS DATE)), p.dataset_end_date) AS observation_cutoff_date,
        LAST_DAY(CAST(gs.month_start AS DATE)) > p.dataset_end_date AS is_partial_observation_month
    FROM customer_first AS c
    CROSS JOIN params AS p
    CROSS JOIN LATERAL GENERATE_SERIES(
        c.first_purchase_month,
        DATE_TRUNC('month', p.dataset_end_date)::DATE,
        INTERVAL '1 month'
    ) AS gs(month_start)
),
monthly AS (
    SELECT
        customer_id,
        CAST(DATE_TRUNC('month', invoice_date) AS DATE) AS month_start,
        SUM(
            CASE WHEN has_financial_values
                 THEN CAST(line_value AS DECIMAL(38, 8))
                 ELSE CAST(0 AS DECIMAL(38, 8)) END
        ) AS net_monthly_spend,
        SUM(
            CASE WHEN is_valid_purchase
                 THEN CAST(line_value AS DECIMAL(38, 8))
                 ELSE CAST(0 AS DECIMAL(38, 8)) END
        ) AS gross_monthly_purchase_value,
        COUNT(DISTINCT CASE WHEN is_valid_purchase THEN invoice_no END) AS monthly_distinct_valid_order_count,
        MAX(CASE WHEN is_valid_purchase THEN invoice_date END) AS monthly_last_valid_purchase_ts,
        COUNT(*) FILTER (WHERE has_financial_values) AS monthly_financial_line_count,
        COUNT(*) FILTER (WHERE has_financial_values AND is_return_or_cancellation) AS monthly_return_line_count,
        ARG_MAX(country, invoice_date) FILTER (WHERE country IS NOT NULL AND country <> '') AS month_country,
        MAX(invoice_date) FILTER (WHERE country IS NOT NULL AND country <> '') AS month_country_ts
    FROM eligible_transactions
    GROUP BY customer_id, DATE_TRUNC('month', invoice_date)
),
customer_product_first_month AS (
    SELECT
        customer_id,
        stock_code,
        CAST(DATE_TRUNC('month', MIN(invoice_date)) AS DATE) AS first_product_month
    FROM eligible_transactions
    WHERE is_valid_purchase
    GROUP BY customer_id, stock_code
),
spine_joined AS (
    SELECT
        s.*,
        COALESCE(m.net_monthly_spend, 0.0) AS net_monthly_spend,
        COALESCE(m.gross_monthly_purchase_value, 0.0) AS gross_monthly_purchase_value,
        COALESCE(m.monthly_distinct_valid_order_count, 0) AS monthly_distinct_valid_order_count,
        m.monthly_last_valid_purchase_ts,
        COALESCE(m.monthly_financial_line_count, 0) AS monthly_financial_line_count,
        COALESCE(m.monthly_return_line_count, 0) AS monthly_return_line_count,
        m.month_country,
        m.month_country_ts
    FROM month_spine AS s
    LEFT JOIN monthly AS m
      ON s.customer_id = m.customer_id
     AND s.month_start = m.month_start
),
windowed AS (
    SELECT
        *,
        MAX(monthly_last_valid_purchase_ts) OVER customer_history AS most_recent_valid_purchase_ts,
        SUM(monthly_distinct_valid_order_count) OVER customer_history AS cumulative_valid_order_frequency,
        SUM(net_monthly_spend) OVER customer_history AS cumulative_net_monetary_value,
        SUM(gross_monthly_purchase_value) OVER customer_history AS cumulative_gross_purchase_value,
        SUM(monthly_financial_line_count) OVER customer_history AS cumulative_financial_line_count,
        SUM(monthly_return_line_count) OVER customer_history AS cumulative_return_line_count,
        ARG_MAX(month_country, month_country_ts) FILTER (WHERE month_country IS NOT NULL)
            OVER customer_history AS country_as_known,
        SUM(monthly_distinct_valid_order_count) OVER (
            PARTITION BY customer_id ORDER BY month_start
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS orders_recent_3_calendar_months,
        COALESCE(SUM(monthly_distinct_valid_order_count) OVER (
            PARTITION BY customer_id ORDER BY month_start
            ROWS BETWEEN 5 PRECEDING AND 3 PRECEDING
        ), 0) AS orders_prior_3_calendar_months
    FROM spine_joined
    WINDOW customer_history AS (
        PARTITION BY customer_id ORDER BY month_start
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    )
)
SELECT
    w.customer_id,
    w.month_end,
    w.observation_cutoff_date,
    w.is_partial_observation_month,
    w.net_monthly_spend,
    w.gross_monthly_purchase_value,
    w.monthly_distinct_valid_order_count,
    DATE_DIFF('month', CAST(w.most_recent_valid_purchase_ts AS DATE), w.month_end)
        AS months_since_most_recent_valid_purchase,
    w.cumulative_valid_order_frequency,
    w.cumulative_net_monetary_value,
    CASE
        WHEN w.cumulative_valid_order_frequency > 0
        THEN CAST(
            w.cumulative_gross_purchase_value / w.cumulative_valid_order_frequency
            AS DECIMAL(38, 8)
        )
    END AS average_order_value,
    (
        SELECT COUNT(*)
        FROM customer_product_first_month AS p
        WHERE p.customer_id = w.customer_id
          AND p.first_product_month <= w.month_start
    ) AS cumulative_product_diversity,
    w.cumulative_return_line_count AS cumulative_return_or_cancellation_lines,
    w.cumulative_financial_line_count AS cumulative_financial_lines,
    CASE
        WHEN w.cumulative_financial_line_count > 0
        THEN w.cumulative_return_line_count::DOUBLE / w.cumulative_financial_line_count
    END AS cumulative_return_or_cancellation_rate,
    w.orders_recent_3_calendar_months,
    w.orders_prior_3_calendar_months,
    w.orders_recent_3_calendar_months - w.orders_prior_3_calendar_months
        AS rolling_purchase_frequency_trend,
    w.first_purchase_month AS first_purchase_cohort,
    w.country_as_known AS country
FROM windowed AS w
ORDER BY w.customer_id, w.month_end;
