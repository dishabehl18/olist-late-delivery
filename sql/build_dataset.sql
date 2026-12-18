-- Builds one row per delivered order, using ONLY information that exists
-- in the raw Olist tables. Run by run_analysis.py on a SQLite copy of the CSVs.

DROP TABLE IF EXISTS geo;
CREATE TABLE geo AS
SELECT geolocation_zip_code_prefix AS zip,
       AVG(geolocation_lat)        AS lat,
       AVG(geolocation_lng)        AS lng
FROM geolocation
GROUP BY geolocation_zip_code_prefix;
CREATE INDEX idx_geo_zip ON geo(zip);

DROP TABLE IF EXISTS analysis_base;
CREATE TABLE analysis_base AS
WITH items AS (
    SELECT i.order_id,
           COUNT(*)                                AS n_items,
           COUNT(DISTINCT i.seller_id)             AS n_sellers,
           SUM(i.price)                            AS total_price,
           SUM(i.freight_value)                    AS total_freight,
           SUM(p.product_weight_g)                 AS total_weight_g,
           SUM(p.product_length_cm * p.product_height_cm * p.product_width_cm)
                                                   AS total_volume_cm3,
           MIN(i.seller_id)                        AS seller_id,      -- "primary" seller (deterministic)
           MIN(p.product_category_name)            AS category
    FROM order_items i
    LEFT JOIN products p ON p.product_id = i.product_id
    GROUP BY i.order_id
),
rev AS (
    SELECT order_id, AVG(review_score) AS review_score
    FROM order_reviews
    GROUP BY order_id
)
SELECT o.order_id,
       o.order_purchase_timestamp       AS purchase_ts,
       o.order_delivered_carrier_date   AS carrier_ts,
       o.order_delivered_customer_date  AS delivered_ts,
       o.order_estimated_delivery_date  AS estimated_ts,
       c.customer_state,
       s.seller_state,
       it.seller_id,
       it.category,
       it.n_items, it.n_sellers, it.total_price, it.total_freight,
       it.total_weight_g, it.total_volume_cm3,
       gc.lat AS cust_lat, gc.lng AS cust_lng,
       gs.lat AS sell_lat, gs.lng AS sell_lng,
       rev.review_score
FROM orders o
JOIN customers c  ON c.customer_id = o.customer_id
JOIN items it     ON it.order_id   = o.order_id
JOIN sellers s    ON s.seller_id   = it.seller_id
LEFT JOIN geo gc  ON gc.zip = c.customer_zip_code_prefix
LEFT JOIN geo gs  ON gs.zip = s.seller_zip_code_prefix
LEFT JOIN rev     ON rev.order_id  = o.order_id
WHERE o.order_status = 'delivered'
  AND o.order_delivered_customer_date IS NOT NULL;
