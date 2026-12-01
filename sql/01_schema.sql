CREATE DATABASE IF NOT EXISTS olist_reference CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;
CREATE DATABASE IF NOT EXISTS olist_masked CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;
CREATE DATABASE IF NOT EXISTS olist_synthetic CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;
USE olist_reference;
-- Staging schema: constraints intentionally deferred until validation.
CREATE TABLE IF NOT EXISTS customers (customer_id VARCHAR(32), customer_unique_id VARCHAR(32), customer_zip_code_prefix VARCHAR(5), customer_city VARCHAR(255), customer_state VARCHAR(2));
CREATE TABLE IF NOT EXISTS orders (order_id VARCHAR(32), customer_id VARCHAR(32), order_status VARCHAR(32), order_purchase_timestamp DATETIME, order_approved_at DATETIME, order_delivered_carrier_date DATETIME, order_delivered_customer_date DATETIME, order_estimated_delivery_date DATETIME);
CREATE TABLE IF NOT EXISTS products (product_id VARCHAR(32), product_category_name VARCHAR(255), product_name_lenght INT, product_description_lenght INT, product_photos_qty INT, product_weight_g INT, product_length_cm INT, product_height_cm INT, product_width_cm INT);
CREATE TABLE IF NOT EXISTS order_items (order_id VARCHAR(32), order_item_id INT, product_id VARCHAR(32), seller_id VARCHAR(32), shipping_limit_date DATETIME, price DECIMAL(12,2), freight_value DECIMAL(12,2));
CREATE TABLE IF NOT EXISTS order_payments (order_id VARCHAR(32), payment_sequential INT, payment_type VARCHAR(32), payment_installments INT, payment_value DECIMAL(12,2));
