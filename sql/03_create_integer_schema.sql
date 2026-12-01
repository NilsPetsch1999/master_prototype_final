
CREATE DATABASE IF NOT EXISTS olist_reference_int
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_bin;

USE olist_reference_int;


CREATE TABLE IF NOT EXISTS customers (
    customer_id INT UNSIGNED NOT NULL,
    customer_unique_id INT UNSIGNED,
    customer_zip_code_prefix VARCHAR(5),
    customer_city VARCHAR(255),
    customer_state VARCHAR(2),

    PRIMARY KEY (customer_id)
);


CREATE TABLE IF NOT EXISTS products (
    product_id INT UNSIGNED NOT NULL,
    product_category_name VARCHAR(255),
    product_name_lenght INT,
    product_description_lenght INT,
    product_photos_qty INT,
    product_weight_g INT,
    product_length_cm INT,
    product_height_cm INT,
    product_width_cm INT,

    PRIMARY KEY (product_id)
);


CREATE TABLE IF NOT EXISTS orders (
    order_id INT UNSIGNED NOT NULL,
    customer_id INT UNSIGNED,
    order_status VARCHAR(32),
    order_purchase_timestamp DATETIME,
    order_approved_at DATETIME,
    order_delivered_carrier_date DATETIME,
    order_delivered_customer_date DATETIME,
    order_estimated_delivery_date DATETIME,

    PRIMARY KEY (order_id),

    CONSTRAINT fk_orders_customer
        FOREIGN KEY (customer_id)
        REFERENCES customers (customer_id)
);


CREATE TABLE IF NOT EXISTS order_items (
    order_id INT UNSIGNED NOT NULL,
    order_item_id INT NOT NULL,
    product_id INT UNSIGNED,
    seller_id INT UNSIGNED,
    shipping_limit_date DATETIME,
    price DECIMAL(12,2),
    freight_value DECIMAL(12,2),

    PRIMARY KEY (order_id, order_item_id),

    CONSTRAINT fk_items_order
        FOREIGN KEY (order_id)
        REFERENCES orders (order_id),

    CONSTRAINT fk_items_product
        FOREIGN KEY (product_id)
        REFERENCES products (product_id)
);


CREATE TABLE IF NOT EXISTS order_payments (
    order_id INT UNSIGNED NOT NULL,
    payment_sequential INT NOT NULL,
    payment_type VARCHAR(32),
    payment_installments INT,
    payment_value DECIMAL(12,2),

    PRIMARY KEY (order_id, payment_sequential),

    CONSTRAINT fk_payments_order
        FOREIGN KEY (order_id)
        REFERENCES orders (order_id)
);
