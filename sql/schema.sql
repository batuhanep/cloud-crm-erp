-- CloudCRM-ERP PostgreSQL Schema and Synthetic Seed Data (no PII)
-- Run this script once in Supabase SQL Editor.

CREATE TABLE IF NOT EXISTS customers (
    id SERIAL PRIMARY KEY,
    full_name VARCHAR(120) NOT NULL,
    email VARCHAR(150) UNIQUE NOT NULL,
    segment VARCHAR(40) NOT NULL DEFAULT 'Standard',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS orders (
    id SERIAL PRIMARY KEY,
    order_code VARCHAR(32) UNIQUE NOT NULL,
    customer_id INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
    product_name VARCHAR(160) NOT NULL,
    quantity INTEGER NOT NULL DEFAULT 1,
    total_amount NUMERIC(10, 2) NOT NULL,
    status VARCHAR(40) NOT NULL,
    stock_remaining INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS tickets (
    id SERIAL PRIMARY KEY,
    customer_id INTEGER REFERENCES customers(id) ON DELETE SET NULL,
    order_id INTEGER REFERENCES orders(id) ON DELETE SET NULL,
    message TEXT NOT NULL,
    model_used VARCHAR(40) NOT NULL,
    predicted_category VARCHAR(60) NOT NULL,
    predicted_intent VARCHAR(80) NOT NULL,
    priority VARCHAR(20) NOT NULL,
    confidence DOUBLE PRECISION,
    latency_ms DOUBLE PRECISION NOT NULL,
    ai_reply TEXT,
    top_keywords TEXT,
    attachment_name VARCHAR(255),
    attachment_url TEXT,
    storage_backend VARCHAR(40) NOT NULL DEFAULT 'none',
    status VARCHAR(30) NOT NULL DEFAULT 'Open',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_orders_customer_id ON orders(customer_id);
CREATE INDEX IF NOT EXISTS idx_tickets_order_id ON tickets(order_id);
CREATE INDEX IF NOT EXISTS idx_tickets_category ON tickets(predicted_category);
CREATE INDEX IF NOT EXISTS idx_tickets_created_at ON tickets(created_at DESC);

-- Synthetic customer records (no PII)
INSERT INTO customers (full_name, email, segment) VALUES
    ('Deniz Aydin', 'deniz.aydin@example.com', 'Enterprise'),
    ('Mert Kaya', 'mert.kaya@example.com', 'SMB'),
    ('Selin Demir', 'selin.demir@example.com', 'Enterprise'),
    ('Emre Yilmaz', 'emre.yilmaz@example.com', 'Standard'),
    ('Zeynep Sahin', 'zeynep.sahin@example.com', 'SMB'),
    ('Can Arslan', 'can.arslan@example.com', 'Standard')
ON CONFLICT (email) DO NOTHING;

-- Realistic ERP orders linked to synthetic customers
INSERT INTO orders (order_code, customer_id, product_name, quantity, total_amount, status, stock_remaining) VALUES
    ('ORD-1001', (SELECT id FROM customers WHERE email = 'deniz.aydin@example.com'), 'Cloud Server License (Annual)', 2, 2400.00, 'Delivered', 18),
    ('ORD-1002', (SELECT id FROM customers WHERE email = 'deniz.aydin@example.com'), 'Managed Backup Add-on 1TB', 1, 350.00, 'Shipped', 4),
    ('ORD-1003', (SELECT id FROM customers WHERE email = 'mert.kaya@example.com'), 'ERP Inventory Module', 1, 1200.00, 'Processing', 9),
    ('ORD-1004', (SELECT id FROM customers WHERE email = 'mert.kaya@example.com'), 'Barcode Scanner Pro X2', 3, 540.00, 'Return Requested', 3),
    ('ORD-1005', (SELECT id FROM customers WHERE email = 'selin.demir@example.com'), 'POS Terminal Suite', 4, 3200.00, 'Delivered', 7),
    ('ORD-1006', (SELECT id FROM customers WHERE email = 'selin.demir@example.com'), 'Thermal Receipt Printer', 2, 420.00, 'Cancelled', 2),
    ('ORD-1007', (SELECT id FROM customers WHERE email = 'emre.yilmaz@example.com'), 'CRM Analytics Seat Pack', 5, 750.00, 'Delivered', 25),
    ('ORD-1008', (SELECT id FROM customers WHERE email = 'emre.yilmaz@example.com'), 'Smart Warehouse Sensor Kit', 2, 680.00, 'Shipped', 5),
    ('ORD-1009', (SELECT id FROM customers WHERE email = 'zeynep.sahin@example.com'), 'SSO Security Gateway', 1, 890.00, 'Processing', 12),
    ('ORD-1010', (SELECT id FROM customers WHERE email = 'zeynep.sahin@example.com'), 'Desktop Dock Station USB-C', 6, 960.00, 'Delivered', 14),
    ('ORD-1011', (SELECT id FROM customers WHERE email = 'can.arslan@example.com'), 'VoIP Headset Business', 3, 390.00, 'Return Requested', 4),
    ('ORD-1012', (SELECT id FROM customers WHERE email = 'can.arslan@example.com'), 'Wi-Fi 6 Enterprise Access Point', 2, 1100.00, 'Delivered', 11)
ON CONFLICT (order_code) DO NOTHING;

-- Initial sample CRM tickets for an immediately populated dashboard
INSERT INTO tickets (
    customer_id, order_id, message, model_used, predicted_category, predicted_intent,
    priority, confidence, latency_ms, ai_reply, top_keywords, storage_backend, status
)
SELECT
    (SELECT id FROM customers WHERE email = 'mert.kaya@example.com'),
    (SELECT id FROM orders WHERE order_code = 'ORD-1004'),
    'I need help requesting a refund for my damaged barcode scanner order.',
    'baseline-tfidf-logreg',
    'REFUND',
    'get_refund',
    'High',
    0.94,
    8.4,
    'Baseline model classifies and routes tickets without generating free-form replies.',
    'refund, help, order',
    'none',
    'Open'
WHERE NOT EXISTS (SELECT 1 FROM tickets WHERE message LIKE 'I need help requesting a refund%');

INSERT INTO tickets (
    customer_id, order_id, message, model_used, predicted_category, predicted_intent,
    priority, confidence, latency_ms, ai_reply, top_keywords, storage_backend, status
)
SELECT
    (SELECT id FROM customers WHERE email = 'deniz.aydin@example.com'),
    (SELECT id FROM orders WHERE order_code = 'ORD-1002'),
    'Where can I check the delivery status of my backup add-on order?',
    'baseline-tfidf-logreg',
    'ORDER',
    'track_order',
    'Medium',
    0.91,
    7.9,
    'Baseline model classifies and routes tickets without generating free-form replies.',
    'check, status, order',
    'none',
    'Open'
WHERE NOT EXISTS (SELECT 1 FROM tickets WHERE message LIKE 'Where can I check the delivery status%');

INSERT INTO tickets (
    customer_id, order_id, message, model_used, predicted_category, predicted_intent,
    priority, confidence, latency_ms, ai_reply, top_keywords, storage_backend, status
)
SELECT
    (SELECT id FROM customers WHERE email = 'selin.demir@example.com'),
    (SELECT id FROM orders WHERE order_code = 'ORD-1006'),
    'I want to cancel order ORD-1006 immediately before shipment.',
    'baseline-tfidf-logreg',
    'CANCEL',
    'cancel_order',
    'High',
    0.97,
    6.8,
    'Baseline model classifies and routes tickets without generating free-form replies.',
    'cancel, order, want',
    'none',
    'In Progress'
WHERE NOT EXISTS (SELECT 1 FROM tickets WHERE message LIKE 'I want to cancel order ORD-1006%');

INSERT INTO tickets (
    customer_id, order_id, message, model_used, predicted_category, predicted_intent,
    priority, confidence, latency_ms, ai_reply, top_keywords, storage_backend, status
)
SELECT
    (SELECT id FROM customers WHERE email = 'emre.yilmaz@example.com'),
    (SELECT id FROM orders WHERE order_code = 'ORD-1007'),
    'How can I download the invoice for my CRM analytics seat pack?',
    'baseline-tfidf-logreg',
    'INVOICE',
    'get_invoice',
    'Medium',
    0.95,
    7.2,
    'Baseline model classifies and routes tickets without generating free-form replies.',
    'download, invoice, get',
    'none',
    'Resolved'
WHERE NOT EXISTS (SELECT 1 FROM tickets WHERE message LIKE 'How can I download the invoice%');
