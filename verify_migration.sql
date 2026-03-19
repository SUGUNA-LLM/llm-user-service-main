-- verify_migration.sql
-- Run this AFTER `alembic upgrade head` to confirm schema is correct.

-- 1) Verify users columns exist
SELECT column_name, data_type, is_nullable, column_default
FROM information_schema.columns
WHERE table_name = 'users'
  AND column_name IN (
    'subscription',
    'req_used_today',
    'req_reset_at',
    'token_used_month',
    'token_reset_at',
    'plan_started_at',
    'plan_expires_at'
  )
ORDER BY column_name;

-- 2) Verify tables exist
SELECT table_name
FROM information_schema.tables
WHERE table_schema = 'public'
  AND table_name IN ('subscriptions', 'payments', 'token_usage')
ORDER BY table_name;

-- 3) Verify indexes exist
SELECT tablename, indexname, indexdef
FROM pg_indexes
WHERE schemaname = 'public'
  AND indexname IN (
    'idx_sub_user_id',
    'idx_pay_user_id',
    'idx_pay_order_id',
    'idx_tok_user_date'
  )
ORDER BY indexname;

-- 4) Verify unique constraints exist
SELECT conname, contype, conrelid::regclass AS table_name
FROM pg_constraint
WHERE conname IN ('uq_payments_order_id', 'uq_token_usage_user_date')
ORDER BY conname;

-- 5) Verify foreign keys exist
SELECT conname, conrelid::regclass AS table_name, confrelid::regclass AS referenced_table
FROM pg_constraint
WHERE contype = 'f'
  AND conname IN (
    'fk_subscriptions_user_id_users',
    'fk_payments_user_id_users',
    'fk_token_usage_user_id_users'
  )
ORDER BY conname;

