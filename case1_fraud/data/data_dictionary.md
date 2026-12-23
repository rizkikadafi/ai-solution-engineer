# Case 1 Data Dictionary & Quality Issues

## Related Synthetic Tables (4 Tables)

### 1. `customers.csv`
| Column | Type | PII? | Description |
| --- | --- | --- | --- |
| `customer_id` | str | Pseudonymous | Primary customer identifier (`cust_0000`–`cust_0499`) |
| `signup_ts` | datetime (ISO-8601) | No | Account creation timestamp |
| `segment` | str | No | `standard` / `premium` / `new_user` |
| `account_status` | str | No | `active` / `blocked` (~5% blocked, including non-fraud KYC holds; excluded from features) |
| `email` | str | Yes (PII) | Synthetic contact email (strictly dropped before feature engineering & logs) |

### 2. `transactions.csv`
| Column | Type | PII? | Description |
| --- | --- | --- | --- |
| `transaction_id` | str | No | Transaction identifier |
| `customer_id` | str | Pseudonymous | Foreign key (contains ~1.5% missing & ~2% whitespace/uppercase issues) |
| `event_ts` | datetime (ISO-8601) | No | Transaction timestamp (raw CSV rows intentionally shuffled) |
| `amount` | float | No | Transaction amount (contains ~0.5% negative invalid amounts) |
| `channel` | str | No | `web` / `mobile` / `pos` |
| `promo_code` | str | No | Optional promotion code |
| `is_confirmed_fraud` | int (0/1) | No | Ground-truth reviewed label (~3.5% positive rate) |

### 3. `device_logins.csv`
| Column | Type | PII? | Description |
| --- | --- | --- | --- |
| `login_id` | str | No | Login event identifier |
| `customer_id` | str | Pseudonymous | Foreign key |
| `login_ts` | datetime (ISO-8601) | No | Login timestamp |
| `device_id` | str | Quasi-ID | Device fingerprint |
| `login_success` | int (0/1) | No | Whether login succeeded (`1`) or failed (`0`) |
| `ip_address` | str | Yes (PII) | Synthetic IPv4 (hashed via `hash_ip_address` / dropped before modeling) |

### 4. `promotions.csv`
| Column | Type | PII? | Description |
| --- | --- | --- | --- |
| `promo_code` | str | No | Promotion code |
| `discount_pct` | float | No | Discount percentage |
| `max_uses_per_customer` | int | No | Intended redemption limit |
| `is_high_risk_campaign` | int (0/1) | No | Flag indicating high-abuse acquisition campaign |

## Documented Data-Quality Issues & Mitigations
1. **Missing & inconsistent `customer_id`**: Canonicalized with `.strip().lower()`; rows with null `customer_id` are dropped and counted in cleaning stats.
2. **Duplicate events (~2% in transactions & logins)**: Removed deterministically by `transaction_id` / `login_id` prior to velocity calculations.
3. **Invalid negative amounts (~0.5%)**: Filtered (`amount > 0`) during preprocessing.
4. **Out-of-order rows**: Explicitly sorted by `(customer_id, event_ts, transaction_id)` before computing point-in-time windows.
5. **Blocked accounts != confirmed fraud**: `account_status` is excluded from features so legitimate KYC-blocked accounts are not conflated with confirmed fraud.
