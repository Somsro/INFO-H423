Link to the repository: https://github.com/Somsro/INFO-H423

# INFO-H423 Data Mining Project: Happy Hours Market

**Client:** Happy Hours Market (HHM), a Brussels scale-up that collects products from supermarkets shortly before they expire and sells them at a discount through a mobile app with 20+ pickup points.
**Goal:** use HHM's supply, order and product data to reduce unsold products and grow sales.

## Overview

The solution is one reproducible pipeline, from HHM's raw data to an interactive dashboard for the operations team. A shared **data cleaning and validation** step produces trusted tables that three workstreams build on:

| Workstream | Question for HHM | Main outputs |
|---|---|---|
| **WS3 – Daily sales forecasting** | What will sell tomorrow, and at which level is the forecast reliable? | LightGBM forecasts at city and pickup-point level, compared with simple baselines; effect of hot deals |
| **WS5 – Customer behaviour** | Who are our customers, who is about to leave, and what will they buy next? | 6 customer segments, churn risk per customer, next-category and next-product predictions |
| **WS6 – Products bought together** | Which products should be shown side by side? | Validated association rules, a companions lookup, and daily "rescue pairings" for products about to expire |

## How it fits together

```
data/raw/  ──►  cleaning_pipeline.py  ──►  data/processed/  ──►  Dagster (WS3, WS5, WS6)  ──►  data/output/  ──►  Streamlit dashboard
(HHM files)     (cleaning + checks)        (clean tables)        (one asset group each)         (results)           (dashboard/)
```

**Run order:**

1. Place HHM's files in `data/raw/` (not included in the repository, see *Confidentiality*).
2. Run the cleaning: `uv run python src/cleaning_pipeline.py`.
3. Run the pipeline: `dg dev`, then **Materialize all** at http://localhost:3000.
4. Open the dashboard: `uv run streamlit run dashboard/Home.py`, then go to http://localhost:8501.

Detailed setup instructions are in *Getting started* below.

## Repository structure

| Path | Content |
|---|---|
| `src/cleaning_pipeline.py` | Data cleaning, standardisation and quality checks |
| `src/config.py` | Shared data paths and calendar settings |
| `src/INFO_H423/defs/` | Dagster assets, one folder per workstream |
| `dashboard/` | Streamlit dashboard: one page per workstream |
| `data/` | Raw, processed and output data (git-ignored) |

## Confidentiality

The data is HHM's private data, provided for this project only. It is not stored in this repository (`data/` is git-ignored), must not be republished in any form, and must be deleted at the end of the project. The dashboard runs locally only.

## Getting started

### Installing dependencies

**Option 1: uv**

Ensure [`uv`](https://docs.astral.sh/uv/) is installed following their [official documentation](https://docs.astral.sh/uv/getting-started/installation/).

Create a virtual environment, and install the required dependencies using _sync_:

```bash
uv sync
```

Then, activate the virtual environment:

| OS | Command |
| --- | --- |
| MacOS/Linux/WSL | ```source .venv/bin/activate``` |
| Windows | ```.venv\Scripts\activate``` |

**Option 2: pip**

Install the python dependencies with [pip](https://pypi.org/project/pip/):

```bash
python3 -m venv .venv
```

Then activate the virtual environment:

| OS | Command |
| --- | --- |
| MacOS/Linux/WSL | ```source .venv/bin/activate``` |
| Windows | ```.venv\Scripts\activate``` |

Install the required dependencies:

```bash
pip install -e ".[dev]"
```

### Run the cleaning pipeline
Place the data in folder root/data/raw then run:

```bash
python src/cleaning_pipeline.py
```

This saves the cleaned data into data/processed, these files are mandatory for th dagster pipeline.

### Running Dagster

Start the Dagster UI web server:

```bash
dg dev
```

Open http://localhost:3000 in your browser to see the project.


### Running the dashboard

The dashboard reads the files produced by the Dagster pipeline (`data/output/`), so run the pipeline first. Then, in a second terminal:

```bash
uv run streamlit run dashboard/Home.py
```

Open http://localhost:8501. The Home page shows which result files are available and when they were last updated. The dashboard runs locally only (see `.streamlit/config.toml`); do not deploy it to a public host, since it displays confidential data.
 

# Data Cleaning & Validation Pipeline (`cleaning_pipeline.py`)

This document describes the five cleaned Parquet datasets produced by `cleaning_pipeline.py`, explains the purpose and business meaning of every column in each file, and summarizes the empirical findings deduced from the pipeline's validation and statistical-impact checks.

---

## 1. Output Files Overview

| Dataset | Output File | Rows | Columns | Primary / Natural Key | Date Coverage |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **Product References** | `product_references_final.parquet` | 63,947 | 15 | `ean_code_clean` | Static catalog |
| **Customer Orders** | `customer_orders_final.parquet` | 967,415 | 43 | Line-item (`order_id` + item/SKU) | `2024-12-02` $\rightarrow$ `2026-08-31` |
| **Product Snapshots** | `product_snapshots_final.parquet` | 2,977,828 | 35 | `(snapshot_date, shop_branch, sku)` | `2024-01-01` $\rightarrow$ `2026-08-31` |
| **Product Top** | `product_top_final.parquet` | 1,899,325 | 5 | `(snapshot_date, ean_code_clean)` | `2024-01-01` $\rightarrow$ `2026-08-31` |
| **Pickup Point Daily** | `pickup_point_daily_final.parquet` | 351,912 | 13 | `(order_date, pick_up_date, pickup_point, shop_branch)` | `2024-12-02` $\rightarrow$ `2026-08-31` |

---

## 2. File Schemas & Column Dictionary

### 2.1 `product_references_final.parquet` (63,947 rows $\times$ 15 columns)
Canonical product catalog deduplicated on cleaned barcodes (`ean_code_clean`) with standardized units and concept-level mode imputations.

| Column | Type | Description & Why It Is There |
| :--- | :--- | :--- |
| `ean_code_clean` | `String` | Standardized digit-only barcode after collapsing leading-zero duplicates (49 collapsed). Primary key for catalog joins. |
| `ean_type` | `String` | Barcode classification (`standard_gtin`, `variable_weight_or_plu`, `internal_vrac`) used to identify fixed vs. scale/bulk items. |
| `product_concept` | `String` | High-level product concept (3,382 unique values). Used for concept-level imputation and dense category rollups. |
| `main_category` | `String` | Standardized product department/category, imputed by `product_concept` mode where missing. |
| `bio` | `Boolean` | Organic certification flag (`True`/`False`), imputed by `product_concept` mode where missing. |
| `unit` | `String` | Standardized measurement unit (`g`, `kg`, `l`, `pc`) mapped from raw variants (`gr`, `grammes`, `litre`, `pièce`, etc.). |
| `unit_quantity` | `Float64` | Numeric package size/weight in `unit`, imputed via concept mode to enable unit-price and pack-size features. |
| `main_category_was_null` | `Boolean` | Audit flag preserving whether `main_category` was originally null before imputation. |
| `bio_was_null` | `Boolean` | Audit flag preserving whether `bio` was originally null before imputation. |
| `unit_was_null` | `Boolean` | Audit flag preserving whether `unit` was originally null before imputation. |
| `unit_quantity_was_null` | `Boolean` | Audit flag preserving whether `unit_quantity` was originally null before imputation. |
| `main_category_imputed` | `Boolean` | `True` when `main_category` was null and successfully filled via `product_concept` mode. |
| `bio_imputed` | `Boolean` | `True` when `bio` was null and successfully filled via `product_concept` mode. |
| `unit_imputed` | `Boolean` | `True` when `unit` was null and successfully filled via `product_concept` mode. |
| `unit_quantity_imputed` | `Boolean` | `True` when `unit_quantity` was null and successfully filled via `product_concept` mode. |

---

### 2.2 `customer_orders_final.parquet` (967,415 rows $\times$ 43 columns)
Transaction-level customer order lines enriched with catalog attributes, top-product spotlight indicators, disambiguated item keys, and row-level Data Quality (`dq_*`) flags.

| Column | Type | Description & Why It Is There |
| :--- | :--- | :--- |
| `user_id` | `String` | Unique anonymized customer identifier (1,000 customers) for Workstream 5 retention, RFM, and churn modeling. |
| `order_id` | `String` | Unique basket/order identifier (141,153 orders) used to reconstruct multi-item baskets in Workstream 6. |
| `order_datetime` | `Datetime` | Exact timestamp when the order was placed (timezone-normalized UTC naive). |
| `order_date` | `Date` | Calendar date extracted from `order_datetime` for daily demand aggregation and joins to `product_top`. |
| `pick_up_date` | `Date` | Scheduled customer pickup date; used to measure lead time and validate against `order_date`. |
| `timeslot` | `String` | Normalized pickup time window string for operational/fulfillment analysis. |
| `pickup_point` | `String` | Anonymized pickup location ID (24 points) where the customer collects the order. |
| `shop_branch` | `String` | Anonymized fulfilling store/branch ID (226 branches) linking orders to store inventory snapshots. |
| `sku` | `String` | Batch/lot-level stock keeping unit (373,117 unique order SKUs) linking specific lots to `product_snapshots`. |
| `ean_code` | `String` | Original raw barcode from the order feed, retained for lineage/auditability. |
| `ean_digits` | `String` | Digits-only stripped version of `ean_code` used during barcode repair and matching. |
| `ean_code_clean` | `String` | Canonical barcode aligned with `product_references_final` (zero-padded or repaired where verified). |
| `ean_fix_rule` | `String` | Audit tag recording how `ean_code_clean` was resolved (`exact`, `drop_last`, `drop_first`, `prepend_zero`, or `unmatched`). |
| `ean_type` | `String` | Barcode format type (`standard_gtin`, `variable_weight_or_plu`, `internal_vrac`). |
| `mining_item_id` | `String` | **Primary item-level key** (39,118 unique items). Equals `ean_code_clean` for unambiguous standard GTINs, or `ean_code_clean::<folded_name>` for PLU/vrac/conflicting-name codes so distinct items never collide. |
| `product_name` | `String` | Raw product description on the order line. |
| `product_concept` | `String` | Standardized product concept (3,382 concepts) coalesced from raw data and `product_references_final`. |
| `main_category` | `String` | Product category enriched from `product_references_final` for category-level demand and affinity features. |
| `bio` | `Boolean` | Organic flag enriched from `product_references_final` to capture customer dietary/sustainability preferences. |
| `unit` | `String` | Standardized measurement unit (`g`, `kg`, `l`, `pc`) enriched from `product_references_final`. |
| `unit_quantity` | `Float64` | Numeric pack quantity/weight enriched from `product_references_final`. |
| `main_category_imputed` | `Boolean` | Indicates whether the joined `main_category` came from concept-mode imputation. |
| `bio_imputed` | `Boolean` | Indicates whether the joined `bio` flag came from concept-mode imputation. |
| `unit_imputed` | `Boolean` | Indicates whether the joined `unit` came from concept-mode imputation. |
| `unit_quantity_imputed` | `Boolean` | Indicates whether the joined `unit_quantity` came from concept-mode imputation. |
| `quantity` | `Float64` | Number of units ordered on this line. |
| `old_price` | `Float64` | Reference/original retail price before discount. |
| `new_price` | `Float64` | Actual discounted price paid by the customer. |
| `date_type` | `String` | Shelf-life regime: `DLC` (*Date Limite de Consommation* — strict safety use-by date) or `DDM` (*Date de Durabilité Minimale* — best-before date sellable up to 90 days post-expiry). |
| `expiry_date` | `Date` | Product expiration date on the lot; combined with `order_date` to compute remaining shelf life (`days_to_expiry`). |
| `is_regular_client` | `Boolean` | Flag indicating whether the customer is marked as a regular/recurring client at order time. |
| `is_top_on_order_day` | `Boolean` | `True` if `ean_code_clean` was featured as a top/spotlight deal (`is_top == True`) on `order_date` (114,043 lines). |
| `has_conflicting_names` | `Boolean` | `True` if `ean_code_clean` appears with multiple distinct folded product names lacking a shared 4+ letter word token (1.76% of order rows). |
| `is_reused_code_ambiguous` | `Boolean` | `True` if the barcode is variable-weight/PLU, spans multiple `product_concept`s, or has conflicting names (14.07% of order rows). |
| `dq_missing_pickup_point` | `Boolean` | DQ flag: `pickup_point` is null (0 rows). |
| `dq_bad_quantity` | `Boolean` | DQ flag: `quantity` is null or $\le 0$ (0 rows). |
| `dq_bad_price` | `Boolean` | DQ flag: `new_price` or `old_price` is null or $< 0$ (0 rows). |
| `dq_zero_or_missing_old_price` | `Boolean` | DQ flag: `old_price <= 0` (131 rows); guards against division-by-zero when calculating discount rates. |
| `dq_price_increased` | `Boolean` | DQ flag: `new_price > old_price` where `old_price > 0` (rare edge cases where discounted price exceeds reference price). |
| `dq_pickup_before_order` | `Boolean` | DQ flag: `pick_up_date < order_date` (chronological anomaly check). |
| `dq_expired_at_order` | `Boolean` | DQ flag: `expiry_date < order_date` (68,927 rows — predominantly valid DDM items within the 90-day post-expiry window). |
| `dq_unmatched_ean` | `Boolean` | DQ flag: `ean_code_clean` did not match any record in `product_references_final` (3 rows). |
| `has_hard_dq_issue` | `Boolean` | Rollup flag combining severe structural defects (`dq_bad_quantity`, `dq_bad_price`, `dq_pickup_before_order`, `dq_unmatched_ean`, `dq_missing_pickup_point` — 3 rows total). |

---

### 2.3 `product_snapshots_final.parquet` (2,977,828 rows $\times$ 35 columns)
Daily store-branch inventory and sell-through snapshots (Brussels perimeter) enriched with catalog attributes, top-product status, disambiguated `mining_item_id`, and stock-reconciliation flags.

| Column | Type | Description & Why It Is There |
| :--- | :--- | :--- |
| `snapshot_date` | `Date` | Date of the daily inventory snapshot (`2024-01-01` $\rightarrow$ `2026-08-31`). |
| `scan_date` | `Date` | Date the batch/lot was scanned into the anti-waste inventory system. |
| `expiry_date` | `Date` | Lot expiration date; used to track shelf-life pressure (`expiry_date - snapshot_date`). |
| `shop_branch` | `String` | Store branch identifier (226 branches). |
| `sku` | `String` | Lot-level SKU; `(snapshot_date, shop_branch, sku)` uniquely identifies every row (0 duplicates). |
| `ean_code` | `String` | Raw barcode recorded in the snapshot feed. |
| `ean_digits` | `String` | Digits-only stripped version of `ean_code`. |
| `ean_code_clean` | `String` | Canonical barcode aligned with `product_references_final`. |
| `ean_fix_rule` | `String` | Indicates whether `ean_code_clean` matched `product_references_final` (`exact`) or remained `unmatched`. |
| `ean_type` | `String` | Barcode format type (`standard_gtin`, `variable_weight_or_plu`, `internal_vrac`). |
| `mining_item_id` | `String` | Disambiguated item identifier matching `customer_orders_final` for item-level demand/supply alignment. |
| `product_name` | `String` | Raw product description in the snapshot feed. |
| `category` | `String` | Original category string from the snapshot source table. |
| `product_concept` | `String` | Standardized product concept joined from `product_references_final`. |
| `main_category` | `String` | Standardized category coalesced from `product_references_final` and raw snapshot `category`. |
| `bio` | `Boolean` | Organic flag joined from `product_references_final`. |
| `unit` | `String` | Standardized measurement unit joined from `product_references_final`. |
| `unit_quantity` | `Float64` | Numeric pack quantity/weight joined from `product_references_final`. |
| `main_category_imputed` | `Boolean` | Indicates whether `main_category` was concept-imputed in the reference catalog. |
| `bio_imputed` | `Boolean` | Indicates whether `bio` was concept-imputed in the reference catalog. |
| `unit_imputed` | `Boolean` | Indicates whether `unit` was concept-imputed in the reference catalog. |
| `unit_quantity_imputed` | `Boolean` | Indicates whether `unit_quantity` was concept-imputed in the reference catalog. |
| `date_type` | `String` | Shelf-life regime (`DLC` vs. `DDM`). |
| `origin_quantity` | `Float64` | Initial lot quantity when first introduced into the system. |
| `quantity_put_on_sale_start_of_day` | `Float64` | Available stock on offer at the start of `snapshot_date` (censors observed demand when zero/low). |
| `quantity_sold` | `Float64` | Units sold during `snapshot_date`. |
| `quantity_end_sales` | `Float64` | Unsold units remaining at the end of `snapshot_date` (waste/carryover indicator). |
| `unit_weight` | `Float64` | Weight per unit for variable-weight/weighed items. |
| `old_price` | `Float64` | Original reference price on `snapshot_date`. |
| `new_price` | `Float64` | Discounted selling price on `snapshot_date`. |
| `is_top` | `Boolean` | `True` if `ean_code_clean` was spotlighted in `product_top_final` on `snapshot_date` (32,492 rows). |
| `was_in_top_table` | `Boolean` | `True` if `(snapshot_date, ean_code_clean)` existed in `product_top_final` (prevents silent join misses). |
| `has_conflicting_names` | `Boolean` | `True` if `ean_code_clean` has conflicting product names across orders (41,270 snapshot rows / 1.39%). |
| `is_reused_code_ambiguous` | `Boolean` | `True` if the barcode is PLU/variable-weight, multi-concept, or name-conflicting (18.12% of snapshot rows). |
| `dq_inv_mismatch` | `Boolean` | DQ flag: $|\text{start\_of\_day} - (\text{sold} + \text{end\_sales})| > 10^{-6}$ (3,547 rows / 0.12%). |

---

### 2.4 `product_top_final.parquet` (1,899,325 rows $\times$ 5 columns)
Daily promotional/spotlight indicator table deduplicated on `(snapshot_date, ean_code_clean)`.

| Column | Type | Description & Why It Is There |
| :--- | :--- | :--- |
| `snapshot_date` | `Date` | Calendar date of the promotional/top listing. |
| `ean_code_clean` | `String` | Standardized barcode joined to `product_references_final` (329 duplicate pairs collapsed). |
| `is_top` | `Boolean` | `True` if the barcode was marked as a featured/hot deal on `snapshot_date` (17,026 rows; nulls filled as `False`). |
| `is_top_was_null` | `Boolean` | Audit flag (`True` on the 0.89% of raw rows where `is_top` was originally null before defaulting to `False`). |
| `was_in_top_table` | `Boolean` | Constant `True` marker used during left joins to confirm the `(snapshot_date, ean_code_clean)` pair was tracked. |

---

### 2.5 `pickup_point_daily_final.parquet` (351,912 rows $\times$ 13 columns)
Pre-aggregated daily demand and fulfillment table grouped by `(order_date, pick_up_date, pickup_point, shop_branch)` for Workstream 3 capacity/pickup forecasting and Workstream 5/operational routing.

| Column | Type | Description & Why It Is There |
| :--- | :--- | :--- |
| `order_date` | `Date` | Date orders were placed. |
| `pick_up_date` | `Date` | Scheduled date for customer collection. |
| `pickup_point` | `String` | Pickup location identifier (24 unique pickup points). |
| `shop_branch` | `String` | Fulfilling store branch identifier (226 unique branches). |
| `order_lines` | `UInt32` | Total number of order line items for the group. |
| `unique_orders` | `UInt32` | Distinct `order_id` count (basket volume) for the pickup point and branch pair. |
| `unique_customers` | `UInt32` | Distinct `user_id` count active on that date/location pair. |
| `regular_client_lines` | `UInt32` | Count of order lines placed by regular clients (`is_regular_client == True`). |
| `total_quantity` | `Float64` | Total item units ordered. |
| `total_revenue` | `Float64` | Sum of realized revenue ($\sum \text{quantity} \times \text{new\_price}$). |
| `total_gross_value` | `Float64` | Sum of pre-discount retail value ($\sum \text{quantity} \times \text{old\_price}$). |
| `top_product_lines` | `UInt32` | Count of order lines involving a spotlighted top product (`is_top_on_order_day == True`). |
| `avg_discount_rate` | `Float64` | Value-weighted discount rate $(\text{total\_gross\_value} - \text{total\_revenue}) / \text{total\_gross\_value}$ (null when gross value $\le 0$). |

---

## 3. Deductions & Interpretation from the Validation Checks

### 3.1 Key Integrity & Cross-Table Coverage (`CHECK 1` & `CHECK 2`)
* **Zero primary-key duplication across all 5 outputs:** `references` (`ean_code_clean`), `top` (`snapshot_date, ean_code_clean`), `snapshots` (`snapshot_date, shop_branch, sku`), and `pickup_daily` (`order_date, pick_up_date, pickup_point, shop_branch`) all have **0 duplicate keys**, guaranteeing safe 1-to-1 and many-to-1 joins without row explosion.
* **Near-complete cross-table alignment:**
  * **99.96%** of order SKUs (`372,972 / 373,117`) appear in `product_snapshots_final.parquet`.
  * **99.96%** of `(order_date, ean_code_clean)` pairs (`460,254 / 460,440`) match `(snapshot_date, ean_code_clean)` in `product_snapshots_final.parquet`.
  * Only **3 order rows** out of 967,415 (`0.0003%`) have an unmatched EAN (`has_hard_dq_issue == True`).
* **Date horizon asymmetry to respect in modeling:** `snapshots` and `top` span **January 1, 2024 to August 31, 2026** (32 months), whereas `orders` and `pickup_daily` span **December 2, 2024 to August 31, 2026** (21 months). Any joint order-snapshot model must filter snapshots to `>= 2024-12-02` so pre-December 2024 days are not misread as zero-order days.

### 3.2 Workstream Readiness Findings (`CHECK 3`)
* **Workstream 3 (Sales & Inventory Forecasting):**
  * Inventory conservation ($\text{start} = \text{sold} + \text{end}$) holds on **99.88%** of snapshot rows; only **3,547 rows (0.12%)** have an inventory reconciliation discrepancy (`dq_inv_mismatch`).
  * `is_top` spotlighting is highly concentrated and impactful: only **1.09%** of snapshot rows (`32,492 / 2,977,828`) carry `is_top == True`, yet those featured items account for **11.79%** of all customer order lines (`114,043 / 967,415`)—indicating strong promotional lift or merchandising concentration on top deals.
* **Workstream 5 (Customer Behavior & Retention):**
  * The order dataset tracks **1,000 unique customers** placing **141,153 orders** (~141 orders per customer on average) across **24 pickup points** and **226 shop branches**, with **0 missing `pickup_point` values**.
* **Workstream 6 (Market-Basket Mining):**
  * **90.0% of all baskets** (`127,017 / 141,153` orders) contain **2 or more line items**, providing rich co-occurrence density for association rules and item embeddings.
  * Disambiguating reused/variable-weight barcodes expands **3,382 `product_concept`s** into **39,118 distinct `mining_item_id`s**, preventing unrelated items that share a PLU or reused EAN from being falsely bundled together.

### 3.3 Shelf-Life & Expiry Regime (`DLC` vs. `DDM`)
* **73.4% of order lines (`710,302`) are `DLC` (use-by)** with a median remaining shelf life of **1.0 day** (`med_days_to_exp = 1.0`) and virtually zero past-expiry sales (`45` rows total), confirming rapid same-day/next-day clearance of fresh perishables.
* **26.6% of order lines (`257,113`) are `DDM` (best-before)** with a median remaining shelf life of **77.0 days**, and **68,882 lines (`7.10%` of all orders, `27.56%` of baskets)** are sold **0 to 90 days past their DDM date**. This is **material ($\ge 5\%$)** and valid under Belgian/HHM anti-waste rules—models must keep these rows and distinguish `date_type` + `days_to_expiry` rather than treating `expiry_date < order_date` as an error.

### 3.4 Statistical Impact of Data Uncertainties (`CHECK 4`)
* **Negligible issues ($<0.5\%$ — safe to keep as-is or drop trivially):**
  * Hard DQ issues (`0.00%`), `old_price <= 0` (`0.01%` rows / `131` lines), `new_price > old_price` (`0.00%`), `DLC` past expiry (`0.00%`), `DDM > 90d` past expiry (`0.02%`), missing `main_category` on orders (`0.04%`), snapshot inventory mismatch (`0.12%`), negative `quantity_sold` (`0.01%`), and `bio_imputed` (`0.16%` of order volume).
* **Minor issues ($0.5\%$–$5\%$ — keep with explicit flags):**
  * `has_conflicting_names` affects **1.76%** of order rows (`16,996` lines across `10.98%` of baskets) and **1.39%** of snapshot rows (`41,270` rows). Already resolved at the item level by `mining_item_id`.
  * Missing `unit_quantity` on orders (`0.50%`), zero start-of-day stock in snapshots (`1.24%` of rows, `0.00%` of sold quantity — important to filter or mask when estimating true unconstrained demand), and `main_category_imputed` (`1.09%` of order rows).
* **Material factors ($\ge 5\%$ — must be handled explicitly in feature engineering):**
  * **`is_reused_code_ambiguous` (`14.07%` of order rows, `20.85%` of order revenue, `50.39%` of baskets, and `18.12%` of snapshot rows):** Driven primarily by `variable_weight_or_plu` (`122,531` order lines) and `internal_vrac` (`53,184` order lines) barcodes. Downstream models **must group by `mining_item_id` or `product_concept` instead of raw `ean_code_clean`**, and pass `is_reused_code_ambiguous` as a feature rather than filtering out those rows.
  * **`DDM` sold 0–90 days past expiry (`7.10%` of order rows, `6.19%` of revenue, `27.56%` of baskets):** Retain in all workstreams and model using `date_type` and `days_to_expiry`.
  * **Catalog unit/pack-size imputation (`unit_imputed` on `6.19%` of order rows; `unit_quantity_imputed` on `12.21%` of order rows / `11.50%` of order quantity):** Keep the `unit_imputed` and `unit_quantity_imputed` flags as model covariates whenever using price-per-kg/liter or pack-size features.


## 4. Output from cleaning pipeline

```
================ STEP 1: STANDARDIZE & PROFILE ================

--- Profile: REFERENCES (RAW STANDARDIZED) ---
Rows: 63,997 | Columns: 6 | Exact duplicates: 0
  - ean_code                             String                 nulls:          0 ( 0.00%)
  - product_concept                      String                 nulls:          0 ( 0.00%)
  - main_category                        String                 nulls:      2,736 ( 4.28%)
  - bio                                  Boolean                nulls:      2,523 ( 3.94%)
  - unit                                 String                 nulls:     16,249 (25.39%)
  - unit_quantity                        Float64                nulls:     15,839 (24.75%)

--- Profile: ORDERS (RAW STANDARDIZED) ---
Rows: 967,415 | Columns: 16 | Exact duplicates: 0
  - user_id                              String                 nulls:          0 ( 0.00%)
  - order_id                             String                 nulls:          0 ( 0.00%)
  - order_datetime                       Datetime(time_unit='us', time_zone=None) nulls:          0 ( 0.00%)
  - pick_up_date                         Date                   nulls:          0 ( 0.00%)
  - timeslot                             String                 nulls:          0 ( 0.00%)
  - pickup_point                         String                 nulls:          0 ( 0.00%)
  - sku                                  String                 nulls:          0 ( 0.00%)
  - ean_code                             String                 nulls:          0 ( 0.00%)
  - product_name                         String                 nulls:          0 ( 0.00%)
  - quantity                             Float64                nulls:          0 ( 0.00%)
  - old_price                            Float64                nulls:          0 ( 0.00%)
  - new_price                            Float64                nulls:          0 ( 0.00%)
  - date_type                            String                 nulls:          0 ( 0.00%)
  - expiry_date                          Date                   nulls:          0 ( 0.00%)
  - shop_branch                          String                 nulls:          0 ( 0.00%)
  - is_regular_client                    Boolean                nulls:          0 ( 0.00%)

--- Profile: SNAPSHOTS (RAW STANDARDIZED) ---
Rows: 2,977,828 | Columns: 16 | Exact duplicates: 0
  - sku                                  String                 nulls:          0 ( 0.00%)
  - quantity_sold                        Float64                nulls:          0 ( 0.00%)
  - unit_weight                          Float64                nulls:          0 ( 0.00%)
  - new_price                            Float64                nulls:          0 ( 0.00%)
  - old_price                            Float64                nulls:          0 ( 0.00%)
  - quantity_end_sales                   Float64                nulls:          0 ( 0.00%)
  - origin_quantity                      Float64                nulls:          0 ( 0.00%)
  - quantity_put_on_sale_start_of_day    Float64                nulls:          0 ( 0.00%)
  - shop_branch                          String                 nulls:          0 ( 0.00%)
  - expiry_date                          Date                   nulls:          0 ( 0.00%)
  - scan_date                            Date                   nulls:          0 ( 0.00%)
  - ean_code                             String                 nulls:          0 ( 0.00%)
  - snapshot_date                        Date                   nulls:          0 ( 0.00%)
  - product_name                         String                 nulls:          0 ( 0.00%)
  - date_type                            String                 nulls:          0 ( 0.00%)
  - category                             String                 nulls:          0 ( 0.00%)

--- Profile: PRODUCT_TOP (RAW STANDARDIZED) ---
Rows: 1,899,654 | Columns: 3 | Exact duplicates: 0
  - snapshot_date                        Date                   nulls:          0 ( 0.00%)
  - ean_code                             String                 nulls:          0 ( 0.00%)
  - is_top                               Boolean                nulls:     16,954 ( 0.89%)

================ STEP 2: EAN NORMALIZATION ================
Zero-padded duplicate EANs collapsed in references: 49
Verified orphan order EANs repaired: 0
Top product table rows: 1,899,654 -> 1,899,325 unique (snapshot_date, ean_code_clean) | is_top==True: 17,026
References unique ean_code_clean: 63,997 -> 63,947
Orders ean_fix_rule counts:
 shape: (2, 2)
┌──────────────┬────────┐
│ ean_fix_rule ┆ count  │
│ ---          ┆ ---    │
│ str          ┆ u32    │
╞══════════════╪════════╡
│ unmatched    ┆ 3      │
│ exact        ┆ 967412 │
└──────────────┴────────┘
Orders ean_type counts:
 shape: (3, 2)
┌────────────────────────┬────────┐
│ ean_type               ┆ count  │
│ ---                    ┆ ---    │
│ str                    ┆ u32    │
╞════════════════════════╪════════╡
│ standard_gtin          ┆ 791700 │
│ variable_weight_or_plu ┆ 122531 │
│ internal_vrac          ┆ 53184  │
└────────────────────────┴────────┘

================ STEP 3: ENRICH REFERENCES & IMPUTE ================
  - main_category    imputed:  2,615 | remaining nulls:    103
  - bio              imputed:  2,410 | remaining nulls:     95
  - unit             imputed: 15,469 | remaining nulls:    746
  - unit_quantity    imputed: 14,913 | remaining nulls:    892

================ STEP 4 & 5: DISAMBIGUATE NAMES, TOP & PICKUP POINTS ================
Orders with has_conflicting_names == True: 16996
Orders with is_reused_code_ambiguous == True: 136147
Distinct mining_item_id values: 39118
Orders marked is_top_on_order_day == True: 114043
Snapshots marked is_top == True: 32492

=== PICKUP POINT SUMMARY ===
Distinct pickup_point: 24 | Distinct shop_branch: 226
shape: (25, 6)
┌──────────────────┬──────────────────┬─────────────┬───────────────┬──────────────┬───────────┐
│ pickup_point     ┆ shop_branch      ┆ order_lines ┆ unique_orders ┆ unique_users ┆ total_qty │
│ ---              ┆ ---              ┆ ---         ┆ ---           ┆ ---          ┆ ---       │
│ str              ┆ str              ┆ u32         ┆ u32           ┆ u32          ┆ f64       │
╞══════════════════╪══════════════════╪═════════════╪═══════════════╪══════════════╪═══════════╡
│ 1a1c842a643d33ce ┆ a5a5c77a53f3bd84 ┆ 10683       ┆ 5718          ┆ 136          ┆ 14443.0   │
│ 142edab1280b2246 ┆ a5a5c77a53f3bd84 ┆ 10390       ┆ 5943          ┆ 116          ┆ 14899.0   │
│ 2542941672fd21b8 ┆ a5a5c77a53f3bd84 ┆ 8696        ┆ 5021          ┆ 102          ┆ 12373.0   │
│ b3233bd3323f1aee ┆ a5a5c77a53f3bd84 ┆ 7905        ┆ 4091          ┆ 101          ┆ 10157.0   │
│ 48db013424cf43ec ┆ a5a5c77a53f3bd84 ┆ 7808        ┆ 4106          ┆ 72           ┆ 11189.0   │
│ …                ┆ …                ┆ …           ┆ …             ┆ …            ┆ …         │
│ 2e815a32c23cc1e2 ┆ 681c112345a19fa2 ┆ 4723        ┆ 2897          ┆ 96           ┆ 7755.0    │
│ 142edab1280b2246 ┆ 8fbf3758005e6c86 ┆ 4674        ┆ 2759          ┆ 100          ┆ 7840.0    │
│ c725efe5d28aff6d ┆ 681c112345a19fa2 ┆ 4616        ┆ 2691          ┆ 85           ┆ 8718.0    │
│ 1a1c842a643d33ce ┆ 5105f1d7f3858094 ┆ 4485        ┆ 2719          ┆ 104          ┆ 5444.0    │
│ 2542941672fd21b8 ┆ 8fbf3758005e6c86 ┆ 4477        ┆ 2724          ┆ 92           ┆ 7651.0    │
└──────────────────┴──────────────────┴─────────────┴───────────────┴──────────────┴───────────┘

Order date range: 2024-12-02 -> 2026-08-31
Snapshot date range: 2024-01-01 -> 2026-08-31

DQ summary:
shape: (1, 10)
┌──────────────┬──────────────┬───────────┬────────────────┬───┬──────────────────┬───────────────┬──────────────────────┬───────────────┐
│ total_orders ┆ bad_quantity ┆ bad_price ┆ zero_old_price ┆ … ┆ expired_at_order ┆ unmatched_ean ┆ missing_pickup_point ┆ hard_dq_issue │
│ ---          ┆ ---          ┆ ---       ┆ ---            ┆   ┆ ---              ┆ ---           ┆ ---                  ┆ ---           │
│ u32          ┆ u32          ┆ u32       ┆ u32            ┆   ┆ u32              ┆ u32           ┆ u32                  ┆ u32           │
╞══════════════╪══════════════╪═══════════╪════════════════╪═══╪══════════════════╪═══════════════╪══════════════════════╪═══════════════╡
│ 967415       ┆ 0            ┆ 0         ┆ 131            ┆ … ┆ 68927            ┆ 3             ┆ 0                    ┆ 3             │
└──────────────┴──────────────┴───────────┴────────────────┴───┴──────────────────┴───────────────┴──────────────────────┴───────────────┘

Saved final cleaned datasets:
 - /mnt/c/Users/denis/Codes/INFO-H423/data/processed/product_references_final.parquet
 - /mnt/c/Users/denis/Codes/INFO-H423/data/processed/customer_orders_final.parquet
 - /mnt/c/Users/denis/Codes/INFO-H423/data/processed/product_snapshots_final.parquet
 - /mnt/c/Users/denis/Codes/INFO-H423/data/processed/product_top_final.parquet
 - /mnt/c/Users/denis/Codes/INFO-H423/data/processed/pickup_point_daily_final.parquet

================ CHECK 1: FILE PRESENCE & SHAPES ================
  - references     (product_references_final.parquet):     63,947 rows x 15 cols
  - orders         (customer_orders_final.parquet):    967,415 rows x 43 cols
  - snapshots      (product_snapshots_final.parquet):  2,977,828 rows x 35 cols
  - top            (product_top_final.parquet):  1,899,325 rows x  5 cols
  - pickup_daily   (pickup_point_daily_final.parquet):    351,912 rows x 13 cols

================ CHECK 2: KEY UNIQUENESS & OVERLAPS ================
  - references duplicate ean_code_clean: 0
  - top duplicate (snapshot_date, ean_code_clean): 0
  - snapshots duplicate (snapshot_date, shop_branch, sku): 0
  - pickup_point_daily duplicate keys: 0
  - order SKUs present in snapshots: 372,972 / 373,117
  - order (date, ean) pairs matching snapshots: 460,254 / 460,440

================ CHECK 3: WORKSTREAM READINESS CHECKS ================
  - snapshots is_top==True rows: 32,492 / 2,977,828
  - orders is_top_on_order_day==True rows: 114,043 / 967,415
  - snapshot rows with start != sold + end: 3,547
  - unique customers (user_id): 1,000 | unique orders: 141,153
  - unique pickup_point: 24 | unique shop_branch: 226
  - pickup_point_daily rows: 351,912 | null pickup_point rows in orders: 0
  - baskets with >=2 lines: 127,017 / 141,153 (90.0%)
  - distinct mining_item_id: 39,118 | distinct product_concept: 3,382
  - orders with has_conflicting_names==True: 16,996 / 967,415 (1.76%)
  - snapshots with has_conflicting_names==True: 41,270 / 2,977,828 (1.39%)

  Expiry window summary by date_type:
shape: (2, 7)
┌───────────┬────────┬──────────────────────┬───────────────────────────┬─────────────────┬─────────────────┬─────────────────┐
│ date_type ┆ rows   ┆ past_expiry_at_order ┆ more_than_90d_past_expiry ┆ min_days_to_exp ┆ med_days_to_exp ┆ max_days_to_exp │
│ ---       ┆ ---    ┆ ---                  ┆ ---                       ┆ ---             ┆ ---             ┆ ---             │
│ str       ┆ u32    ┆ u32                  ┆ u32                       ┆ i64             ┆ f64             ┆ i64             │
╞═══════════╪════════╪══════════════════════╪═══════════════════════════╪═════════════════╪═════════════════╪═════════════════╡
│ DDM       ┆ 257113 ┆ 68882                ┆ 173                       ┆ -1831           ┆ 77.0            ┆ 9160            │
│ DLC       ┆ 710302 ┆ 45                   ┆ 1                         ┆ -357            ┆ 1.0             ┆ 2920            │
└───────────┴────────┴──────────────────────┴───────────────────────────┴─────────────────┴─────────────────┴─────────────────┘

================ CHECK 4: STATISTICAL IMPACT OF UNCERTAINTIES ================

--- 4A. ORDERS UNCERTAINTY EXPOSURE (WS3, WS5, WS6) ---
Uncertainty / Flag               |  Rows % |   Qty % |   Rev % | Baskets % | Verdict
------------------------------------------------------------------------------------------------------------
Hard DQ issues (unmatched/bad)   |   0.00% |   0.00% |   0.00% |     0.00% | NEGLIGIBLE (<0.5%)
Zero/missing old_price           |   0.01% |   0.02% |   0.00% |     0.09% | NEGLIGIBLE (<0.5%)
Price increased (new > old)      |   0.00% |   0.00% |   0.01% |     0.02% | NEGLIGIBLE (<0.5%)
DLC sold past expiry (<0d)       |   0.00% |   0.00% |   0.00% |     0.03% | NEGLIGIBLE (<0.5%)
DDM sold >90d past expiry        |   0.02% |   0.02% |   0.02% |     0.12% | NEGLIGIBLE (<0.5%)
DDM sold 0..90d past expiry      |   7.10% |   7.99% |   6.19% |    27.56% | MATERIAL (>=5% - handle explicitly)
Conflicting names on EAN         |   1.76% |   1.60% |   1.56% |    10.98% | MINOR (<5% - safe with flags)
Reused/PLU/ambiguous EAN         |  14.07% |  13.38% |  20.85% |    50.39% | MATERIAL (>=5% - handle explicitly)
Missing main_category on order   |   0.04% |   0.04% |   0.04% |     0.29% | NEGLIGIBLE (<0.5%)
Missing unit_quantity on order   |   0.50% |   0.43% |   0.61% |     3.29% | MINOR (<5% - safe with flags)

--- 4B. SNAPSHOTS UNCERTAINTY EXPOSURE (WS3 AVAILABILITY & SELL-THROUGH) ---
Snapshot Uncertainty               |  Rows % | Sold Qty % | Start Qty % | Verdict
------------------------------------------------------------------------------------------------------
Inventory diff (start != sold+end) |   0.12% |      0.28% |       0.21% | NEGLIGIBLE (<0.5%)
Negative quantity_sold             |   0.01% |     -0.00% |       0.01% | NEGLIGIBLE (<0.5%)
Zero start-of-day stock            |   1.24% |      0.00% |       0.00% | MINOR (<5% - safe with flags)
Absent from product_top table      |   0.00% |      0.00% |       0.00% | NEGLIGIBLE (<0.5%)
Reused/PLU/ambiguous EAN           |  18.12% |     14.20% |       2.97% | MATERIAL (>=5% - handle explicitly)

--- 4C. CATALOG IMPUTATION IMPACT WEIGHTED BY ORDER VOLUME ---
  - main_category_imputed   : catalog= 4.09% | order_rows= 1.09% | order_qty= 1.07% -> MINOR (<5% - safe with flags)
  - bio_imputed             : catalog= 3.77% | order_rows= 0.16% | order_qty= 0.16% -> NEGLIGIBLE (<0.5%)
  - unit_imputed            : catalog=24.19% | order_rows= 6.19% | order_qty= 5.84% -> MATERIAL (>=5% - handle explicitly)
  - unit_quantity_imputed   : catalog=23.32% | order_rows=12.21% | order_qty=11.50% -> MATERIAL (>=5% - handle explicitly)
```


# Workstream 5: Customer Behaviour (Segmentation, Churn & Next-Purchase)

**Pipeline Module:** `src/INFO_H423/defs/ws5/assets.py`


## 1. Overview

Workstream 5 transforms cleaned order lines and product catalog metadata into actionable customer intelligence. It is orchestrated as a 4-asset **Dagster** pipeline that outputs Parquet deliverables:

1. **Order Enrichment (`ws5_orders_enriched`)**: Joins order lines with deduplicated EAN product references and computes line-level anti-waste indicators.

2. **Customer Segmentation (`ws5_user_segments`)**: Segments customers into $k = 6$ behavioral personas using K-Means.

3. **Churn Prediction (`ws5_churn_predictions`)**: Evaluates rolling 45-day churn models using cadence-drift features (`delay_zscore`), tunes the F1-optimal probability threshold, and scores active users.

4. **Next-Purchase Prediction (`ws5_next_purchase_predictions`)**: Runs a dual-engine recommender combining a Sequential Random Forest (macro-categories) and a Time-Decayed TF-IDF User-kNN (active product concepts).

## 2. Pipeline Architecture & Outputs

```
FILES["orders"] + FILES["references"]
                 │
                 ▼
      [ws5_orders_enriched] ──► data/processed/ws5/orders_enriched.parquet
                 │
                 ├──► [ws5_user_segments] ──► data/output/ws5/user_segments.parquet
                 │             │
                 │             ├──► [ws5_churn_predictions] ─────────► output/ws5/churn_predictions.parquet
                 │             └──► [ws5_next_purchase_predictions] ─► output/ws5/next_purchase_predictions.parquet

```

### Generated Deliverables

| Asset Name | Output Path | Granularity | Key Output Columns | 
| ----- | ----- | ----- | ----- | 
| `ws5_orders_enriched` | `clean/ws5/orders_enriched.parquet` | 1 row / order line | `main_category`, `product_concept`, `bio`, `line_spend`, `discount_rate`, `shelf_life_days` | 
| `ws5_user_segments` | `output/ws5/user_segments.parquet` | 1 row / `user_id` | `cluster` ($0 \dots 5$), RFM metrics, anti-waste ratios, `primary_pickup_point`, `is_regular_flag` | 
| `ws5_churn_predictions` | `output/ws5/churn_predictions.parquet` | 1 row / `user_id` | `churn_probability`, `predicted_churn`, `churn_risk_tier`, `delay_zscore`, `avg_days_between_orders` | 
| `ws5_next_purchase_predictions` | `output/ws5/next_purchase_predictions.parquet` | 1 row / `user_id` | `top1_next_category`, `top3_next_categories`, `top1_next_concept`, `top3_next_concepts` | 

## 3. Methodology & Feature Engineering

### A. Order Enrichment (`ws5_orders_enriched`)

* **EAN Left Join**: Deduplicates the reference catalog on `ean_code_clean` and performs a left join with orders.

* **Line-Level Anti-Waste Features**:

  * `line_spend`: $\text{new\_price} \times \text{quantity}$

  * `discount_rate`: $\text{clip}\left(\frac{\text{old\_price} - \text{new\_price}}{\text{old\_price}}, 0, 1\right)$

  * `shelf_life_days`: Remaining shelf life at pickup ($\text{expiry\_date} - \text{pick\_up\_date}$)

  * `is_dlc` & `is_bio`: Binary indicators for short-date DLC products and Bio items.

### B. Customer Segmentation (`ws5_user_segments`)

* **Features (10 per customer)**:

  * *RFM & Tenure (5)*: `recency_days`, `total_orders`, `monetary_total`, `avg_basket`, `tenure_days`

  * *Anti-Waste & Product Habits (4)*: `avg_discount_rate`, `avg_shelf_life_days`, `dlc_ratio`, `bio_ratio`

  * *Logistics Footprint (1)*: `nb_pickup_points`

* **Preprocessing**: Applies $\log(1 + x)$ (`log1p`) to the 5 RFM/tenure features (preserving zeros for single-order customers), followed by Z-score standardization (`StandardScaler`).

* **Model & Validation**: `K-Means` ($k = 6$, `n_init=20`), selected across $k \in \{2 \dots 7\}$ via the Inertia (SSE) elbow and Silhouette score. The app's `is_regular_client` flag is intentionally excluded from training and used after as an external check (`pct_regular_app`).

### Customer Personas & Cluster Profiles (`k = 6`)

The K-Means segmentation (`1,000` users total) splits the customer base into **4 highly loyal active cores** (`90%+` validated as regular app users by the external audit column `pct_regular_app`) and **2 lapsed/one-off trial segments** (`0.0%` regular app users):

| Cluster | Persona Name | Share (`n`) | Recency | Avg Orders | Total Spend | Avg Basket | Avg Discount | Avg Shelf Life | Bio Share | Regular App Audit | Behavioral Interpretation |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **3** | **Frequent Big Basket** | **34.9%** (`349`) | **14.3 d** | 156.3 | **€4,067.7** | **€29.3** | 42.0% | 50.5 d | 9.7% | **90.8%** | Highest revenue contributors; very recent, frequent, large baskets. |
| **5** | **Frequent Small Basket** | **35.9%** (`359`) | 44.3 d | 163.5 | €2,236.8 | €15.2 | **44.7%** | 24.5 d | 7.4% | **93.0%** | Largest segment; high order count with smaller baskets, short shelf-life items, and highest discount sensitivity. |
| **0** | **Bio Buyers** | **9.0%** (`90`) | 16.5 d | 169.0 | €3,329.4 | €22.1 | 42.1% | 40.1 d | **39.9%** | **91.1%** | Highly active regulars with a preference for (`bio`) products (`4x` higher than other clusters). |
| **4** | **Highest Fequency Clients** | **7.1%** (`71`) | 27.6 d | **174.0** | €3,026.3 | €18.6 | 43.6% | 36.6 d | 11.3% | **94.4%** | Highest average order frequency and highest external regular client rate (`94.4%`). |
| **1** | **Short DLC Trialists** | **9.0%** (`90`) | 309.7 d | 2.3 | €52.9 | €23.3 | **45.1%** | **22.6 d** | 8.5% | **0.0%** | Early trialists who bought high discount, short shelf-life items some times. |
| **2** | **Long Shelf Life Buyers** | **4.1%** (`41`) | 215.4 d | 3.4 | €100.9 | **€32.0** | 39.9% | **126.6 d** | 8.9% | **0.0%** | Occasional large basket buyers focused on long shelf-life products (`126.6 d`). |

> **External Audit Validation:** Although `is_regular_client` was deliberately excluded from clustering features to prevent label leakage, it cleanly separates active loyal segments (`90.8%–94.4%`) from churned trial segments (`0.0%`).

### C. 45-Day Churn Prediction (`ws5_churn_predictions`)

* **Features (17 total)**: Adds 7 dynamic cadence and momentum features to the customer profile:

  * *Short-Term Momentum*: `orders_last_30d`, `orders_last_60d`, `recent_activity_ratio`

  * *Personal Cadence & Drift*: `avg_days_between_orders`, `std_days_between_orders`, `relative_delay`, and:
    

    $$
    \text{delay\_zscore} = \frac{\text{recency\_days} - \text{avg\_days\_between\_orders}}{\text{std\_days\_between\_orders}}
    $$

    
    *(Negative values indicate a customer ahead of their usual buying cycle, positive values measure delay in standard deviations.)*

* **Leak-Free Rolling Snapshot Protocol**:

  * Generates **6 historical snapshots** spaced 45 days apart. At each cutoff $t_k$, features are computed strictly from orders $\le t_k$ for active users ($\text{recency\_days} \le 90$), and the binary target observes whether zero orders occur in $(t_k, t_k + 45\text{ days}]$.

  * Evaluated via 5-fold **`StratifiedGroupKFold` grouped by `user_id`** so no customer appears in both Train and Test folds.

* **Model Selection & Threshold Tuning**: Compares `Decision Tree`, `Logistic Regression (L2 with arcsinh)`, `Random Forest`, and **`HistGradientBoosting`**. The winning model's probability threshold is tuned on Out-Of-Fold predictions to maximize **F1-score**, classifying users into `Low`, `Medium`, and `High` ($\ge 0.60$) risk tiers.

### D.Next-Purchase Prediction (`ws5_next_purchase_predictions`)

Evaluated on a strict temporal holdout split ($T_0 = \text{max\_date} - 45\text{ days}$) against first future baskets:

1. **Macro-Category (`Sequential Random Forest`)**:

   * Trained on mature customers ($\text{cum\_orders} \ge 3$) using calendar context (`order_weekday`, `order_month`, `days_since_prev_order`), cumulative category spend shares (`cat_*`), and **short-term 3-basket momentum** (`recent3_cat_*`).

   * Achieves **\~73.5% Top-3 Category Accuracy**, outperforming the `GaussianNB` baseline.

2. **Product Concept (`Time-Decayed Repeat + IDF User-kNN`)**:

   * Builds a sparse user-concept affinity matrix with **30-day exponential half-life decay** weighted by $1 + \ln(1 + \text{qty})$.

   * Combines personal repeat affinity ($\alpha = 0.85$) with TF-IDF cosine collaborative filtering ($k = 30$ mature neighbors, co-purchase shrinkage $\beta = 3.0$) and applies a **30-day active catalog mask** to filter out discontinued items.

   * Achieves **\~64.2% Concept Hit Rate @3**.


# Note idée Robin
### Daily sailes forecasting :
- utiliser le fait de rajouter is_top parameter dans les features pour voir si ca améliore les résultats. (jointure (EAN, date) entre product_top et pickup_point_order).
- Ne pas interpeter 0 ventes = 0 demande à cause d'un manque de stock -> parametre is_out_of_stock dans les features ?
- Y a des features qui sont impossible pour nous d'analyser (genre si le produit est en promo (enft peut etre que si pour ça), si le produit est en haut de la liste, comparer le prix actuel avec le prix moyen des produits similaire, etc...). 
- Does HHM knows if product are in hot deal for tmrw or the actual day ? L'assumption va faire si hot deal est un feature pour le jour actuel ou bien si ça peut aider pour le lendemain.   
- Choice of model : local or global.  
Local model : one model per product -> can be a problem for new products since it requires lot of data of that specific product. Solution : could go to lower granularity such as product category. but it would bring a heavy assumption that clients strictly buy off product_category rather than the brand.  
Global model : one model for all products with LightGBM so we could work with products individually. For ex if there is a new product at a pickup point, we could use the info's of how this product sold in the past in other pickup points.That allows to not make the assumption that clients will buy anything as long as it's in a product category (for ex a client does not care if it's knorr, as long as it's in the same category he would buy it. + other problem : why would he choose knorr over another brand ? how to predict his choice ?).  
Cons of LightGBM : struggle with trends extrapolation. But we could use a hybrid model with LightGBM and Prophet to capture trends. prophet predicts trend and seasonality, give the prediction to LightGBM as a feature.
- Faire une comparaison entre lightGBM et juste moyenne des 4 derniers jours ou moyenne mobile sur 7 jours (prendre la moyenne des 4 derniers mercredi pour predict le mercredi prochain par exemple). Comme ça on sait si le modele est vrm utile ou pas.
- Assumption : Si il n'y a eu aucune vente d'un produit dans aucun pickup point, c'est que la ville était fermée. (donc on ne dit pas qu'on a vendu 0 produit alors que en fait c'était fermé, comme ça le model ne va pas apprendre que 0 vente = 0 demande). Par contre, si y a eu au moins 1 vente dans un pick up, on les suppose tous ouverts. (c'est qd mm une heavy assumption mais on est obligé de faire ça vu qu'on a pas d'info sur les jours de fermeture).
- Assumption : on suppose que le stock est commun entre les pickup points. Donc si il y a eu une vente de ce produit dans un pickup point, c'est que le stock était != 0. (fact_availability met on_sale = True si le start_stock > 0, or c'est pas une condition suffisante car certains produits ont été vendu dans fact_sales alors que le start_stock = 0). Donc j'ai fait en sorte de garder les lignes dans fact_sales même si le start_stock = 0.
- Faut faire gaffe que si le remaining stock == 0 alors qu'au début on avait du stock, ça limite nos vente qu'on peut interpreter comme une demande nulle. Or si on avait + de stock peut etre on aurait vendu plus.
- Granularité city x product_concept far better than pickup point x product_concept. So instead we train a model on the 1st granularity and then we calculate the share of each pickup point.
- If at least of product of a product_concept is "on top", then we consider the whole product_concept as "on top". (it is too big of an assumption to have the same logic for main_category because it is too broad).
- A product_concept is considered "is_top" True if at least 1 product of this product_concept has is_top True.
- The test set is the newest of the data. So if there is a product_concept that was never sold before, the model will struggle to predict it.
- On supprime 4 pickup points (cf9122e336ffe78c, be903990255560d6, f46feb23542f588a et b73fc63876e68b0b), soit fermé définitivement (> 20mois n'ont plus rien vendu), soit ils ne vendent pas bcp (150 lignes en 6mois), sur 24 pickup points c'est ok. (handmade checking)
- Mapping pickup_point_hash -> int :
pickup_point	pickup_point_hash
1	142edab1280b2246
2	88a117b70eadde69
3	092a6887b4c84db6
4	0e7ecfc90eb1dd42
5	18a21561ec87a9b3
6	1a1c842a643d33ce
7	2542941672fd21b8
8	2e815a32c23cc1e2
9	48db013424cf43ec
10	545ae77e2a832964
11	78a2806cc9346b6e
12	b3233bd3323f1aee
13	c725efe5d28aff6d
14	cbcb62162e461101
15	f8aa98ac894848ac
16	588107787914e4be
17	f4be5324d14ecdea
18	921c577da2e00dc7
19	b230cb3e84c725e3
20	213485bdd1fef517
- Holidays : taken from the package holidays in belgium.
- School_holidays : taken from official belgium school holidays in Bruxelles.
- If a bio label for a product is missing, we consider it as not bio (about 7% of the products have a missing bio label).
- Peut etre ne pas compter comme une erreur le fait d'avoir forecast x unité de tel produit alors que le produit n'est pas en vente le lendemain. On suppose donc qu'on a acces a l'info de si le produit sera en vente le lendemain ou pas.
- lags dans feature.py : build_feature (granularité PP x concept) ça prend les lags en lignes alors que build_city_feature (city x concept) ça prend les lags en jour fixes.
- if at least 1 ean of a product_concept is on_top, all of the product_concepts will be.

### Workstream 3, forecasting daily sales

- `ws3_prelim_explore.py` : Explore the data. It allows us to understand reccurent paterns in the data in order to design the features. For example, there is always a drop in sales around july so month could be interesting to use as feature.

- `prepare.py` : Creates table fact_sales, fact_availability, dim_product, dim_pickup_point.

Here is a summary of the tables created in `prepare.py`:

| File (table) | Source | Attributes |
|---|---|---|
| `dim_pickup_point` | `pickup_point_daily_final` (`pickup_point`, `pick_up_date`) | `pickup_point`: integer ID assigned by first sale date, then pickup-point hash.<br>`pickup_point_hash`: original pickup-point hash. Permanently closed pickup points are excluded. |
| `dim_product` | `product_references_final` (`ean_code_clean`, `product_concept`, `main_category`, `bio`) | `ean_code`: EAN code stored as a string.<br>`product_concept`: product concept.<br>`main_category`: product's main category.<br>`bio`: whether the product is organic; missing values are treated as `False`. |
| `fact_availability` | `product_snapshots_final` (`snapshot_date`, `ean_code_clean`, `quantity_put_on_sale_start_of_day`, `quantity_end_sales`, `is_top`) | `date`: snapshot date.<br>`ean_code`: product EAN code.<br>`on_sale`: `True` when the aggregated start-of-day stock is greater than zero. Stock is treated as shared across pickup points.<br>`stock_start`: total quantity put on sale at the start of the day, aggregated across snapshots.<br>`stock_end`: total quantity remaining at the end of sales, aggregated across snapshots.<br>`is_top`: whether the product is marked as a top product in the snapshots. |
| `fact_sales` | `customer_orders_final` (`pick_up_date`, `pickup_point`, `ean_code_clean`, `quantity`, data-quality flags) and `dim_pickup_point` | `date`: pickup date.<br>`pickup_point`: integer pickup-point ID from `dim_pickup_point`.<br>`ean_code`: product EAN code.<br>`units`: total quantity sold for this date, pickup point, and EAN code. Rows flagged with data-quality issues and sales from excluded pickup points are omitted. |



- `panel.py` : Create panels with the form (pickup_point, date, level, units_sold). It used the tables `fact_sales`, `fact_availability`, `dim_product` et `dim_pickup_point` created earlier. When `units` = 0, it always means that the `product_concept` was available but did not sell. This is due to the fact that in case a product_concept was not on sale (or the pickup points are closed), the line was not added. `is_open` = False quand aucun des pickup points n'ont fait de vente. (Implication : si tout les pickup points sont fermés sauf 1, on considère quand même que tout les pickup points sont ouverts. C'est un heavy assumption mais on est obligé pour pas que le modele voit units_sold = 0 --> demande = 0).  


- Compute the baselines.
1. `naive`: the series’ most recent value.
2. `snaive`: the value 6 observations earlier.
3. `k_average`: the mean of the last 7 observations.
4. `ma4`: the mean of values 6, 12, 18, and 24 observations earlier—the last four cycles with season=6.   

---------------
Backtest results for pickup point x product concept :

| Model | WAPE | Bias (%) | MASE | Origins |
|---|---:|---:|---:|---:|
| `k_average` | 1.383005 | 0.000227 | NaN | 515 |
| `ma4` | 1.450494 | 0.003853 | NaN | 515 |
| `naive` | 1.488698 | -0.000172 | NaN | 515 |
| `snaive` | 1.55204 | 0.001238 | NaN | 515 |

1.38 is the score to beat.  

--------
Backtest results for city x product concept

| Model | WAPE | Bias (%) | MASE | Origins |
|---|---:|---:|---:|---:|
| `k_average` | 0.709783 | -0.000473 | NaN | 515 |
| `ma4` | 0.807051 | -0.000672 | NaN | 515 |
| `naive` | 0.763267 | -0.000397 | NaN | 515 |
| `snaive` | 0.935558 | -0.000209 | NaN | 515 |

0.709 is the score to beat

- `feature.py` : Create features for two different models, one designed for pickup point level and the other for city scale.
1. Pickup point level: Lags use previous rows of each pickup-point/concept series, and rolling means use calendar-day windows. Calendar features and `is_top` are also added.
2. City level: `units_lag_1` uses the previous open city day, while `units_lag_7`, `units_lag_14`, and `units_lag_28` use calendar-day offsets. The model also gets city-wide context and the number of concept observations in the last 28 days, along with calendar features and `is_top`.

The generated Parquet files contain the following columns.  
`pickup_point`, `product_concept`, and `date` identify a row, and `units` is the target; these are not input features. A "**---**" means it is not in it.

| Column | PP x concept model | City x concept model | Description |
|---|---|---|---|
| `pickup_point` | Identifier | — | Pickup-point ID. |
| `product_concept` | Identifier | Identifier | Product concept being forecast. |
| `date` | Identifier | Identifier | Date of the target observation. |
| `units` | Target | Target | Units sold for the pickup point and concept, or for the whole city and concept. |
| `units_lag_1` | Feature | Feature | Previous panel observation for the pickup point and concept; previous open city day for the city model. |
| `units_lag_7` | Feature | Feature | PP model: value 7 panel observations earlier. City model: value 7 calendar days earlier. |
| `units_lag_14` | Feature | Feature | PP model: value 14 panel observations earlier. City model: value 14 calendar days earlier. |
| `units_lag_28` | Feature | Feature | PP model: value 28 panel observations earlier. City model: value 28 calendar days earlier. |
| `units_mean_7d` | Feature | Feature | Mean units over the preceding 7 calendar days, excluding the current date. |
| `units_mean_28d` | Feature | Feature | Mean units over the preceding 28 calendar days, excluding the current date. |
| `n_days_on_sale_28d` | — | Feature | Number of days with an observation for the concept in the preceding 28 calendar days. |
| `city_total_lag_1` | — | Feature | Total city units on the previous open city day. |
| `city_total_mean_7d` | — | Feature | Mean total city units over the preceding 7 calendar days, excluding the current date. |
| `weekday` | Feature | Feature | Day of the week. |
| `month` | Feature | Feature | Month of the year. |
| `is_public_holiday` | Feature | Feature | Whether the date is a public holiday. |
| `is_school_holiday` | Feature | Feature | Whether the date falls during a school holiday. |
| `is_top` | Feature | Feature | `True` if at least one EAN belonging to the concept is marked as top on that date. |



- `forecasting.py` : It first split the data such that 80% is used for training and the rest 20% is used for testing. It is a chonolical split, so the test set is the most recent 20% of the data. Then it trains a LightGBM model and makes predictions on the test set using a horizon of 1. The reason of horizon = 1 is due to the fact that knowing the previous day greatly helped the model to predict. That measure couldn't be known for horizon > 1. The feature importance (defined by the gain) is plotted and saved in the output folder. It shows that the means as well as is_top are the most important feature. To measure more accurately the effect of is_top, comparaison is made between two predictions with the same features except for is_top. It shows that is_top increase the prediction of units by about 1 unit. The biggest effect is for product_concept that are predicted to sell 0 units, it increase the prediction to 1 units for almost all of them.
Finally, it evaluates the WAPE for different granularities explained with a following example.  

For the same day:
| Pickup point | Concept | Actual | Predicted |
|---|---|---:|---:|
| A | Bread | 100 | 90 |
| A | Milk | 0 | 10 |
| B | Bread | 50 | 55 |
| B | Milk | 0 | 0 |

WAPE is calculated as:

$$
\operatorname{WAPE}
=
\frac{\sum_i |\text{actual}_i - \text{predicted}_i|}
     {\sum_i |\text{actual}_i|}
$$

In the examples below, aggregation happens before calculating WAPE. The grouping also includes the date.

- **PP x concept x date**: No aggregation.  
  Total absolute error: $10 + 10 + 5 + 0 = 25$.  
  WAPE: $25 / 150 \approx 16.7\%$.

- **PP x date**: Sum concepts for each pickup point and date. A has actual `100` and predicted `100`; B has actual `50` and predicted `55`.  
  WAPE: $5 / 150 \approx 3.3\%$.

- **Concept x date**: Sum pickup points for each concept and date. Bread has actual `150` and predicted `145`; milk has actual `0` and predicted `10`.  
  WAPE: $(5 + 10) / 150 = 10\%$.

- **City x date**: Sum all pickup points and concepts for each date. The city total is actual `150` and predicted `155`.  
  WAPE: $5 / 150 \approx 3.3\%$.


Here is a summary of the results:

| Features used to train | Evaluation level | WAPE |
|---|---|---:|
| PP features | Pickup point x concept | 1.5093 |
| PP features | Pickup point | 0.3464 |
| PP features | Product concept | 0.7631 |
| PP features | Whole city | 0.1484 |
| City features | Product concept | 0.6746 |
| City features | Whole city | 0.1159 |


# Workstream 6: Products Bought Together (Association Rules)

**Pipeline Modules:** `src/INFO_H423/defs/ws6/assets.py`, `src/INFO_H423/defs/ws6/rescue.py` (Dagster group `ws6`)

## 1. Overview

Workstream 6 finds which products customers buy together, so HHM can show them side by side in the app. It turns validated association rules into two operational outputs:

1. **Companions lookup**: for each product type, the products most often bought with it.
2. **Rescue pairings**: for products about to expire, an in-stock complementary product to display next to them.

## 2. Pipeline & Outputs

```
customer_orders_final ─► ws6_order_lines ─► ws6_baskets ─┬─► ws6_validation (time-split check)
                                                         └─► ws6_rules ─► ws6_companions ─► ws6_companions_tagged
product_snapshots_final ─► ws6_daily_stock ──────────────────────────────────────────────────────┐
                                                                     ws6_companions_tagged ─► ws6_rescue_pairings
```

| Asset | Output (`data/output/`) | Content |
|---|---|---|
| `ws6_validation` | `ws6_validation.parquet` | Rules mined before 2026-03-01, re-measured on later orders |
| `ws6_rules` | `ws6_rules.parquet` | Final rules: support, confidence, lift, leverage, number of baskets |
| `ws6_companions_tagged` | `ws6_companions_tagged.parquet` | Item → companion lookup, tagged `complement` or `variant` |
| `ws6_rescue_pairings` | `ws6_rescue_pairings.parquet` | Per day: at-risk products with their top-3 in-stock complements |

## 3. Methodology

### A. Data preparation
* Input: the cleaned orders. Baskets = `order_id`; items = `product_concept` (main level), `mining_item_id` (product level) or `main_category`.
* Lines with bad quantities are removed. 8,181 lines (0.8%) are the same product bought from several batches in one order and are counted once per basket.
* Checks: 3 unmatched EANs, 0 concept label variants after case/accent folding. A sensitivity run excluding ambiguous barcodes (`is_reused_code_ambiguous`, present in 50% of baskets) gave the same top rules.

### B. Mining
* **FP-Growth** (`mlxtend`) rather than Apriori: identical itemsets, but no candidate generation and only two passes over the data, which suits ~127k multi-item baskets and thousands of items.
* Rules filtered on support, confidence, **lift** (strength beyond chance) and a minimum of 30 supporting baskets.

### C. Validation and tuning
Rules are mined on orders before 2026-03-01 and re-measured on later orders. A rule "holds" if its lift stays above 1. Thresholds were tuned on the trade-off between **coverage** (product types with at least one companion) and **reliability** (% of rules that hold):

| Min support | Min lift | Rules | Product types covered | % holding on later data |
|---|---|---|---|---|
| 0.01 | 1.2 | 82 | 24 | 100 |
| 0.005 | 1.2 | 481 | 64 | 100 |
| 0.0005 | 1.2 | 8,262 | 457 | 93.9 |
| 0.00025 | 1.2 | 13,315 | 683 | 90.8 |
| **0.00025** | **1.5** | **8,402** | **668** | **93.1** |
| 0.00025 | 2.0 | 3,764 | 632 | 94.8 |

**Final settings:** min support 0.00025, min lift 1.5, min confidence 0.05, min 30 baskets, pairs only (triples multiplied the rules without adding much beyond the pairs they contain).

### D. Findings
* Ranking by lift surfaces niche pairs (e.g. tofu → seitan, cat food → cat treats); ranking by leverage surfaces frequent strong pairs. Both are shown in the dashboard.
* Many top rules link **variants of the same product** (pop-corn / pop-corn sucré, vin rosé / vin blanc). These are tagged `variant` (same head word) and excluded from display suggestions. They suggest the concept level is sometimes too fine, which relates to WS8 (taxonomy).

### E. Rescue pairings
* A product is **at risk** when it is in stock with 0–1 days of sale left. DLC products can be sold until their date; DDM products until 90 days after it (per the project brief).
* Its suggested companions are complementary product types (lift ≥ 2) of its own product type, provided at least one product of that type is in stock that same day.
* On the last day of data: **1,001 at-risk products, 785 with a suggestion, covering 93.2% of at-risk stock.**

## 4. Limitations
* 1,000 customers and orders from December 2024 only; rules reflect these customers.
* Stock is summed over all shop branches ("available somewhere in Brussels").
* No brand field exists, so no brand-level rules (e.g. a specific biscuit brand → a specific candy brand).
* Suggestions are based on past co-purchases; their real effect should be measured with an A/B test.


# Use of AI
- calendar.parquet
- baselines
- plots
- streamlit dashboard implementations
- ws6_rescue_pairings, ws6_daily_stock
- several support functions
- various sections of the readme

