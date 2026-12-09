import re
import unicodedata
from pathlib import Path
import polars as pl

DATA_DIR = Path("./data")
OUT_DIR = Path("./output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PATHS = {
    "references": DATA_DIR / "product_reference.parquet",
    "orders": DATA_DIR / "customer_orders_2024-01_2026-08.parquet",
    "snapshots": DATA_DIR / "product_snapshots_bruxelles_2024-01_2026-08.parquet",
    "top": DATA_DIR / "product_top_bruxelles_2024-01_2026-08.parquet",
}

FILES = {
    "references": OUT_DIR / "product_references_final.parquet",
    "orders": OUT_DIR / "customer_orders_final.parquet",
    "snapshots": OUT_DIR / "product_snapshots_final.parquet",
    "top": OUT_DIR / "product_top_final.parquet",
    "pickup_daily": OUT_DIR / "pickup_point_daily_final.parquet",
}


# =====================================================================
# STEP 1: SCHEMA & TYPE STANDARDIZATION
# =====================================================================

def to_snake_case(col: str) -> str:
    """
    Convert a string to snake_case, removing special characters and extra spaces.
    """
    cleaned = (
        col.strip()
        .lower()
        .replace("(t/f)", "")
        .replace("/", "_")
        .replace("-", "_")
    )
    return "_".join(part for part in cleaned.split() if part)


def normalize_column_names(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Normalize column names of a LazyFrame to snake_case, with specific corrections for known typos.
    """
    rename_map = {}
    for col in lf.collect_schema().names():
        target = to_snake_case(col)
        if target == "expiricy_date":
            target = "expiry_date"
        elif target == "regular_client":
            target = "is_regular_client"
        rename_map[col] = target
    return lf.rename(rename_map)


def parse_bool_expr(col_name: str, schema: pl.Schema) -> pl.Expr:
    """
    Parse a column as boolean, handling various representations of true/false values.
    """
    dt = schema.get(col_name)
    if dt == pl.Boolean:
        return pl.col(col_name)
    if dt in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64):
        return (
            pl.when(pl.col(col_name).is_null())
            .then(None)
            .otherwise(pl.col(col_name) != 0)
        )

    norm = pl.col(col_name).cast(pl.Utf8).str.strip_chars().str.to_lowercase()
    return norm.replace_strict(
        {
            "true": True, "t": True, "1": True, "yes": True, "y": True,
            "false": False, "f": False, "0": False, "no": False, "n": False,
        },
        default=None,
        return_dtype=pl.Boolean,
    )


def parse_flexible_date(col_name: str, schema: pl.Schema) -> pl.Expr:
    """
    Parse a column as date, handling various formats and representations.
    """
    dt = schema.get(col_name)
    if dt == pl.Date:
        return pl.col(col_name)
    if isinstance(dt, pl.Datetime):
        return (
            pl.col(col_name).dt.convert_time_zone("UTC").dt.date()
            if dt.time_zone
            else pl.col(col_name).dt.date()
        )

    s = pl.col(col_name).cast(pl.Utf8).str.strip_chars()
    return pl.coalesce([
        s.str.to_date(strict=False),
        s.str.strptime(pl.Date, "%Y-%m-%d", strict=False),
        s.str.strptime(pl.Date, "%d/%m/%Y", strict=False),
        s.str.strptime(pl.Date, "%Y/%m/%d", strict=False),
        s.str.to_datetime(time_zone="UTC", strict=False).dt.date(),
        s.str.to_datetime(strict=False).dt.date(),
    ])


def parse_flexible_datetime(col_name: str, schema: pl.Schema) -> pl.Expr:
    """
    Parse a column as datetime, handling various formats and representations.
    """
    dt = schema.get(col_name)
    if isinstance(dt, pl.Datetime):
        return (
            pl.col(col_name).dt.convert_time_zone("UTC").dt.replace_time_zone(None)
            if dt.time_zone
            else pl.col(col_name)
        )
    if dt == pl.Date:
        return pl.col(col_name).cast(pl.Datetime)

    s = pl.col(col_name).cast(pl.Utf8).str.strip_chars()
    return pl.coalesce([
        s.str.to_datetime(time_zone="UTC", strict=False).dt.replace_time_zone(None),
        s.str.to_datetime(strict=False),
        s.str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S", strict=False),
        s.str.strptime(pl.Datetime, "%d/%m/%Y %H:%M:%S", strict=False),
        s.str.strptime(pl.Datetime, "%Y-%m-%dT%H:%M:%S", strict=False),
    ])


def standardize_references(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Standardize the references DataFrame by normalizing column names, stripping whitespace, 
    and parsing specific columns to appropriate types.
    """
    lf = normalize_column_names(lf)
    schema = lf.collect_schema()
    text_cols = [c for c, dt in schema.items() if dt == pl.Utf8]
    lf = lf.with_columns([pl.col(c).str.strip_chars().replace("", None) for c in text_cols])
    exprs = []
    if "bio" in schema:
        exprs.append(parse_bool_expr("bio", schema).alias("bio"))
    if "unit_quantity" in schema:
        exprs.append(pl.col("unit_quantity").cast(pl.Float64, strict=False).alias("unit_quantity"))
    return lf.with_columns(exprs) if exprs else lf


def standardize_orders(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Standardize the orders DataFrame by normalizing column names, stripping whitespace,
    and parsing specific columns to appropriate types.
    """
    lf = normalize_column_names(lf)
    schema = lf.collect_schema()
    text_cols = [c for c, dt in schema.items() if dt == pl.Utf8]
    lf = lf.with_columns([pl.col(c).str.strip_chars().replace("", None) for c in text_cols])
    exprs = []
    if "order_datetime" in schema:
        exprs.append(parse_flexible_datetime("order_datetime", schema).alias("order_datetime"))
    for dcol in ["pick_up_date", "expiry_date"]:
        if dcol in schema:
            exprs.append(parse_flexible_date(dcol, schema).alias(dcol))
    for fcol in ["quantity", "old_price", "new_price"]:
        if fcol in schema:
            exprs.append(pl.col(fcol).cast(pl.Float64, strict=False).alias(fcol))
    if "is_regular_client" in schema:
        exprs.append(parse_bool_expr("is_regular_client", schema).alias("is_regular_client"))
    for loc_col in ["pickup_point", "shop_branch", "timeslot"]:
        if loc_col in schema:
            exprs.append(pl.col(loc_col).str.replace_all(r"\s+", " ").alias(loc_col))
    return lf.with_columns(exprs) if exprs else lf


def standardize_snapshots(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Standardize the snapshots DataFrame by normalizing column names, stripping whitespace,
    and parsing specific columns to appropriate types.
    """
    lf = normalize_column_names(lf)
    schema = lf.collect_schema()
    text_cols = [c for c, dt in schema.items() if dt == pl.Utf8]
    lf = lf.with_columns([pl.col(c).str.strip_chars().replace("", None) for c in text_cols])
    exprs = []
    for dcol in ["expiry_date", "scan_date", "snapshot_date"]:
        if dcol in schema:
            exprs.append(parse_flexible_date(dcol, schema).alias(dcol))
    if "is_top" in schema:
        exprs.append(parse_bool_expr("is_top", schema).alias("is_top"))
    if "shop_branch" in schema:
        exprs.append(pl.col("shop_branch").str.replace_all(r"\s+", " ").alias("shop_branch"))
    num_cols = [
        "quantity_sold",
        "unit_weight",
        "new_price",
        "old_price",
        "quantity_end_sales",
        "origin_quantity",
        "quantity_put_on_sale_start_of_day",
    ]
    for ncol in num_cols:
        if ncol in schema:
            exprs.append(pl.col(ncol).cast(pl.Float64, strict=False).alias(ncol))
    return lf.with_columns(exprs) if exprs else lf


def profile_dataframe(name: str, df: pl.DataFrame) -> None:
    """
    Print a profile summary of the DataFrame, including row and column counts,
    number of exact duplicates, and null counts for each column.
    """
    row_count = df.height
    dup_count = row_count - df.unique().height
    print(f"\n--- Profile: {name.upper()} ---")
    print(f"Rows: {row_count:,} | Columns: {df.width} | Exact duplicates: {dup_count:,}")
    for col in df.columns:
        n_null = df[col].null_count()
        pct_null = (n_null / row_count * 100) if row_count else 0.0
        print(f"  - {col:<36} {str(df[col].dtype):<22} nulls: {n_null:>10,} ({pct_null:5.2f}%)")


# =====================================================================
# STEP 2: EAN NORMALIZATION & CLASSIFICATION
# =====================================================================

def classify_ean_strict(ean_col: str) -> pl.Expr:
    """
    Classify EAN codes into categories based on their format and length.
    """
    s = pl.col(ean_col)
    length = s.str.len_chars()
    return (
        pl.when(s.str.starts_with("99999999"))
        .then(pl.lit("internal_vrac"))
        .when((length < 8) | (length > 14) | s.str.contains(r"^2[0-9]"))
        .then(pl.lit("variable_weight_or_plu"))
        .otherwise(pl.lit("standard_gtin"))
    )


def build_canonical_reference_map(refs: pl.DataFrame) -> pl.DataFrame:
    """
    Build a canonical reference map from the references DataFrame, normalizing EAN codes
    and handling zero-padding for shorter EANs.
    """
    base = (
        refs.with_columns(
            pl.col("ean_code").cast(pl.Utf8).str.replace_all(r"\D", "").alias("ean_digits")
        )
        .unique(subset=["ean_digits"], keep="first")
        .with_columns(
            (pl.lit("0") + pl.col("ean_digits")).alias("padded_zero"),
            pl.col("ean_digits").str.len_chars().alias("ean_len"),
        )
    )

    padded_lookup = base.select(
        pl.col("ean_digits").alias("padded_zero"),
        pl.col("product_concept").alias("padded_concept"),
    )

    return (
        base.join(padded_lookup, on="padded_zero", how="left")
        .with_columns(
            pl.when(
                (pl.col("ean_len") < 13)
                & pl.col("padded_concept").is_not_null()
                & (pl.col("padded_concept") == pl.col("product_concept"))
            )
            .then(pl.col("padded_zero"))
            .otherwise(pl.col("ean_digits"))
            .alias("ean_code_clean")
        )
        .with_columns(
            (pl.col("ean_code_clean") != pl.col("ean_digits")).alias("was_zero_padded")
        )
    )


def resolve_unmatched_order_eans(orders: pl.DataFrame, ref_map: pl.DataFrame) -> pl.DataFrame:
    """
    Attempt to repair unmatched EAN codes in the orders DataFrame by applying various transformation rules
    and checking against the reference map. Returns a DataFrame of repaired EANs with the applied rule.
    """
    known_eans = ref_map.select("ean_digits").unique()
    unmatched = (
        orders.join(known_eans, on="ean_digits", how="anti")
        .select("ean_digits", "product_name")
        .unique()
    )
    if unmatched.height == 0:
        return pl.DataFrame(
            schema={"ean_digits": pl.Utf8, "repaired_ean_digits": pl.Utf8, "ean_fix_rule": pl.Utf8}
        )

    candidates = unmatched.with_columns(
        pl.col("ean_digits").str.slice(0, pl.col("ean_digits").str.len_chars() - 1).alias("cand_drop_last"),
        pl.col("ean_digits").str.slice(1).alias("cand_drop_first"),
        (pl.lit("0") + pl.col("ean_digits")).alias("cand_prepend_zero"),
    )

    ref_small = ref_map.select("ean_digits", "product_concept")
    for rule, col_cand in [
        ("drop_last", "cand_drop_last"),
        ("drop_first", "cand_drop_first"),
        ("prepend_zero", "cand_prepend_zero"),
    ]:
        candidates = candidates.join(
            ref_small.rename({"ean_digits": col_cand, "product_concept": f"concept_{rule}"}),
            on=col_cand,
            how="left",
        )

    def has_word_overlap(name_col: str, concept_col: str) -> pl.Expr:
        """
        Check if there is any word overlap between the product name and the product concept.
        """
        name_tokens = pl.col(name_col).str.to_lowercase().str.extract_all(r"[a-zàâäéèêëïîôöùûüç]{4,}")
        concept_tokens = (
            pl.col(concept_col)
            .fill_null("")
            .str.to_lowercase()
            .str.extract_all(r"[a-zàâäéèêëïîôöùûüç]{4,}")
        )
        return name_tokens.list.set_intersection(concept_tokens).list.len() > 0

    return (
        candidates.with_columns(
            pl.when(pl.col("concept_drop_last").is_not_null() & has_word_overlap("product_name", "concept_drop_last"))
            .then(pl.col("cand_drop_last"))
            .when(pl.col("concept_drop_first").is_not_null() & has_word_overlap("product_name", "concept_drop_first"))
            .then(pl.col("cand_drop_first"))
            .when(pl.col("concept_prepend_zero").is_not_null() & has_word_overlap("product_name", "concept_prepend_zero"))
            .then(pl.col("cand_prepend_zero"))
            .otherwise(None)
            .alias("repaired_ean_digits"),
            pl.when(pl.col("concept_drop_last").is_not_null() & has_word_overlap("product_name", "concept_drop_last"))
            .then(pl.lit("drop_last"))
            .when(pl.col("concept_drop_first").is_not_null() & has_word_overlap("product_name", "concept_drop_first"))
            .then(pl.lit("drop_first"))
            .when(pl.col("concept_prepend_zero").is_not_null() & has_word_overlap("product_name", "concept_prepend_zero"))
            .then(pl.lit("prepend_zero"))
            .otherwise(None)
            .alias("ean_fix_rule"),
        )
        .filter(pl.col("repaired_ean_digits").is_not_null())
        .select("ean_digits", "repaired_ean_digits", "ean_fix_rule")
        .unique(subset=["ean_digits"], keep="first")
    )


# =====================================================================
# STEP 3: REFERENCE ENRICHMENT & IMPUTATION WITH FLAGS
# =====================================================================

def build_concept_mode_map(refs: pl.DataFrame, col_name: str, out_col: str) -> pl.DataFrame:
    """
    Build a mapping from product concepts to the most common value of a specified column,
    which can be used for imputation of missing values in that column.
    """
    return (
        refs.filter(pl.col("product_concept").is_not_null() & pl.col(col_name).is_not_null())
        .group_by(["product_concept", col_name])
        .agg(pl.len().alias("_cnt"))
        .sort(["product_concept", "_cnt", col_name], descending=[False, True, False])
        .unique(subset=["product_concept"], keep="first")
        .select("product_concept", pl.col(col_name).alias(out_col))
    )


def normalize_unit_expr(col_name: str) -> pl.Expr:
    """
    Normalize unit strings by stripping whitespace, converting to lowercase, and replacing
    common variations with standardized abbreviations.
    """
    u = pl.col(col_name).cast(pl.Utf8).str.strip_chars().str.to_lowercase()
    return u.replace({
        "gr": "g", "gram": "g", "grammes": "g", "grams": "g",
        "kilo": "kg", "kilos": "kg", "kilogram": "kg", "kilogrammes": "kg",
        "litre": "l", "litres": "l", "liter": "l", "liters": "l",
        "piece": "pc", "pieces": "pc", "pièce": "pc", "pièces": "pc",
        "unité": "pc", "unités": "pc", "unit": "pc", "units": "pc",
    })


def enrich_references(refs: pl.DataFrame) -> pl.DataFrame:
    """
    Enrich the references DataFrame by normalizing units, imputing missing values for
    each column based on the most common value per product concept.
    """
    refs_norm = refs.with_columns(
        pl.when(pl.col("unit").is_not_null())
        .then(normalize_unit_expr("unit"))
        .otherwise(None)
        .alias("unit")
    ).with_columns(
        pl.col("main_category").is_null().alias("main_category_was_null"),
        pl.col("bio").is_null().alias("bio_was_null"),
        pl.col("unit").is_null().alias("unit_was_null"),
        pl.col("unit_quantity").is_null().alias("unit_quantity_was_null"),
    )

    cat_mode = build_concept_mode_map(refs_norm, "main_category", "_imp_main_category")
    bio_mode = build_concept_mode_map(refs_norm, "bio", "_imp_bio")
    unit_mode = build_concept_mode_map(refs_norm, "unit", "_imp_unit")
    uqty_mode = build_concept_mode_map(refs_norm, "unit_quantity", "_imp_unit_quantity")

    return (
        refs_norm
        .join(cat_mode, on="product_concept", how="left")
        .join(bio_mode, on="product_concept", how="left")
        .join(unit_mode, on="product_concept", how="left")
        .join(uqty_mode, on="product_concept", how="left")
        .with_columns(
            pl.coalesce([pl.col("main_category"), pl.col("_imp_main_category")]).alias("main_category"),
            pl.coalesce([pl.col("bio"), pl.col("_imp_bio")]).alias("bio"),
            pl.coalesce([pl.col("unit"), pl.col("_imp_unit")]).alias("unit"),
            pl.coalesce([pl.col("unit_quantity"), pl.col("_imp_unit_quantity")]).alias("unit_quantity"),
        )
        .with_columns(
            (pl.col("main_category_was_null") & pl.col("main_category").is_not_null()).alias("main_category_imputed"),
            (pl.col("bio_was_null") & pl.col("bio").is_not_null()).alias("bio_imputed"),
            (pl.col("unit_was_null") & pl.col("unit").is_not_null()).alias("unit_imputed"),
            (pl.col("unit_quantity_was_null") & pl.col("unit_quantity").is_not_null()).alias("unit_quantity_imputed"),
        )
        .drop(["_imp_main_category", "_imp_bio", "_imp_unit", "_imp_unit_quantity"])
    )


# =====================================================================
# STEP 4 & 5: NAME CONFLICT DISAMBIGUATION + TOP PRODUCT + PICKUP POINTS
# =====================================================================

def _fold_name_str(val: str | None) -> str | None:
    """
    Normalize a product name string by removing accents, converting to lowercase, and replacing special characters.
    """
    if val is None:
        return None
    ascii_str = "".join(
        ch for ch in unicodedata.normalize("NFKD", str(val)) if not unicodedata.combining(ch)
    ).lower()
    cleaned = re.sub(r"[^a-z0-9]+", " ", ascii_str).strip()
    if not cleaned:
        return None
    return re.sub(r"([a-z])\1+", r"\1", cleaned)


def build_folded_name_lookup(df: pl.DataFrame, col_name: str = "product_name") -> pl.DataFrame:
    """
    Build a lookup DataFrame that maps distinct product names to their normalized (folded) versions.
    """
    distinct_raw = df.select(pl.col(col_name)).drop_nulls().unique()
    raw_vals = distinct_raw[col_name].to_list()
    folded_vals = [_fold_name_str(v) for v in raw_vals]
    return pl.DataFrame(
        {col_name: raw_vals, "_norm_name": folded_vals},
        schema={col_name: pl.Utf8, "_norm_name": pl.Utf8},
    )


def compute_name_conflict_map(orders: pl.DataFrame) -> pl.DataFrame:
    """
    Compute a mapping of EAN codes to a boolean flag indicating whether there are conflicting product names
    associated with the same EAN code, based on normalized product names and token overlap.
    """
    name_lookup = build_folded_name_lookup(orders, "product_name")
    valid_names = (
        orders.select("ean_code_clean", "product_name")
        .unique()
        .join(name_lookup, on="product_name", how="left")
        .filter(pl.col("_norm_name").is_not_null() & (pl.col("_norm_name") != ""))
        .select("ean_code_clean", "_norm_name")
        .unique()
    )

    n_names_map = valid_names.group_by("ean_code_clean").agg(
        pl.len().alias("_n_distinct_norm_names")
    )

    exploded_tokens = (
        valid_names.with_columns(
            pl.col("_norm_name")
            .str.extract_all(r"[a-z]{4,}")
            .list.unique()
            .alias("_token")
        )
        .explode("_token")
        .filter(pl.col("_token").is_not_null() & (pl.col("_token") != ""))
    )

    token_counts = (
        exploded_tokens.group_by(["ean_code_clean", "_token"])
        .agg(pl.len().alias("_names_with_token"))
        .group_by("ean_code_clean")
        .agg(pl.col("_names_with_token").max().alias("_max_shared_names"))
    )

    return (
        n_names_map.join(token_counts, on="ean_code_clean", how="left")
        .with_columns(
            (
                (pl.col("_n_distinct_norm_names") > 1)
                & (pl.col("_max_shared_names").fill_null(0) < 2)
            ).alias("has_conflicting_names")
        )
        .select("ean_code_clean", "has_conflicting_names")
    )


def build_clean_top_table(top_raw: pl.DataFrame, ean_lookup: pl.DataFrame) -> pl.DataFrame:
    """
    Build a cleaned top product table by normalizing EAN codes, joining with the reference map,
    and aggregating to ensure unique (snapshot_date, ean_code_clean) pairs with top product flags.
    """
    ean_map_unique = ean_lookup.select("ean_digits", "ean_code_clean").unique(subset=["ean_digits"])
    return (
        top_raw.with_columns(
            pl.col("ean_code").cast(pl.Utf8).str.replace_all(r"\D", "").alias("ean_digits")
        )
        .join(ean_map_unique, on="ean_digits", how="left")
        .with_columns(
            pl.coalesce([pl.col("ean_code_clean"), pl.col("ean_digits")]).alias("ean_code_clean")
        )
        .filter(pl.col("snapshot_date").is_not_null() & pl.col("ean_code_clean").is_not_null())
        .group_by(["snapshot_date", "ean_code_clean"])
        .agg(
            pl.col("is_top").fill_null(False).any().alias("is_top"),
            pl.col("is_top").is_null().all().alias("is_top_was_null"),
            pl.lit(True).alias("was_in_top_table"),
        )
    )


def build_pickup_point_daily(orders_clean: pl.DataFrame) -> pl.DataFrame:
    """
    Build a daily summary of pickup points from the cleaned orders DataFrame, aggregating key metrics
    such as total revenue, total quantity, and average discount rate.
    """
    return (
        orders_clean.with_columns(
            (pl.col("quantity") * pl.col("new_price")).alias("_line_revenue"),
            (pl.col("quantity") * pl.col("old_price")).alias("_line_gross_value"),
        )
        .group_by(["order_date", "pick_up_date", "pickup_point", "shop_branch"])
        .agg(
            pl.len().alias("order_lines"),
            pl.col("order_id").n_unique().alias("unique_orders"),
            pl.col("user_id").n_unique().alias("unique_customers"),
            pl.col("is_regular_client").sum().alias("regular_client_lines"),
            pl.col("quantity").sum().alias("total_quantity"),
            pl.col("_line_revenue").sum().alias("total_revenue"),
            pl.col("_line_gross_value").sum().alias("total_gross_value"),
            pl.col("is_top_on_order_day").sum().alias("top_product_lines"),
        )
        .with_columns(
            pl.when(pl.col("total_gross_value") > 0)
            .then((pl.col("total_gross_value") - pl.col("total_revenue")) / pl.col("total_gross_value"))
            .otherwise(None)
            .alias("avg_discount_rate")
        )
        .sort(["order_date", "pickup_point"])
    )


def run_cleaning() -> dict[str, pl.DataFrame]:
    """
    Run the full data cleaning pipeline, including standardization, EAN normalization, reference enrichment,
    and building the final cleaned DataFrames for references, orders, snapshots, top products, and pickup points.
    """
    print("================ STEP 1: STANDARDIZE & PROFILE ================")
    refs_raw = standardize_references(pl.scan_parquet(PATHS["references"])).collect()
    orders_raw = standardize_orders(pl.scan_parquet(PATHS["orders"])).collect()
    snaps_raw = standardize_snapshots(pl.scan_parquet(PATHS["snapshots"])).collect()
    top_raw = standardize_snapshots(pl.scan_parquet(PATHS["top"])).collect()

    profile_dataframe("references (raw standardized)", refs_raw)
    profile_dataframe("orders (raw standardized)", orders_raw)
    profile_dataframe("snapshots (raw standardized)", snaps_raw)
    profile_dataframe("product_top (raw standardized)", top_raw)

    print("\n================ STEP 2: EAN NORMALIZATION ================")
    orders_digits = orders_raw.with_columns(
        pl.col("ean_code").cast(pl.Utf8).str.replace_all(r"\D", "").alias("ean_digits")
    )
    snaps_digits = snaps_raw.with_columns(
        pl.col("ean_code").cast(pl.Utf8).str.replace_all(r"\D", "").alias("ean_digits")
    )

    ref_map = build_canonical_reference_map(refs_raw)
    print(f"Zero-padded duplicate EANs collapsed in references: {int(ref_map['was_zero_padded'].sum()):,}")

    repairs = resolve_unmatched_order_eans(orders_digits, ref_map)
    print(f"Verified orphan order EANs repaired: {repairs.height:,}")
    if repairs.height > 0:
        print(repairs)

    ean_lookup = ref_map.select(
        "ean_digits",
        "ean_code_clean",
        "product_concept",
        "main_category",
        "bio",
        "unit",
        "unit_quantity",
    )

    top_clean = build_clean_top_table(top_raw, ean_lookup)
    print(
        f"Top product table rows: {top_raw.height:,} -> {top_clean.height:,} unique (snapshot_date, ean_code_clean) | "
        f"is_top==True: {int(top_clean['is_top'].sum()):,}"
    )

    orders_step2 = (
        orders_digits.join(repairs, on="ean_digits", how="left")
        .with_columns(
            pl.coalesce([pl.col("repaired_ean_digits"), pl.col("ean_digits")]).alias("_ean_lookup"),
            pl.coalesce([pl.col("ean_fix_rule"), pl.lit("exact")]).alias("ean_fix_rule"),
        )
        .join(ean_lookup, left_on="_ean_lookup", right_on="ean_digits", how="left")
        .with_columns(
            pl.coalesce([pl.col("ean_code_clean"), pl.col("_ean_lookup")]).alias("ean_code_clean"),
            pl.when(pl.col("product_concept").is_null())
            .then(pl.lit("unmatched"))
            .otherwise(pl.col("ean_fix_rule"))
            .alias("ean_fix_rule"),
        )
        .with_columns(classify_ean_strict("ean_code_clean").alias("ean_type"))
        .drop(["repaired_ean_digits", "_ean_lookup"])
    )

    snaps_step2 = (
        snaps_digits.join(ean_lookup, on="ean_digits", how="left")
        .with_columns(
            pl.coalesce([pl.col("ean_code_clean"), pl.col("ean_digits")]).alias("ean_code_clean"),
            pl.when(pl.col("product_concept").is_null())
            .then(pl.lit("unmatched"))
            .otherwise(pl.lit("exact"))
            .alias("ean_fix_rule"),
        )
        .with_columns(classify_ean_strict("ean_code_clean").alias("ean_type"))
    )

    refs_step2 = (
        ref_map.sort(
            by=[
                pl.col("main_category").is_not_null(),
                pl.col("bio").is_not_null(),
                pl.col("unit").is_not_null(),
                pl.col("unit_quantity").is_not_null(),
            ],
            descending=True,
        )
        .unique(subset=["ean_code_clean"], keep="first")
        .with_columns(classify_ean_strict("ean_code_clean").alias("ean_type"))
        .select(
            "ean_code_clean",
            "ean_type",
            "product_concept",
            "main_category",
            "bio",
            "unit",
            "unit_quantity",
        )
    )

    print(f"References unique ean_code_clean: {refs_raw.height:,} -> {refs_step2.height:,}")
    print("Orders ean_fix_rule counts:\n", orders_step2["ean_fix_rule"].value_counts())
    print("Orders ean_type counts:\n", orders_step2["ean_type"].value_counts())

    print("\n================ STEP 3: ENRICH REFERENCES & IMPUTE ================")
    refs_clean = enrich_references(refs_step2)
    for col, flag in [
        ("main_category", "main_category_imputed"),
        ("bio", "bio_imputed"),
        ("unit", "unit_imputed"),
        ("unit_quantity", "unit_quantity_imputed"),
    ]:
        print(
            f"  - {col:<16} imputed: {int(refs_clean[flag].sum()):>6,} "
            f"| remaining nulls: {refs_clean[col].null_count():>6,}"
        )

    order_concepts_per_ean = (
        orders_step2.filter(pl.col("product_concept").is_not_null())
        .group_by("ean_code_clean")
        .agg(pl.col("product_concept").n_unique().alias("_n_order_concepts"))
    )

    ref_attr_lookup = refs_clean.select(
        "ean_code_clean",
        pl.col("product_concept").alias("_ref_concept"),
        pl.col("main_category").alias("_ref_category"),
        pl.col("bio").alias("_ref_bio"),
        pl.col("unit").alias("_ref_unit"),
        pl.col("unit_quantity").alias("_ref_unit_quantity"),
        "main_category_imputed",
        "bio_imputed",
        "unit_imputed",
        "unit_quantity_imputed",
    )

    orders_step3 = (
        orders_step2.join(ref_attr_lookup, on="ean_code_clean", how="left")
        .join(order_concepts_per_ean, on="ean_code_clean", how="left")
        .with_columns(
            pl.coalesce([pl.col("product_concept"), pl.col("_ref_concept")]).alias("product_concept"),
            pl.coalesce([pl.col("_ref_category"), pl.col("main_category")]).alias("main_category"),
            pl.coalesce([pl.col("_ref_bio"), pl.col("bio")]).alias("bio"),
            pl.coalesce([pl.col("_ref_unit"), pl.col("unit")]).alias("unit"),
            pl.coalesce([pl.col("_ref_unit_quantity"), pl.col("unit_quantity")]).alias("unit_quantity"),
            (
                (pl.col("ean_type") == "variable_weight_or_plu")
                | (pl.col("_n_order_concepts").fill_null(0) > 1)
            ).alias("is_reused_code_ambiguous"),
        )
        .drop([
            "_ref_concept", "_ref_category", "_ref_bio",
            "_ref_unit", "_ref_unit_quantity", "_n_order_concepts",
        ])
    )

    snaps_clean = (
        snaps_step2.join(ref_attr_lookup, on="ean_code_clean", how="left")
        .join(order_concepts_per_ean, on="ean_code_clean", how="left")
        .join(
            top_clean.select("snapshot_date", "ean_code_clean", "is_top", "was_in_top_table"),
            on=["snapshot_date", "ean_code_clean"],
            how="left",
        )
        .with_columns(
            pl.coalesce([pl.col("product_concept"), pl.col("_ref_concept")]).alias("product_concept"),
            pl.coalesce([pl.col("_ref_category"), pl.col("main_category")]).alias("main_category"),
            pl.coalesce([pl.col("_ref_bio"), pl.col("bio")]).alias("bio"),
            pl.coalesce([pl.col("_ref_unit"), pl.col("unit")]).alias("unit"),
            pl.coalesce([pl.col("_ref_unit_quantity"), pl.col("unit_quantity")]).alias("unit_quantity"),
            (
                (pl.col("ean_type") == "variable_weight_or_plu")
                | (pl.col("_n_order_concepts").fill_null(0) > 1)
            ).alias("is_reused_code_ambiguous"),
            pl.col("is_top").fill_null(False).alias("is_top"),
            pl.col("was_in_top_table").fill_null(False).alias("was_in_top_table"),
            (
                (pl.col("quantity_put_on_sale_start_of_day") - (pl.col("quantity_sold") + pl.col("quantity_end_sales"))).abs() > 1e-6
            ).alias("dq_inv_mismatch"),
        )
        .drop([
            "_ref_concept", "_ref_category", "_ref_bio",
            "_ref_unit", "_ref_unit_quantity", "_n_order_concepts",
        ])
    )

    print("\n================ STEP 4 & 5: DISAMBIGUATE NAMES, TOP & PICKUP POINTS ================")
    conflict_map = compute_name_conflict_map(orders_step3)
    snap_name_lookup = build_folded_name_lookup(snaps_clean, "product_name")
    order_name_lookup = build_folded_name_lookup(orders_step3, "product_name")

    snaps_clean = (
        snaps_clean.join(conflict_map, on="ean_code_clean", how="left")
        .join(snap_name_lookup, on="product_name", how="left")
        .with_columns(
            pl.col("has_conflicting_names").fill_null(False),
        )
        .with_columns(
            (
                pl.col("is_reused_code_ambiguous") | pl.col("has_conflicting_names")
            ).alias("is_reused_code_ambiguous"),
            pl.when(
                (pl.col("ean_type") == "standard_gtin")
                & (~pl.col("has_conflicting_names"))
            )
            .then(pl.col("ean_code_clean"))
            .otherwise(
                pl.col("ean_code_clean")
                + pl.lit("::")
                + pl.col("_norm_name").fill_null("unknown")
            )
            .alias("mining_item_id"),
        )
        .drop("_norm_name")
    )

    orders_clean = (
        orders_step3.with_columns(pl.col("order_datetime").dt.date().alias("order_date"))
        .join(conflict_map, on="ean_code_clean", how="left")
        .join(order_name_lookup, on="product_name", how="left")
        .join(
            top_clean.select(
                pl.col("snapshot_date").alias("order_date"),
                "ean_code_clean",
                pl.col("is_top").alias("is_top_on_order_day"),
            ),
            on=["order_date", "ean_code_clean"],
            how="left",
        )
        .with_columns(
            pl.col("has_conflicting_names").fill_null(False),
            pl.col("is_top_on_order_day").fill_null(False),
            (pl.col("pickup_point").is_null()).alias("dq_missing_pickup_point"),
            (pl.col("quantity").is_null() | (pl.col("quantity") <= 0)).alias("dq_bad_quantity"),
            (
                pl.col("new_price").is_null()
                | pl.col("old_price").is_null()
                | (pl.col("new_price") < 0)
                | (pl.col("old_price") < 0)
            ).alias("dq_bad_price"),
            (pl.col("old_price") <= 0).alias("dq_zero_or_missing_old_price"),
            ((pl.col("old_price") > 0) & (pl.col("new_price") > pl.col("old_price"))).alias("dq_price_increased"),
            (
                pl.col("pick_up_date").is_not_null()
                & (pl.col("pick_up_date") < pl.col("order_date"))
            ).alias("dq_pickup_before_order"),
            (
                pl.col("expiry_date").is_not_null()
                & (pl.col("expiry_date") < pl.col("order_date"))
            ).alias("dq_expired_at_order"),
            (pl.col("ean_fix_rule") == "unmatched").alias("dq_unmatched_ean"),
        )
        .with_columns(
            (
                pl.col("is_reused_code_ambiguous") | pl.col("has_conflicting_names")
            ).alias("is_reused_code_ambiguous"),
            pl.when(
                (pl.col("ean_type") == "standard_gtin")
                & (~pl.col("has_conflicting_names"))
            )
            .then(pl.col("ean_code_clean"))
            .otherwise(
                pl.col("ean_code_clean")
                + pl.lit("::")
                + pl.col("_norm_name").fill_null("unknown")
            )
            .alias("mining_item_id"),
            (
                pl.col("dq_bad_quantity")
                | pl.col("dq_bad_price")
                | pl.col("dq_pickup_before_order")
                | pl.col("dq_unmatched_ean")
                | pl.col("dq_missing_pickup_point")
            ).alias("has_hard_dq_issue"),
        )
        .drop("_norm_name")
    )

    pickup_daily = build_pickup_point_daily(orders_clean)

    print("Orders with has_conflicting_names == True:", int(orders_clean["has_conflicting_names"].sum()))
    print("Orders with is_reused_code_ambiguous == True:", int(orders_clean["is_reused_code_ambiguous"].sum()))
    print("Distinct mining_item_id values:", orders_clean["mining_item_id"].n_unique())
    print("Orders marked is_top_on_order_day == True:", int(orders_clean["is_top_on_order_day"].sum()))
    print("Snapshots marked is_top == True:", int(snaps_clean["is_top"].sum()))

    print("\n=== PICKUP POINT SUMMARY ===")
    print(f"Distinct pickup_point: {orders_clean['pickup_point'].n_unique():,} | Distinct shop_branch: {orders_clean['shop_branch'].n_unique():,}")
    print(
        orders_clean.group_by(["pickup_point", "shop_branch"])
        .agg(
            pl.len().alias("order_lines"),
            pl.col("order_id").n_unique().alias("unique_orders"),
            pl.col("user_id").n_unique().alias("unique_users"),
            pl.col("quantity").sum().alias("total_qty"),
        )
        .sort("order_lines", descending=True)
        .head(25)
    )

    print("\nOrder date range:", orders_clean["order_date"].min(), "->", orders_clean["order_date"].max())
    print("Snapshot date range:", snaps_clean["snapshot_date"].min(), "->", snaps_clean["snapshot_date"].max())

    print("\nDQ summary:")
    print(
        orders_clean.select(
            pl.len().alias("total_orders"),
            pl.col("dq_bad_quantity").sum().alias("bad_quantity"),
            pl.col("dq_bad_price").sum().alias("bad_price"),
            pl.col("dq_zero_or_missing_old_price").sum().alias("zero_old_price"),
            pl.col("dq_price_increased").sum().alias("price_increased"),
            pl.col("dq_pickup_before_order").sum().alias("pickup_before_order"),
            pl.col("dq_expired_at_order").sum().alias("expired_at_order"),
            pl.col("dq_unmatched_ean").sum().alias("unmatched_ean"),
            pl.col("dq_missing_pickup_point").sum().alias("missing_pickup_point"),
            pl.col("has_hard_dq_issue").sum().alias("hard_dq_issue"),
        )
    )

    refs_out = OUT_DIR / "product_references_final.parquet"
    orders_out = OUT_DIR / "customer_orders_final.parquet"
    snaps_out = OUT_DIR / "product_snapshots_final.parquet"
    top_out = OUT_DIR / "product_top_final.parquet"
    pickup_out = OUT_DIR / "pickup_point_daily_final.parquet"

    refs_clean.write_parquet(refs_out)
    orders_clean.write_parquet(orders_out)
    snaps_clean.write_parquet(snaps_out)
    top_clean.write_parquet(top_out)
    pickup_daily.write_parquet(pickup_out)

    print("\nSaved final cleaned datasets:")
    print(" -", refs_out.resolve())
    print(" -", orders_out.resolve())
    print(" -", snaps_out.resolve())
    print(" -", top_out.resolve())
    print(" -", pickup_out.resolve())

    return {
        "references": refs_clean,
        "orders": orders_clean,
        "snapshots": snaps_clean,
        "top": top_clean,
        "pickup_daily": pickup_daily,
    }


# =====================================================================
# STEP 6: VERIFICATION & STATISTICAL IMPACT OF UNCERTAINTIES
# =====================================================================

def check_file_presence_and_shape(dfs: dict[str, pl.DataFrame]) -> None:
    """
    Check that all expected files are present and report their shapes (number of rows and columns).
    """
    print("\n================ CHECK 1: FILE PRESENCE & SHAPES ================")
    for name, df in dfs.items():
        path = FILES[name]
        print(f"  - {name:<14} ({path.name}): {df.height:>10,} rows x {df.width:>2} cols")


def check_keys_and_joins(dfs: dict[str, pl.DataFrame]) -> None:
    """
    Check for key uniqueness, overlaps, and join consistency between the cleaned DataFrames.
    """
    print("\n================ CHECK 2: KEY UNIQUENESS & OVERLAPS ================")
    refs = dfs["references"]
    orders = dfs["orders"]
    snaps = dfs["snapshots"]
    top = dfs["top"]
    pickup = dfs["pickup_daily"]

    ref_dups = refs.height - refs["ean_code_clean"].n_unique()
    print(f"  - references duplicate ean_code_clean: {ref_dups:,}")

    if {"snapshot_date", "ean_code_clean"}.issubset(top.columns):
        top_dups = top.height - top.unique(subset=["snapshot_date", "ean_code_clean"]).height
        print(f"  - top duplicate (snapshot_date, ean_code_clean): {top_dups:,}")

    if {"snapshot_date", "shop_branch", "sku"}.issubset(snaps.columns):
        snap_dups = snaps.height - snaps.unique(subset=["snapshot_date", "shop_branch", "sku"]).height
        print(f"  - snapshots duplicate (snapshot_date, shop_branch, sku): {snap_dups:,}")

    if {"order_date", "pick_up_date", "pickup_point", "shop_branch"}.issubset(pickup.columns):
        pk_dups = (
            pickup.height
            - pickup.unique(subset=["order_date", "pick_up_date", "pickup_point", "shop_branch"]).height
        )
        print(f"  - pickup_point_daily duplicate keys: {pk_dups:,}")

    if {"sku"}.issubset(snaps.columns) and {"sku"}.issubset(orders.columns):
        shared_skus = snaps.select("sku").unique().join(orders.select("sku").unique(), on="sku", how="inner").height
        print(f"  - order SKUs present in snapshots: {shared_skus:,} / {orders['sku'].n_unique():,}")

    if {"order_date", "ean_code_clean"}.issubset(orders.columns) and {"snapshot_date", "ean_code_clean"}.issubset(snaps.columns):
        matched_day_ean = (
            orders.select("order_date", "ean_code_clean")
            .unique()
            .join(
                snaps.select("snapshot_date", "ean_code_clean").unique(),
                left_on=["order_date", "ean_code_clean"],
                right_on=["snapshot_date", "ean_code_clean"],
                how="inner",
            )
            .height
        )
        order_day_eans = orders.select("order_date", "ean_code_clean").unique().height
        print(f"  - order (date, ean) pairs matching snapshots: {matched_day_ean:,} / {order_day_eans:,}")


def check_workstream_readiness(dfs: dict[str, pl.DataFrame]) -> None:
    """
    Check the readiness of the workstream by reporting key metrics, data quality issues, and summary statistics
    for orders, snapshots, and pickup points.
    """
    print("\n================ CHECK 3: WORKSTREAM READINESS CHECKS ================")
    orders = dfs["orders"]
    snaps = dfs["snapshots"]
    pickup = dfs["pickup_daily"]

    if "is_top" in snaps.columns:
        print(f"  - snapshots is_top==True rows: {int(snaps['is_top'].sum()):,} / {snaps.height:,}")
    if "is_top_on_order_day" in orders.columns:
        print(f"  - orders is_top_on_order_day==True rows: {int(orders['is_top_on_order_day'].sum()):,} / {orders.height:,}")
    if {"quantity_put_on_sale_start_of_day", "quantity_sold", "quantity_end_sales"}.issubset(snaps.columns):
        inv_mismatch = (
            snaps.select(
                (
                    (
                        pl.col("quantity_put_on_sale_start_of_day")
                        - (pl.col("quantity_sold") + pl.col("quantity_end_sales"))
                    ).abs()
                    > 1e-6
                ).sum()
            ).item()
        )
        print(f"  - snapshot rows with start != sold + end: {inv_mismatch:,}")

    print(f"  - unique customers (user_id): {orders['user_id'].n_unique():,} | unique orders: {orders['order_id'].n_unique():,}")
    print(f"  - unique pickup_point: {orders['pickup_point'].n_unique():,} | unique shop_branch: {orders['shop_branch'].n_unique():,}")
    print(f"  - pickup_point_daily rows: {pickup.height:,} | null pickup_point rows in orders: {int(orders['dq_missing_pickup_point'].sum()):,}")

    basket_sizes = orders.group_by("order_id").agg(pl.len().alias("n_lines"))
    multi_baskets = basket_sizes.filter(pl.col("n_lines") >= 2).height
    print(
        f"  - baskets with >=2 lines: {multi_baskets:,} / {basket_sizes.height:,} "
        f"({multi_baskets / max(basket_sizes.height, 1) * 100:.1f}%)"
    )
    print(f"  - distinct mining_item_id: {orders['mining_item_id'].n_unique():,} | distinct product_concept: {orders['product_concept'].drop_nulls().n_unique():,}")
    if "has_conflicting_names" in orders.columns:
        n_conf = int(orders["has_conflicting_names"].sum())
        pct_conf = n_conf / max(orders.height, 1) * 100
        print(f"  - orders with has_conflicting_names==True: {n_conf:,} / {orders.height:,} ({pct_conf:.2f}%)")
    if "has_conflicting_names" in snaps.columns:
        n_snap_conf = int(snaps["has_conflicting_names"].sum())
        pct_snap_conf = n_snap_conf / max(snaps.height, 1) * 100
        print(f"  - snapshots with has_conflicting_names==True: {n_snap_conf:,} / {snaps.height:,} ({pct_snap_conf:.2f}%)")

    if {"date_type", "expiry_date", "order_date"}.issubset(orders.columns):
        exp_summary = (
            orders.with_columns(
                (pl.col("expiry_date") - pl.col("order_date")).dt.total_days().alias("days_to_expiry")
            )
            .group_by("date_type")
            .agg(
                pl.len().alias("rows"),
                (pl.col("days_to_expiry") < 0).sum().alias("past_expiry_at_order"),
                (pl.col("days_to_expiry") < -90).sum().alias("more_than_90d_past_expiry"),
                pl.col("days_to_expiry").min().alias("min_days_to_exp"),
                pl.col("days_to_expiry").median().alias("med_days_to_exp"),
                pl.col("days_to_expiry").max().alias("max_days_to_exp"),
            )
        )
        print("\n  Expiry window summary by date_type:")
        print(exp_summary)


def _verdict(max_pct: float) -> str:
    """
    Determine the verdict based on the maximum percentage of rows, quantity, or revenue affected by uncertainties.
    """
    if max_pct < 0.5:
        return "NEGLIGIBLE (<0.5%)"
    if max_pct < 5.0:
        return "MINOR (<5% - safe with flags)"
    return "MATERIAL (>=5% - handle explicitly)"


def check_uncertainty_statistical_impact(dfs: dict[str, pl.DataFrame]) -> None:
    """
    Check the statistical impact of uncertainties on the data.
    This includes analyzing the proportion of rows, quantities, revenues, and baskets affected by various data quality issues
    in the orders and snapshots datasets, and providing a verdict on their significance.
    """
    print("\n================ CHECK 4: STATISTICAL IMPACT OF UNCERTAINTIES ================")
    refs = dfs["references"]
    orders = dfs["orders"].with_columns(
        (pl.col("quantity") * pl.col("new_price")).alias("_rev"),
        (pl.col("expiry_date") - pl.col("order_date")).dt.total_days().alias("_days_to_exp"),
    )
    snaps = dfs["snapshots"]

    total_ord_rows = orders.height
    total_ord_qty = float(orders["quantity"].sum())
    total_ord_rev = float(orders["_rev"].sum())
    total_baskets = orders["order_id"].n_unique()

    order_checks: list[tuple[str, pl.Expr, str]] = [
        (
            "Hard DQ issues (unmatched/bad)",
            pl.col("has_hard_dq_issue"),
            "Filter out if strict EAN match needed; <0.01% impact",
        ),
        (
            "Zero/missing old_price",
            pl.col("dq_zero_or_missing_old_price"),
            "Set discount_rate = None when old_price <= 0",
        ),
        (
            "Price increased (new > old)",
            pl.col("dq_price_increased"),
            "Keep raw new_price; clip discount_rate at 0 if needed",
        ),
        (
            "DLC sold past expiry (<0d)",
            (pl.col("date_type") == "DLC") & (pl.col("_days_to_exp") < 0),
            "Rare edge case; safe to keep or flag in WS3",
        ),
        (
            "DDM sold >90d past expiry",
            (pl.col("date_type") == "DDM") & (pl.col("_days_to_exp") < -90),
            "Outside 90d DDM policy; tiny share",
        ),
        (
            "DDM sold 0..90d past expiry",
            (pl.col("date_type") == "DDM") & (pl.col("_days_to_exp") < 0) & (pl.col("_days_to_exp") >= -90),
            "Valid per HHM 90d DDM rule; model via days_to_exp",
        ),
        (
            "Conflicting names on EAN",
            pl.col("has_conflicting_names"),
            "Resolved via mining_item_id; check accent variants in WS6",
        ),
        (
            "Reused/PLU/ambiguous EAN",
            pl.col("is_reused_code_ambiguous"),
            "Use mining_item_id or product_concept instead of raw EAN",
        ),
        (
            "Missing main_category on order",
            pl.col("main_category").is_null(),
            "Assign 'Unknown' bucket so rows aren't dropped",
        ),
        (
            "Missing unit_quantity on order",
            pl.col("unit_quantity").is_null(),
            "Use unit-level features or null-safe tree models",
        ),
    ]

    print("\n--- 4A. ORDERS UNCERTAINTY EXPOSURE (WS3, WS5, WS6) ---")
    print(f"{'Uncertainty / Flag':<32} | {'Rows %':>7} | {'Qty %':>7} | {'Rev %':>7} | {'Baskets %':>9} | {'Verdict'}")
    print("-" * 108)
    for label, expr, _note in order_checks:
        sub = orders.filter(expr)
        r_pct = sub.height / max(total_ord_rows, 1) * 100
        q_pct = float(sub["quantity"].sum()) / max(total_ord_qty, 1e-9) * 100
        rev_pct = float(sub["_rev"].sum()) / max(total_ord_rev, 1e-9) * 100
        b_pct = sub["order_id"].n_unique() / max(total_baskets, 1) * 100
        verdict = _verdict(max(r_pct, q_pct, rev_pct))
        print(f"{label:<32} | {r_pct:6.2f}% | {q_pct:6.2f}% | {rev_pct:6.2f}% | {b_pct:8.2f}% | {verdict}")

    print("\n--- 4B. SNAPSHOTS UNCERTAINTY EXPOSURE (WS3 AVAILABILITY & SELL-THROUGH) ---")
    total_snap_rows = snaps.height
    total_snap_sold = float(snaps["quantity_sold"].sum())
    total_snap_start = float(snaps["quantity_put_on_sale_start_of_day"].sum())

    snap_checks: list[tuple[str, pl.Expr]] = [
        ("Inventory diff (start != sold+end)", pl.col("dq_inv_mismatch")),
        ("Negative quantity_sold", pl.col("quantity_sold") < 0),
        ("Zero start-of-day stock", pl.col("quantity_put_on_sale_start_of_day") <= 0),
        ("Absent from product_top table", ~pl.col("was_in_top_table")),
        ("Reused/PLU/ambiguous EAN", pl.col("is_reused_code_ambiguous")),
    ]

    print(f"{'Snapshot Uncertainty':<34} | {'Rows %':>7} | {'Sold Qty %':>10} | {'Start Qty %':>11} | {'Verdict'}")
    print("-" * 102)
    for label, expr in snap_checks:
        sub = snaps.filter(expr)
        r_pct = sub.height / max(total_snap_rows, 1) * 100
        s_pct = float(sub["quantity_sold"].sum()) / max(total_snap_sold, 1e-9) * 100
        st_pct = float(sub["quantity_put_on_sale_start_of_day"].sum()) / max(total_snap_start, 1e-9) * 100
        verdict = _verdict(max(r_pct, abs(s_pct), st_pct))
        print(f"{label:<34} | {r_pct:6.2f}% | {s_pct:9.2f}% | {st_pct:10.2f}% | {verdict}")

    print("\n--- 4C. CATALOG IMPUTATION IMPACT WEIGHTED BY ORDER VOLUME ---")
    imp_cols = ["main_category_imputed", "bio_imputed", "unit_imputed", "unit_quantity_imputed"]
    for col in imp_cols:
        if col in refs.columns and col in orders.columns:
            cat_pct = float(refs[col].sum()) / max(refs.height, 1) * 100
            ord_pct = float(orders[col].sum()) / max(total_ord_rows, 1) * 100
            ord_qty_pct = float(orders.filter(pl.col(col))["quantity"].sum()) / max(total_ord_qty, 1e-9) * 100
            print(
                f"  - {col:<24}: catalog={cat_pct:5.2f}% | order_rows={ord_pct:5.2f}% | "
                f"order_qty={ord_qty_pct:5.2f}% -> {_verdict(max(ord_pct, ord_qty_pct))}"
            )


def run_checks(dfs: dict[str, pl.DataFrame] | None = None) -> None:
    """
    Run all verification checks on the cleaned DataFrames, including file presence, key uniqueness, workstream readiness,
    and statistical impact of uncertainties. If no DataFrames are provided, it will attempt to read them from the cleaned Parquet files.
    """
    if dfs is None:
        missing = [p for p in FILES.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing cleaned Parquet files (run cleaning pipeline first):\n"
                + "\n".join(f"  - {p}" for p in missing)
            )
        dfs = {name: pl.read_parquet(path) for name, path in FILES.items()}

    check_file_presence_and_shape(dfs)
    check_keys_and_joins(dfs)
    check_workstream_readiness(dfs)
    check_uncertainty_statistical_impact(dfs)


def main() -> None:
    dfs = run_cleaning()
    run_checks(dfs)


if __name__ == "__main__":
    main()