# polars lazy read
# is_buyer_maker=False -> buy
# is_buyer_maker=True  -> sell
# VWAP = sum(price * quantity) / sum(quantity)

# REFERENCES:
# https://docs.pola.rs/
# https://github.com/pola-rs/polars/issues?q=kahan


import sys
import polars as pl


def build_aggregated(lazy_frame: pl.LazyFrame, interval: str) -> pl.LazyFrame:
    # timestamp, price * qty
    weighted = lazy_frame.with_columns([
        pl.col("timestamp").dt.truncate(interval).alias("period"),
        (pl.col("price") * pl.col("quantity")).alias("price_times_qty"),
    ])

    # aggregate (period, is_buyer_maker)
    agg_side = (
        weighted
        .group_by(["period", "is_buyer_maker"])
        .agg([
            pl.col("price_times_qty").sum().alias("sum_price_times_qty"),
            pl.col("quantity").sum().alias("sum_qty"),
        ])
        .with_columns((pl.col("sum_price_times_qty") / pl.col("sum_qty")).alias("vwap"))
    )

    # separate buy / sell
    
    buy_vwap = (
        agg_side
        .filter(pl.col("is_buyer_maker") == False)
        .select(["period", pl.col("vwap").alias("vwap_buy")])
    )
    
    sell_vwap = (
        agg_side
        .filter(pl.col("is_buyer_maker") == True)
        .select(["period", pl.col("vwap").alias("vwap_sell")])
    )

    # unique
    all_periods = agg_side.select("period").unique()
    
    # join, sort
    joined: pl.LazyFrame = (
        all_periods
        .join(buy_vwap, on="period", how="left")
        .join(sell_vwap, on="period", how="left")
        .sort("period")
        .with_columns([
            pl.col("vwap_buy").forward_fill(),
            pl.col("vwap_sell").forward_fill(),
        ])
    )

    return joined


def calculate(joined: pl.LazyFrame) -> float:
    # |VWAP_buy - VWAP_sell|
    total: float = (
        joined
        .with_columns((pl.col("vwap_buy") - pl.col("vwap_sell")).abs().alias("abs_diff"))
        .select(pl.col("abs_diff").sum())
        .collect(streaming=True) # stream mode
        .item()
    )
    return total


def main():
    # hint
    if len(sys.argv) != 2:
        print("Usage: python3 calc_data.py <path_to_file.parquet>", file=sys.stderr)
        sys.exit(1)

    parquet_path = sys.argv[1]

    # lazy
    lazy_frame = pl.scan_parquet(parquet_path)

    # build queries
    joined_seconds = build_aggregated(lazy_frame, "1s")
    joined_minutes = build_aggregated(lazy_frame, "1m")
    
    vwap_seconds = calculate(joined_seconds)
    vwap_minutes = calculate(joined_minutes)

    print(f"VWAP_s={vwap_seconds:.6f}")
    print(f"VWAP_m={vwap_minutes:.6f}")


if __name__ == "__main__":
    main()