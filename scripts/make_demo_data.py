"""Generate SYNTHETIC Olist-shaped CSVs to sanity-check the code (results are meaningless).

    python scripts/make_demo_data.py --out data/demo
    python run_analysis.py --data_dir data/demo --results_dir results_demo --db data/demo.sqlite
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo", type=Path)
    ap.add_argument("--n", type=int, default=8000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    states = ["SP", "RJ", "MG", "BA", "PR", "RS", "PE", "CE", "GO", "AM"]
    st_lat = rng.uniform(-30, -3, len(states)); st_lng = rng.uniform(-60, -35, len(states))
    zips = np.arange(1000, 1200)
    zip_state = rng.integers(0, len(states), len(zips))

    geo = []
    for z, s in zip(zips, zip_state):
        for _ in range(3):
            geo.append((z, st_lat[s] + rng.normal(0, .5), st_lng[s] + rng.normal(0, .5)))
    pd.DataFrame(geo, columns=["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"]) \
        .to_csv(a.out / "olist_geolocation_dataset.csv", index=False)
    zstate = dict(zip(zips, [states[i] for i in zip_state]))

    n = a.n
    cz = rng.choice(zips, n)
    customers = pd.DataFrame({"customer_id": [f"c{i}" for i in range(n)],
                              "customer_zip_code_prefix": cz,
                              "customer_state": [zstate[z] for z in cz]})
    customers.to_csv(a.out / "olist_customers_dataset.csv", index=False)

    ns = 40
    sz = rng.choice(zips, ns)
    seller_bad = rng.normal(0, .6, ns)
    sellers = pd.DataFrame({"seller_id": [f"s{i}" for i in range(ns)], "seller_zip_code_prefix": sz,
                            "seller_state": [zstate[z] for z in sz]})
    sellers.to_csv(a.out / "olist_sellers_dataset.csv", index=False)

    npr = 300
    products = pd.DataFrame({"product_id": [f"p{i}" for i in range(npr)],
                             "product_category_name": rng.choice([f"cat{i}" for i in range(15)], npr),
                             "product_weight_g": rng.gamma(2, 600, npr),
                             "product_length_cm": rng.uniform(10, 60, npr),
                             "product_height_cm": rng.uniform(5, 40, npr),
                             "product_width_cm": rng.uniform(10, 50, npr)})
    products.to_csv(a.out / "olist_products_dataset.csv", index=False)

    purchase = pd.Timestamp("2017-01-01") + pd.to_timedelta(rng.uniform(0, 600, n), unit="D")
    si = rng.integers(0, ns, n)
    zlat = dict(zip(zips, [st_lat[i] for i in zip_state])); zlng = dict(zip(zips, [st_lng[i] for i in zip_state]))
    dist = np.array([np.hypot(zlat[c] - zlat[s], zlng[c] - zlng[s]) * 111 for c, s in zip(cz, sz[si])])
    logit = -3.0 + 0.0009 * dist + seller_bad[si] + 0.5 * (purchase.month == 11)
    late = rng.random(n) < 1 / (1 + np.exp(-logit))
    est_days = 8 + dist / 120 + rng.normal(0, 1.5, n)
    estimated = purchase + pd.to_timedelta(est_days, unit="D")
    deliv = np.where(late, estimated + pd.to_timedelta(rng.uniform(1, 10, n), unit="D"),
                     estimated - pd.to_timedelta(rng.uniform(1, 6, n), unit="D"))
    deliv = pd.to_datetime(deliv)
    carrier = purchase + pd.to_timedelta(rng.uniform(0.5, 4, n), unit="D")
    status = np.where(rng.random(n) < .97, "delivered", "canceled")
    pd.DataFrame({"order_id": [f"o{i}" for i in range(n)], "customer_id": customers["customer_id"],
                  "order_status": status, "order_purchase_timestamp": purchase,
                  "order_approved_at": purchase, "order_delivered_carrier_date": carrier,
                  "order_delivered_customer_date": deliv,
                  "order_estimated_delivery_date": estimated.normalize()}) \
        .to_csv(a.out / "olist_orders_dataset.csv", index=False)

    items = []
    for i in range(n):
        for k in range(rng.integers(1, 3)):
            items.append((f"o{i}", k + 1, f"p{rng.integers(0, npr)}", f"s{si[i]}",
                          rng.gamma(2, 50), 8 + dist[i] / 100 + rng.normal(0, 2)))
    pd.DataFrame(items, columns=["order_id", "order_item_id", "product_id", "seller_id", "price",
                                 "freight_value"]).to_csv(a.out / "olist_order_items_dataset.csv", index=False)

    score = np.clip(np.round(4.5 - 2.2 * late + rng.normal(0, .8, n)), 1, 5)
    pd.DataFrame({"review_id": [f"r{i}" for i in range(n)], "order_id": [f"o{i}" for i in range(n)],
                  "review_score": score}).to_csv(a.out / "olist_order_reviews_dataset.csv", index=False)
    print(f"Synthetic demo data written to {a.out}")


if __name__ == "__main__":
    main()
