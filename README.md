# Predicting Late Deliveries and Their Root Causes in E-Commerce Orders (Olist)

Delivery time is a major driver of customer experience. Late orders lead to bad reviews and fewer repeat purchases, but a platform usually only learns an order is late after it has happened. This project asks: **at the moment an order is placed, can we predict whether it will arrive after its estimated delivery date, and what drives the delays?**

Data: [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (about 100k orders, 2016-2018, 9 related tables).

## Research questions
1. What share of orders is late, and where (state, category, month, distance)?
2. Which order-time features best predict a late delivery?
3. Is the delay caused by seller dispatch or by carrier transit?
4. How much does a late delivery hurt the customer review score?

## Method
1. **SQL** (`sql/build_dataset.sql`): joins orders, items, customers, sellers, products, geolocation and reviews into one row per delivered order.
2. **Target:** `is_late = delivered date > estimated delivery date`.
3. **Features known at order time only (no leakage):** estimated delivery days, seller-customer distance (haversine), same-state flag, number of items/sellers, price, freight, weight, volume, purchase month/weekday/hour, states, product category, and the seller's **historical late rate computed only from orders already delivered before this order was placed** (smoothed).
4. **Validation:** temporal split. Train on the earliest 80% of orders, test on the latest 20%, to mimic real deployment. Models are compared with stratified 5-fold CV on the training period.
5. **Models:** baseline (prior), Logistic Regression, Random Forest, Gradient Boosting. Late orders are a minority class, so ROC-AUC, PR-AUC, precision, recall and F1 are reported instead of accuracy.
6. **Threshold:** chosen from out-of-fold predictions on the training period only, then applied to the test period.
7. **Interpretation:** permutation importance, late rate by month/distance/state/category, median seller-dispatch vs carrier-transit time (late vs on-time), and review score by lateness. Delivery-stage times are used for root-cause analysis only, never as model inputs.

## Run it
```bash
pip install -r requirements.txt
# 1. Download the Olist CSVs from Kaggle and put them in data/olist/
#    (olist_orders_dataset.csv, olist_order_items_dataset.csv, ... 7 files used)
python run_analysis.py --data_dir data/olist
```
Outputs go to `results/` (`summary.txt`, CSV tables and PNG plots).

Quick code check without Kaggle (synthetic data, results meaningless):
```bash
python scripts/make_demo_data.py --out data/demo
python run_analysis.py --data_dir data/demo --results_dir results_demo --db data/demo.sqlite
```

## Results
**Key findings (96,470 delivered orders):**
- 8.1% of orders were late.
- Late orders spend a median of 23.9 days in carrier transit vs 6.9 for on-time orders; seller dispatch differs less (3.4 vs 2.1 days). Delays arise mainly at the carrier stage.
- Late orders average a review score of 2.57 vs 4.29 for on-time orders.
- Predictive models trained on order-time features did not generalise to the later test period (late rate fell from 8.8% to 5.3%), so the model is not production-ready.

## Limitations
- Only delivered orders are used, so cancelled or lost orders are missing.
- Distance uses zip-code-prefix centroids, not exact addresses.
- Orders with several sellers are represented by one "primary" seller.
- The relationship is predictive, not causal.

## Structure
```
sql/build_dataset.sql   SQL that builds the analysis table
run_analysis.py         full pipeline (features, CV, test, plots, summary)
scripts/                synthetic demo-data generator
results/                generated outputs (after you run it)
```
