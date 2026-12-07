# E-Commerce Profitability Decision-Support Application

An interactive Streamlit decision-support web application for diagnosing e-commerce profitability drivers, reconciling revenue-to-profit flows, and evaluating What-If and Goal-Seeking scenarios.

## Features

- **In-Memory Session-Isolated CSV Upload:** Upload any compatible e-commerce orders CSV (regardless of filename). Uploaded data is validated, cleaned in memory per session, never written to disk, and cleared when removed or replaced.
- **Executive Financial Reconciliation:** Full bridge from Gross Sales → Discounts → Net Sales → Refunded Returns → Realized Net Sales → COGS, Delivery, and Return Handling Costs → Contribution Profit, with selectable margin denominator.
- **Segment & Driver Diagnostics:** Interactive filtering and visual breakdowns by Campaign, Category, Sales Channel, City, Product, Return Reason, Discount Band, and Delivery Timeliness.
- **Dynamic Management Insights:** Findings and priority problem areas computed directly from the uploaded dataset.
- **What-If & Goal-Seek Simulator:** Test discount, return-rate, COGS, delivery-cost, and return-handling interventions (globally or scoped to a segment) and solve for balanced intervention targets.

## Local Setup & Execution

- **Recorded Python Version:** `3.15` (compatible with Python `3.11+` for cloud deployment)

1. Create and activate a virtual environment (if not already present):
   ```powershell
   python -m venv .venv
   ```
2. Install dependencies inside `.venv`:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Run the Streamlit application:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
4. Open the local URL shown in the terminal (typically `http://localhost:8501`) and upload a compatible CSV dataset.

## Cloud Deployment (Streamlit Community Cloud)

1. Push `app.py`, `analytics.py`, `requirements.txt`, `.gitignore`, and `README.md` to GitHub (ensure datasets such as `orders.csv` remain excluded by `.gitignore`).
2. Create a new app in Streamlit Community Cloud pointing to your repository and `app.py`.
3. Select a supported Python version (e.g. `3.11`, `3.12`, or `3.13`).

## Privacy Notice

Do not upload confidential, proprietary, or personal data to public classroom deployments of this application.
