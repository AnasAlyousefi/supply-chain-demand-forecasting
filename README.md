# Supply Chain Demand Forecasting Dashboard

An AI-powered supply chain dashboard that forecasts future demand using Facebook Prophet, built with Python and Streamlit.

## Problem Statement
Companies struggle to know how much inventory to order. Ordering too little causes stockouts, ordering too much wastes money on storage. This project uses time series forecasting to predict future demand and recommend optimal order quantities.

## Dataset
Simulated supply chain data covering 2 years (2023-2024)
- 2,193 records across 3 products
- Includes demand, inventory, order quantity, lead time, and fulfillment rate
- Built-in seasonality and growth trend patterns

## Key Features
- AI-powered demand forecasting using Prophet (up to 365 days ahead)
- Adjustable forecast period with confidence intervals
- Real-time Supply Chain KPIs (demand, inventory, fulfillment rate, lead time)
- Multi-product comparison and analysis
- Inventory level monitoring with low-stock alerts
- Automated order quantity recommendations
- CSV export of forecast results

## Key Findings
- Clear seasonal demand pattern across all products (high in Q1/Q4, low in Q2/Q3)
- Product_B has highest demand and requires closest monitoring
- 6-month forecast provides good balance between accuracy and planning usefulness
- Recommended ordering between forecast lower and upper bounds to balance stockout and overstock risk

## Tech Stack
- Python
- Prophet — time series forecasting
- Pandas — data manipulation
- Plotly — interactive visualizations
- Streamlit — web dashboard

## How to Run
pip install pandas numpy prophet streamlit plotly
streamlit run supply_chain_app.py

## Author
Anas Al-Yousefi — Industrial Engineer
GitHub: github.com/AnasAlyousefi
