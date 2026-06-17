
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from prophet import Prophet

st.set_page_config(page_title="Supply Chain Automation", layout="wide")
st.title("Supply Chain Automation Dashboard")
st.markdown("---")

@st.cache_data
def load_data():
    df = pd.read_csv('supply_chain_data.csv')
    df['date'] = pd.to_datetime(df['date'])
    return df

df = load_data()

@st.cache_data
def run_forecast(product, periods):
    prophet_df = df[df['product'] == product][['date', 'demand']].copy()
    prophet_df.columns = ['ds', 'y']

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05
    )
    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)

    return prophet_df, forecast

# Sidebar controls
st.sidebar.header("Forecast Settings")
selected_product = st.sidebar.selectbox("Select Product", df['product'].unique())
forecast_period = st.sidebar.slider("Forecast Period (days)", 30, 365, 180)

st.sidebar.markdown("---")
st.sidebar.header("Filters")
date_range = st.sidebar.date_input(
    "Historical Date Range",
    [df['date'].min(), df['date'].max()]
)

# Run forecast
prophet_df, forecast = run_forecast(selected_product, forecast_period)
future_only = forecast[forecast['ds'] > prophet_df['ds'].max()]

# Filter historical data
filtered_df = df[
    (df['product'] == selected_product) &
    (df['date'] >= pd.to_datetime(date_range[0])) &
    (df['date'] <= pd.to_datetime(date_range[1]))
]

# Section 1: KPI Cards
st.subheader("Supply Chain KPIs - " + selected_product)
col1, col2, col3, col4 = st.columns(4)

avg_demand_hist = filtered_df['demand'].mean()
avg_inventory = filtered_df['inventory'].mean()
avg_fulfillment = filtered_df['fulfillment_rate'].mean() * 100
avg_lead_time = filtered_df['lead_time_days'].mean()

col1.metric("Avg Daily Demand", f"{avg_demand_hist:.0f} units")
col2.metric("Avg Inventory", f"{avg_inventory:.0f} units")
col3.metric("Fulfillment Rate", f"{avg_fulfillment:.1f}%")
col4.metric("Avg Lead Time", f"{avg_lead_time:.1f} days")

st.markdown("---")

# Section 2: Forecast Chart
st.subheader(f"Demand Forecast - Next {forecast_period} Days")

fig1 = go.Figure()

fig1.add_trace(go.Scatter(
    x=prophet_df['ds'], y=prophet_df['y'],
    name='Actual Demand', line=dict(color='blue', width=1), opacity=0.7
))
fig1.add_trace(go.Scatter(
    x=future_only['ds'], y=future_only['yhat'],
    name='Forecasted Demand', line=dict(color='red', width=2, dash='dash')
))
fig1.add_trace(go.Scatter(
    x=future_only['ds'], y=future_only['yhat_upper'],
    name='Upper Bound', line=dict(color='orange', width=1)
))
fig1.add_trace(go.Scatter(
    x=future_only['ds'], y=future_only['yhat_lower'],
    name='Lower Bound', line=dict(color='orange', width=1),
    fill='tonexty', fillcolor='rgba(255,165,0,0.2)'
))

fig1.update_layout(xaxis_title='Date', yaxis_title='Units Demanded', height=450)
st.plotly_chart(fig1, use_container_width=True)

# Forecast recommendation box
avg_forecast = future_only['yhat'].mean()
avg_lower = future_only['yhat_lower'].mean()
avg_upper = future_only['yhat_upper'].mean()
total_forecast = future_only['yhat'].sum()

col_r1, col_r2, col_r3, col_r4 = st.columns(4)
col_r1.metric("Avg Forecasted Demand", f"{avg_forecast:.0f} units/day")
col_r2.metric("Min Expected", f"{avg_lower:.0f} units/day")
col_r3.metric("Max Expected", f"{avg_upper:.0f} units/day")
col_r4.metric("Total Period Demand", f"{total_forecast:.0f} units")

st.info(f"RECOMMENDATION: Order between {avg_lower:.0f} and {avg_upper:.0f} units/day. Target order quantity: {avg_forecast:.0f} units/day to balance stockout risk and overstock costs.")

st.markdown("---")

# Section 3: Multi-Product Comparison
st.subheader("All Products Comparison")
col_a, col_b = st.columns(2)

with col_a:
    monthly_all = df.copy()
    monthly_all['month'] = monthly_all['date'].dt.strftime('%Y-%m')
    monthly_avg = monthly_all.groupby(['month', 'product'])['demand'].mean().reset_index()

    fig2 = px.line(monthly_avg, x='month', y='demand', color='product',
                   title='Monthly Demand Trend - All Products')
    st.plotly_chart(fig2, use_container_width=True)

with col_b:
    fulfillment_compare = df.groupby('product')['fulfillment_rate'].mean().reset_index()
    fulfillment_compare['fulfillment_rate'] = fulfillment_compare['fulfillment_rate'] * 100

    fig3 = px.bar(fulfillment_compare, x='product', y='fulfillment_rate',
                  color='fulfillment_rate', color_continuous_scale='RdYlGn',
                  title='Average Fulfillment Rate by Product')
    st.plotly_chart(fig3, use_container_width=True)

st.markdown("---")

# Section 4: Inventory Analysis
st.subheader("Inventory Analysis")
col_c, col_d = st.columns(2)

with col_c:
    fig4 = px.line(filtered_df, x='date', y='inventory',
                   title=f'Inventory Levels Over Time - {selected_product}')
    fig4.add_hline(y=100, line_dash="dash", line_color="red", 
                    annotation_text="Low Stock Warning")
    st.plotly_chart(fig4, use_container_width=True)

with col_d:
    fig5 = px.scatter(filtered_df, x='lead_time_days', y='fulfillment_rate',
                       color='fulfillment_rate', color_continuous_scale='RdYlGn',
                       title='Lead Time vs Fulfillment Rate',
                       labels={'lead_time_days': 'Lead Time (days)', 
                               'fulfillment_rate': 'Fulfillment Rate'})
    st.plotly_chart(fig5, use_container_width=True)

st.markdown("---")

# Section 5: Data Export
st.subheader("Export Forecast Data")
export_df = future_only[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
export_df.columns = ['Date', 'Forecasted_Demand', 'Min_Demand', 'Max_Demand']
export_df = export_df.round(0)

csv = export_df.to_csv(index=False)
st.download_button(
    label="Download Forecast as CSV",
    data=csv,
    file_name=f'{selected_product}_forecast.csv',
    mime='text/csv'
)

st.dataframe(export_df.head(30), use_container_width=True)
