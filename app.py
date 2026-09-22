import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="E-Commerce Analytics Dashboard", layout="wide")

st.title("📊 Retail / E-Commerce Sales Analytics")
st.markdown("Analysis of 100k+ orders from the Olist Brazilian e-commerce platform (2016-2018)")


# ---- LOAD DATA ----
@st.cache_data
def load_data():
    df = pd.read_csv('data/order_full_clean.csv')
    df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
    return df

df = load_data()


# ---- RFM COMPUTATION ----
@st.cache_data
def compute_rfm(df):
    reference_date = df['order_purchase_timestamp'].max() + pd.Timedelta(days=1)

    rfm = df.groupby('customer_unique_id').agg(
        recency=('order_purchase_timestamp', lambda x: (reference_date - x.max()).days),
        frequency=('order_id', 'nunique'),
        monetary=('item_revenue', 'sum')
    ).reset_index()

    rfm['R_score'] = pd.qcut(rfm['recency'], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm['M_score'] = pd.qcut(rfm['monetary'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm['F_score'] = rfm['frequency'].apply(lambda x: 2 if x > 1 else 1)

    def segment_customer(row):
        if row['R_score'] >= 4 and row['M_score'] >= 4:
            return 'Champions'
        elif row['R_score'] >= 4 and row['M_score'] < 4:
            return 'New / Promising'
        elif row['R_score'] < 3 and row['M_score'] >= 4:
            return 'At Risk (High Value)'
        elif row['R_score'] < 3 and row['M_score'] < 3:
            return 'Lost / Hibernating'
        else:
            return 'Needs Attention'

    rfm['segment'] = rfm.apply(segment_customer, axis=1)
    return rfm

rfm = compute_rfm(df)


# ---- SELLER PERFORMANCE COMPUTATION ----
@st.cache_data
def compute_seller_performance(df):
    seller_performance = df.groupby('seller_id').agg(
        total_revenue=('item_revenue', 'sum'),
        total_orders=('order_id', 'nunique'),
        avg_review_score=('review_score', 'mean'),
        avg_delivery_days=('delivery_days', 'mean')
    ).reset_index()

    seller_performance = seller_performance[seller_performance['total_orders'] >= 5]
    return seller_performance

seller_performance = compute_seller_performance(df)


# ---- SIDEBAR FILTERS ----
st.sidebar.header("Filters")

states = ['All'] + sorted(df['customer_state'].dropna().unique().tolist())
selected_state = st.sidebar.selectbox("Customer State", states)

categories = ['All'] + sorted(df['product_category_name_english'].dropna().unique().tolist())
selected_category = st.sidebar.selectbox("Product Category", categories)

min_date = df['order_purchase_timestamp'].min().date()
max_date = df['order_purchase_timestamp'].max().date()
date_range = st.sidebar.date_input(
    "Order Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

# apply filters
filtered_df = df.copy()

if selected_state != 'All':
    filtered_df = filtered_df[filtered_df['customer_state'] == selected_state]

if selected_category != 'All':
    filtered_df = filtered_df[filtered_df['product_category_name_english'] == selected_category]

if len(date_range) == 2:
    filtered_df = filtered_df[
        (filtered_df['order_purchase_timestamp'].dt.date >= date_range[0]) &
        (filtered_df['order_purchase_timestamp'].dt.date <= date_range[1])
    ]

if len(filtered_df) == 0:
    st.warning("No data matches your current filter selection. Try a different combination.")
    st.stop()

st.sidebar.markdown(f"**Showing {len(filtered_df):,} rows**")


# ---- KEY METRICS ----
col1, col2, col3 = st.columns(3)
col1.metric("Total Revenue", f"R$ {filtered_df['item_revenue'].sum():,.0f}")
col2.metric("Total Orders", f"{filtered_df['order_id'].nunique():,}")
col3.metric("Avg Delivery Days", f"{filtered_df['delivery_days'].mean():.1f}")

st.divider()


# ---- CHART 1: Top categories by revenue ----
st.subheader("Top 10 Categories by Revenue")
category_revenue = (
    filtered_df.groupby('product_category_name_english')['item_revenue']
    .sum()
    .sort_values(ascending=False)
    .head(10)
)
fig1 = px.bar(
    x=category_revenue.values,
    y=category_revenue.index,
    orientation='h',
    labels={'x': 'Total Revenue (R$)', 'y': 'Category'}
)
st.plotly_chart(fig1, use_container_width=True)


# ---- CHART 2: Monthly revenue trend ----
st.subheader("Monthly Revenue Trend")
filtered_df['order_month'] = filtered_df['order_purchase_timestamp'].dt.to_period('M').astype(str)
monthly_revenue = filtered_df.groupby('order_month')['item_revenue'].sum().reset_index()
fig2 = px.line(
    monthly_revenue,
    x='order_month',
    y='item_revenue',
    markers=True,
    labels={'order_month': 'Month', 'item_revenue': 'Total Revenue (R$)'}
)
st.plotly_chart(fig2, use_container_width=True)


# ---- CHART 3: Top states by revenue ----
st.subheader("Top 10 States by Revenue")
state_revenue = (
    filtered_df.groupby('customer_state')['item_revenue']
    .sum()
    .sort_values(ascending=False)
    .head(10)
)
fig3 = px.bar(
    x=state_revenue.values,
    y=state_revenue.index,
    orientation='h',
    labels={'x': 'Total Revenue (R$)', 'y': 'State'}
)
st.plotly_chart(fig3, use_container_width=True)


# ---- CHART 4: Delivery time vs review score ----
st.subheader("Average Delivery Time by Review Score")
delivery_vs_review = filtered_df.groupby('review_score')['delivery_days'].mean().reset_index()
fig4 = px.bar(
    delivery_vs_review,
    x='review_score',
    y='delivery_days',
    labels={'review_score': 'Review Score', 'delivery_days': 'Avg Delivery Days'}
)
st.plotly_chart(fig4, use_container_width=True)


# ---- CHART 5: Payment method distribution ----
st.subheader("Payment Method Distribution")
payment_dist = filtered_df.drop_duplicates('order_id')['payment_type'].value_counts().reset_index()
payment_dist.columns = ['payment_type', 'count']
fig5 = px.bar(
    payment_dist,
    x='count',
    y='payment_type',
    orientation='h',
    labels={'count': 'Number of Orders', 'payment_type': 'Payment Type'}
)
st.plotly_chart(fig5, use_container_width=True)


# ---- RFM CUSTOMER SEGMENTATION ----
st.divider()
st.header("🎯 Customer Segmentation (RFM Analysis)")
st.markdown("Customers segmented by Recency, Frequency, and Monetary value to identify retention priorities.")

segment_analysis = (
    rfm.groupby('segment')
    .agg(
        customer_count=('customer_unique_id', 'count'),
        total_revenue=('monetary', 'sum'),
        avg_revenue=('monetary', 'mean')
    )
    .sort_values('total_revenue', ascending=False)
    .reset_index()
)

col1, col2 = st.columns(2)

with col1:
    fig_count = px.bar(
        segment_analysis,
        x='segment',
        y='customer_count',
        title='Customer Count by Segment',
        labels={'segment': 'Segment', 'customer_count': 'Number of Customers'}
    )
    st.plotly_chart(fig_count, use_container_width=True)

with col2:
    fig_rev = px.bar(
        segment_analysis,
        x='segment',
        y='total_revenue',
        title='Total Revenue by Segment',
        labels={'segment': 'Segment', 'total_revenue': 'Total Revenue (R$)'}
    )
    st.plotly_chart(fig_rev, use_container_width=True)

at_risk_count = segment_analysis[segment_analysis['segment'] == 'At Risk (High Value)']['customer_count'].values[0]
at_risk_revenue = segment_analysis[segment_analysis['segment'] == 'At Risk (High Value)']['total_revenue'].values[0]

st.markdown(f"""
**Key Insight:** The median customer places only **1 order** — Olist is dominated by one-time buyers.
The **"At Risk (High Value)"** segment ({at_risk_count:,} customers)
represents **R$ {at_risk_revenue:,.0f}** in historical revenue
from customers who haven't purchased recently — the single largest opportunity for targeted win-back campaigns.
""")


# ---- SELLER PERFORMANCE ----
st.divider()
st.header("🏪 Seller Performance Analysis")
st.markdown("Identifying sellers whose delivery performance may be driving lower customer satisfaction.")

fig_seller = px.scatter(
    seller_performance,
    x='avg_delivery_days',
    y='avg_review_score',
    size='total_orders',
    hover_data=['seller_id', 'total_revenue'],
    title='Seller Delivery Speed vs. Average Review Score',
    labels={'avg_delivery_days': 'Average Delivery Days', 'avg_review_score': 'Average Review Score'},
    opacity=0.5
)
st.plotly_chart(fig_seller, use_container_width=True)

underperformers = seller_performance[
    (seller_performance['avg_review_score'] < 3.5) &
    (seller_performance['avg_delivery_days'] > 15) &
    (seller_performance['total_orders'] >= 10)
].sort_values('total_orders', ascending=False)

underperformer_revenue = underperformers['total_revenue'].sum()
underperformer_orders = underperformers['total_orders'].sum()

st.markdown(f"""
**Key Insight:** **{len(underperformers)} sellers** (10+ orders each) show both slow delivery (15+ days average)
and low satisfaction (below 3.5 average review score), collectively representing
**R$ {underperformer_revenue:,.2f}** in revenue across **{underperformer_orders:,} orders**.
""")

st.subheader("Underperforming Sellers (Slow Delivery + Low Reviews)")
st.dataframe(
    underperformers[['seller_id', 'total_orders', 'avg_review_score', 'avg_delivery_days', 'total_revenue']]
    .head(10)
    .style.format({'avg_review_score': '{:.2f}', 'avg_delivery_days': '{:.1f}', 'total_revenue': 'R$ {:,.2f}'})
)


# ---- FINAL KEY INSIGHT ----
st.divider()
st.markdown(
    "**Key Insight:** Orders with 1-star reviews take nearly 2x longer to deliver than 5-star orders — "
    "delivery speed is one of the strongest levers for improving customer satisfaction."
)