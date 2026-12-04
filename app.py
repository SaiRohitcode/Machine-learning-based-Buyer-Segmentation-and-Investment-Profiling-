
import streamlit as st
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram
from run_analysis import run_analysis

st.set_page_config(
    page_title="Real Estate Buyer Segmentation",
    page_icon="🏢",
    layout="wide"
)

st.title("Machine Learning-Based Buyer Segmentation")
st.caption("Investment Profiling for Real Estate Market Intelligence")

@st.cache_data(show_spinner="Analyzing buyer and property data...")
def load_data():
    return run_analysis()

results=load_data()

data=results["clustered_data"]
profiles=results["profiles"]
evaluation=results["clustering"]["evaluation"]
comparison=results["clustering"]["comparison"]

# Sidebar filters
st.sidebar.header("Buyer Filters")

countries=st.sidebar.multiselect(
    "Country",sorted(data["country"].dropna().unique())
)

regions=st.sidebar.multiselect(
    "Region",sorted(data["region"].dropna().unique())
)

purposes=st.sidebar.multiselect(
    "Acquisition Purpose",
    sorted(data["acquisition_purpose"].dropna().unique())
)

client_types=st.sidebar.multiselect(
    "Client Type",sorted(data["client_type"].dropna().unique())
)

# Apply filters
filtered=data.copy()

if countries:
    filtered=filtered[filtered["country"].isin(countries)]

if regions:
    filtered=filtered[filtered["region"].isin(regions)]

if purposes:
    filtered=filtered[filtered["acquisition_purpose"].isin(purposes)]

if client_types:
    filtered=filtered[filtered["client_type"].isin(client_types)]

if filtered.empty:
    st.warning("No buyers match the selected filters.")
    st.stop()

# KPIs
total_buyers=filtered["client_id"].nunique()

investment_buyers=(
    filtered["acquisition_purpose"].str.casefold()=="investment"
).sum()

loan_buyers=(
    filtered["loan_applied"].str.casefold().isin(["yes","true","1"])
).sum()

company_buyers=(
    filtered["client_type"].str.casefold().isin(["company","corporate"])
).sum()

c1,c2,c3,c4=st.columns(4)
c1.metric("Total Buyers",total_buyers)
c2.metric("Investment Buyers",int(investment_buyers))
c3.metric("Loan Applicants",int(loan_buyers))
c4.metric("Corporate Buyers",int(company_buyers))

tab1,tab2,tab3,tab4=st.tabs([
    "Overview",
    "Investor Behavior",
    "Geographic Analysis",
    "Segment Insights"
])

# TAB 1: BUYER SEGMENTATION OVERVIEW
with tab1:
    st.subheader("Buyer Distribution Across Four Clusters")

    cluster_counts=(
        filtered.groupby("Cluster")
        .size().reset_index(name="Buyers")
    )

    col1,col2=st.columns(2)

    with col1:
        fig=px.pie(
            cluster_counts,
            names="Cluster",
            values="Buyers",
            hole=0.4,
            title="Cluster Distribution"
        )
        st.plotly_chart(fig,use_container_width=True)

    with col2:
        fig=px.bar(
            cluster_counts,
            x="Cluster",
            y="Buyers",
            color="Cluster",
            title="Buyers per Cluster"
        )
        st.plotly_chart(fig,use_container_width=True)

    st.subheader("Exploratory Data Analysis")

    col1,col2=st.columns(2)

    with col1:
        fig=px.histogram(
            filtered,
            x="Age",
            nbins=20,
            title="Buyer Age Distribution"
        )
        st.plotly_chart(fig,use_container_width=True)

    with col2:
        fig=px.histogram(
            filtered,
            x="satisfaction_score",
            title="Customer Satisfaction Distribution"
        )
        st.plotly_chart(fig,use_container_width=True)

    st.subheader("Clustering Evaluation")

    st.write("Elbow Method")

    fig=px.line(
        evaluation,
        x="Clusters",
        y="WCSS",
        markers=True,
        title="Elbow Method - WCSS"
    )
    st.plotly_chart(fig,use_container_width=True)

    st.write("Silhouette Score")

    fig=px.line(
        evaluation,
        x="Clusters",
        y="Silhouette Score",
        markers=True,
        title="Silhouette Score by Cluster Count"
    )
    st.plotly_chart(fig,use_container_width=True)

    st.write("Four-Cluster Model Comparison")
    st.dataframe(comparison,use_container_width=True)

    st.write(
        "Four clusters are used for the required buyer-persona analysis. "
        "The evaluation table shows how this choice compares with other "
        "cluster counts."
    )

    st.subheader("Hierarchical Clustering Dendrogram")

    fig,ax=plt.subplots(figsize=(12,5))

    dendrogram(
        results["clustering"]["dendrogram_data"],
        truncate_mode="lastp",
        p=20,
        ax=ax
    )

    ax.set_xlabel("Buyer Groups")
    ax.set_ylabel("Distance")
    ax.set_title("Hierarchical Clustering")

    st.pyplot(fig)
    plt.close(fig)

# TAB 2: INVESTOR BEHAVIOR
with tab2:
    st.subheader("Investment Patterns by Cluster")

    purpose=(
        filtered.groupby(["Cluster","acquisition_purpose"])
        .size().reset_index(name="Buyers")
    )

    fig=px.bar(
        purpose,
        x="Cluster",
        y="Buyers",
        color="acquisition_purpose",
        barmode="group",
        title="Investment Purpose by Cluster"
    )
    st.plotly_chart(fig,use_container_width=True)

    loan=(
        filtered.groupby(["Cluster","loan_applied"])
        .size().reset_index(name="Buyers")
    )

    fig=px.bar(
        loan,
        x="Cluster",
        y="Buyers",
        color="loan_applied",
        barmode="group",
        title="Loan Behavior by Cluster"
    )
    st.plotly_chart(fig,use_container_width=True)

    property_count=(
        filtered.groupby("Cluster")["property_count"]
        .mean().reset_index()
    )

    fig=px.bar(
        property_count,
        x="Cluster",
        y="property_count",
        title="Average Properties Purchased"
    )
    st.plotly_chart(fig,use_container_width=True)

    purchase_value=(
        filtered.groupby("Cluster")["total_purchase_value"]
        .mean().reset_index()
    )

    fig=px.bar(
        purchase_value,
        x="Cluster",
        y="total_purchase_value",
        title="Average Purchase Value by Cluster"
    )
    st.plotly_chart(fig,use_container_width=True)

    satisfaction=(
        filtered.groupby("Cluster")["satisfaction_score"]
        .mean().reset_index()
    )

    fig=px.bar(
        satisfaction,
        x="Cluster",
        y="satisfaction_score",
        title="Customer Satisfaction by Cluster"
    )
    st.plotly_chart(fig,use_container_width=True)

# TAB 3: GEOGRAPHIC BUYER ANALYSIS
with tab3:
    st.subheader("Geographic Buyer Distribution")

    country_data=(
        filtered.groupby("country")
        .size().reset_index(name="Buyers")
    )

    fig=px.choropleth(
        country_data,
        locations="country",
        locationmode="country names",
        color="Buyers",
        hover_name="country",
        title="Buyer Distribution by Country",
        color_continuous_scale="Blues"
    )

    st.plotly_chart(fig,use_container_width=True)

    st.subheader("Buyer Segments by Country")

    country_cluster=(
        filtered.groupby(["country","Cluster"])
        .size().reset_index(name="Buyers")
    )

    fig=px.scatter_geo(
        country_cluster,
        locations="country",
        locationmode="country names",
        color="Cluster",
        size="Buyers",
        hover_name="country",
        title="Geographic Distribution of Buyer Clusters"
    )

    st.plotly_chart(fig,use_container_width=True)

    st.subheader("Buyer Segments by Region")

    region_cluster=(
        filtered.groupby(["region","Cluster"])
        .size().reset_index(name="Buyers")
    )

    fig=px.bar(
        region_cluster,
        x="region",
        y="Buyers",
        color="Cluster",
        barmode="group",
        title="Cluster Distribution by Region"
    )

    st.plotly_chart(fig,use_container_width=True)

    purpose_region=(
        filtered.groupby(["region","acquisition_purpose"])
        .size().reset_index(name="Buyers")
    )

    fig=px.bar(
        purpose_region,
        x="region",
        y="Buyers",
        color="acquisition_purpose",
        barmode="group",
        title="Investment Purpose by Region"
    )

    st.plotly_chart(fig,use_container_width=True)

# TAB 4: SEGMENT INSIGHTS
with tab4:
    st.subheader("Four Buyer Segment Profiles")

    selected_profiles=profiles[
        profiles["Cluster"].isin(filtered["Cluster"].unique())
    ]

    st.dataframe(
        selected_profiles.round(2),
        use_container_width=True
    )

    selected_cluster=st.selectbox(
        "Select Buyer Cluster",
        sorted(filtered["Cluster"].unique())
    )

    cluster_data=filtered[
        filtered["Cluster"]==selected_cluster
    ]

    cluster_profile=profiles[
        profiles["Cluster"]==selected_cluster
    ].iloc[0]

    st.subheader(
        f"Cluster {selected_cluster}: {cluster_profile['Buyer_Type']}"
    )

    c1,c2,c3=st.columns(3)

    c1.metric(
        "Total Buyers",
        cluster_data["client_id"].nunique()
    )

    c2.metric(
        "Average Age",
        round(cluster_data["Age"].mean(),2)
    )

    c3.metric(
        "Average Satisfaction",
        round(cluster_data["satisfaction_score"].mean(),2)
    )

    c1,c2,c3=st.columns(3)

    c1.metric(
        "Investment Buyers",
        f"{cluster_profile['Investment_Percentage']:.1f}%"
    )

    c2.metric(
        "Corporate Buyers",
        f"{cluster_profile['Company_Percentage']:.1f}%"
    )

    c3.metric(
        "Loan Applicants",
        f"{cluster_profile['Loan_Percentage']:.1f}%"
    )

    st.write("Average Property Purchase Value:")
    st.write(
        f"${cluster_data['total_purchase_value'].mean():,.2f}"
    )

    st.write("Average Properties Purchased:")
    st.write(
        round(cluster_data["property_count"].mean(),2)
    )

    st.write("Dominant Country:",cluster_profile["country_Dominant"])
    st.write("Dominant Region:",cluster_profile["region_Dominant"])
    st.write("Dominant Client Type:",cluster_profile["client_type_Dominant"])
    st.write("Dominant Acquisition Purpose:",cluster_profile["acquisition_purpose_Dominant"])

    st.subheader("Buyer Records")
    st.dataframe(cluster_data,use_container_width=True)

    csv=cluster_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Selected Cluster",
        csv,
        f"cluster_{selected_cluster}.csv",
        "text/csv"
    )
