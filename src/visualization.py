
def create_visualizations(data):
    charts={}

    charts["cluster_distribution"]=(
        data.groupby("Cluster").size().reset_index(name="Buyers")
    )

    charts["purpose_by_cluster"]=(
        data.groupby(["Cluster","acquisition_purpose"])
        .size().reset_index(name="Buyers")
    )

    charts["loan_by_cluster"]=(
        data.groupby(["Cluster","loan_applied"])
        .size().reset_index(name="Buyers")
    )

    charts["client_type_by_cluster"]=(
        data.groupby(["Cluster","client_type"])
        .size().reset_index(name="Buyers")
    )

    charts["region_by_cluster"]=(
        data.groupby(["region","Cluster"])
        .size().reset_index(name="Buyers")
    )

    charts["country_distribution"]=(
        data.groupby("country").size().reset_index(name="Buyers")
    )

    charts["purchase_value_by_cluster"]=(
        data.groupby("Cluster")["total_purchase_value"]
        .mean().reset_index()
    )

    charts["satisfaction_by_cluster"]=(
        data.groupby("Cluster")["satisfaction_score"]
        .mean().reset_index()
    )

    return charts
