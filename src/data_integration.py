
def integrate_data(clients,properties):
    sold=properties[
        (properties["listing_status"]=="Sold") &
        (properties["client_ref"].notna())
    ].copy()

    sold=sold[sold["client_ref"].str.strip()!=""]

    summary=sold.groupby("client_ref").agg(
        property_count=("listing_id","count"),
        total_purchase_value=("sale_price","sum"),
        average_property_price=("sale_price","mean"),
        average_floor_area=("floor_area_sqft","mean"),
        total_floor_area=("floor_area_sqft","sum"),
        apartment_count=("unit_category",lambda x:
            x.str.casefold().eq("apartment").sum()),
        office_count=("unit_category",lambda x:
            x.str.casefold().eq("office").sum())
    ).reset_index()

    summary=summary.rename(columns={"client_ref":"client_id"})

    data=clients.merge(summary,on="client_id",how="left")

    numeric_columns=[
        "property_count","total_purchase_value",
        "average_property_price","average_floor_area",
        "total_floor_area","apartment_count","office_count"
    ]

    data[numeric_columns]=data[numeric_columns].fillna(0)

    data["average_price_per_sqft"]=0

    mask=data["total_floor_area"]>0

    data.loc[mask,"average_price_per_sqft"]=(
        data.loc[mask,"total_purchase_value"]/
        data.loc[mask,"total_floor_area"]
    )

    print("Data Integration Completed")
    print("Total Buyers:",len(data))
    print("Buyers with Recorded Purchases:",(data["property_count"]>0).sum())

    return data
