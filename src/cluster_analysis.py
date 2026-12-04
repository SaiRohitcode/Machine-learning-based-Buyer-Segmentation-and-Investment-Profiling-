
import numpy as np
import pandas as pd

def analyze_clusters(data,labels):
    data=data.copy()
    data["Cluster"]=labels

    profiles=data.groupby("Cluster").agg(
        Buyer_Count=("client_id","nunique"),
        Average_Age=("Age","mean"),
        Average_Satisfaction=("satisfaction_score","mean"),
        Average_Property_Count=("property_count","mean"),
        Average_Purchase_Value=("total_purchase_value","mean"),
        Average_Property_Price=("average_property_price","mean"),
        Average_Floor_Area=("average_floor_area","mean"),
        Investment_Percentage=("acquisition_purpose",
            lambda x:(x.str.casefold()=="investment").mean()*100),
        Company_Percentage=("client_type",
            lambda x:x.str.casefold().isin(["company","corporate"]).mean()*100),
        Loan_Percentage=("loan_applied",
            lambda x:x.str.casefold().isin(["yes","true","1"]).mean()*100)
    ).reset_index()

    # Dominant geographic and buyer characteristics
    for col in [
        "country","region","client_type",
        "acquisition_purpose","referral_channel"
    ]:
        dominant=data.groupby("Cluster")[col].agg(
            lambda x:x.mode().iloc[0] if not x.mode().empty else "Unknown"
        )
        profiles[col+"_Dominant"]=profiles["Cluster"].map(dominant)

    # Assign descriptive names based on actual profiles
    profiles["Buyer_Type"]="General Buyer Segment"

    remaining=set(profiles["Cluster"])

    # Identify corporate segment
    corporate=profiles.loc[
        profiles["Company_Percentage"].idxmax(),"Cluster"
    ]
    if profiles.loc[profiles["Cluster"]==corporate,"Company_Percentage"].iloc[0]>0:
        profiles.loc[profiles["Cluster"]==corporate,"Buyer_Type"]="Corporate Buyers"
        remaining.discard(corporate)

    # Identify high-value segment
    candidates=profiles[profiles["Cluster"].isin(remaining)]
    if len(candidates):
        luxury=candidates["Average_Purchase_Value"].idxmax()
        luxury_cluster=profiles.loc[luxury,"Cluster"]
        profiles.loc[profiles["Cluster"]==luxury_cluster,"Buyer_Type"]="High-Value Buyers"
        remaining.discard(luxury_cluster)

    # Identify investment-oriented segment
    candidates=profiles[profiles["Cluster"].isin(remaining)]
    if len(candidates):
        investment=candidates["Investment_Percentage"].idxmax()
        investment_cluster=profiles.loc[investment,"Cluster"]
        profiles.loc[profiles["Cluster"]==investment_cluster,"Buyer_Type"]="Investment-Oriented Buyers"
        remaining.discard(investment_cluster)

    # Identify remaining younger and loan-applicant segment
    for cluster in remaining:
        profiles.loc[profiles["Cluster"]==cluster,"Buyer_Type"]="Potential First-Time Buyers"

    print("\nFOUR BUYER SEGMENT PROFILES")
    print(profiles.round(2))

    return data,profiles
