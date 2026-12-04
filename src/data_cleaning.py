
import pandas as pd

def clean_data():
    clients=pd.read_csv("data/clients.csv")
    properties=pd.read_csv("data/properties.csv")

    clients=clients.drop_duplicates(subset="client_id").copy()
    properties=properties.drop_duplicates(subset="listing_id").copy()

    client_columns=[
        "client_type","gender","country","region",
        "acquisition_purpose","loan_applied","referral_channel"
    ]

    for col in client_columns:
        clients[col]=clients[col].astype("string").str.strip()
        clients[col]=clients[col].fillna("Unknown")

    clients["date_of_birth"]=pd.to_datetime(
        clients["date_of_birth"],format="mixed",errors="coerce"
    )

    today=pd.Timestamp.today().normalize()
    clients["Age"]=((today-clients["date_of_birth"]).dt.days/365.25).round()

    clients.loc[(clients["Age"]<18)|(clients["Age"]>100),"Age"]=pd.NA
    clients["Age"]=clients["Age"].fillna(clients["Age"].median())

    clients["satisfaction_score"]=pd.to_numeric(
        clients["satisfaction_score"],errors="coerce"
    )
    clients["satisfaction_score"]=clients["satisfaction_score"].fillna(
        clients["satisfaction_score"].median()
    )

    clients=clients.drop(
        columns=["first_name","last_name","date_of_birth"],
        errors="ignore"
    )

    properties["transaction_date"]=pd.to_datetime(
        properties["transaction_date"],format="mixed",errors="coerce"
    )

    properties["sale_price"]=(
        properties["sale_price"].astype("string")
        .str.replace("$","",regex=False)
        .str.replace(",","",regex=False)
    )
    properties["sale_price"]=pd.to_numeric(
        properties["sale_price"],errors="coerce"
    )

    properties["floor_area_sqft"]=pd.to_numeric(
        properties["floor_area_sqft"],errors="coerce"
    )

    for col in ["client_ref","unit_category","listing_status"]:
        properties[col]=properties[col].astype("string").str.strip()

    properties["listing_status"]=properties["listing_status"].str.title()

    print("Data Cleaning Completed")
    print("Clients:",len(clients))
    print("Properties:",len(properties))

    return clients,properties
