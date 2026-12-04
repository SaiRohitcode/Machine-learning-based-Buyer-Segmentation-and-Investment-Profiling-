
def perform_eda(data,properties):
    print("\nEXPLORATORY DATA ANALYSIS")

    print("\nDataset Shape:",data.shape)

    print("\nNumerical Summary:")
    print(data.describe(include="number").round(2))

    print("\nMissing Values:")
    print(data.isnull().sum())

    columns=[
        "client_type","gender","country","region",
        "acquisition_purpose","loan_applied","referral_channel"
    ]

    for col in columns:
        print(f"\n{col} Distribution:")
        print(data[col].value_counts())

    print("\nProperty Status:")
    print(properties["listing_status"].value_counts())

    print("\nProperty Category:")
    print(properties["unit_category"].value_counts())

    return data.describe(include="all").transpose()
