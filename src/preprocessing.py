
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler,OneHotEncoder,LabelEncoder
from sklearn.compose import ColumnTransformer

def preprocess_data(data):
    numerical_columns=[
        "Age","satisfaction_score","property_count",
        "total_purchase_value","average_property_price",
        "average_floor_area","average_price_per_sqft"
    ]

    categorical_columns=[
        "client_type","gender","country","region",
        "acquisition_purpose","loan_applied","referral_channel"
    ]

    # Label Encoding
    label_encoded=data[categorical_columns].copy()
    label_mappings={}

    for col in categorical_columns:
        encoder=LabelEncoder()
        label_encoded[col]=encoder.fit_transform(
            label_encoded[col].astype(str)
        )
        label_mappings[col]=dict(
            zip(encoder.classes_,encoder.transform(encoder.classes_))
        )

    # Prepare numerical features
    numeric_data=data[numerical_columns].copy()

    purchase_columns=[
        "total_purchase_value","average_property_price",
        "average_floor_area","average_price_per_sqft"
    ]

    for col in purchase_columns:
        numeric_data[col]=np.log1p(numeric_data[col].clip(lower=0))

    categorical_data=data[categorical_columns].fillna("Unknown").astype(str)

    # One-Hot Encoding and Standard Scaling
    preprocessor=ColumnTransformer(
        transformers=[
            ("num",StandardScaler(),numerical_columns),
            ("cat",OneHotEncoder(handle_unknown="ignore"),categorical_columns)
        ]
    )

    X_data=pd.concat([numeric_data,categorical_data],axis=1)
    X=preprocessor.fit_transform(X_data)

    X=X.toarray() if hasattr(X,"toarray") else X

    print("\nFeature Preprocessing Completed")
    print("Label Encoding Completed")
    print("One-Hot Encoding Completed")
    print("Standard Scaling Completed")
    print("Final Feature Shape:",X.shape)

    return X,preprocessor,label_encoded,label_mappings
