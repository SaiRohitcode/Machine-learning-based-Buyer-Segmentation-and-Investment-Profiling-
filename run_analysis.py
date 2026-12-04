
from src.data_cleaning import clean_data
from src.data_integration import integrate_data
from src.eda import perform_eda
from src.preprocessing import preprocess_data
from src.clustering import perform_clustering
from src.cluster_analysis import analyze_clusters

def run_analysis():
    print("\nSTEP 1: DATA CLEANING")
    clients,properties=clean_data()

    print("\nSTEP 2: DATA INTEGRATION")
    data=integrate_data(clients,properties)

    print("\nSTEP 3: EXPLORATORY DATA ANALYSIS")
    summary=perform_eda(data,properties)

    print("\nSTEP 4: FEATURE ENCODING AND SCALING")
    X,preprocessor,label_encoded,label_mappings=preprocess_data(data)

    print("\nSTEP 5: CLUSTERING")
    clustering=perform_clustering(X)

    print("\nSTEP 6: CLUSTER INTERPRETATION")
    clustered_data,profiles=analyze_clusters(
        data,clustering["labels"]
    )

    print("\nPROJECT COMPLETED")
    print("Total Buyers:",len(clustered_data))
    print("Final Clusters:",clustered_data["Cluster"].nunique())

    return {
        "clients":clients,
        "properties":properties,
        "data":data,
        "summary":summary,
        "X":X,
        "preprocessor":preprocessor,
        "label_encoded":label_encoded,
        "label_mappings":label_mappings,
        "clustering":clustering,
        "clustered_data":clustered_data,
        "profiles":profiles
    }

if __name__=="__main__":
    run_analysis()
