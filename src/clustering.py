
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans,AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage

def perform_clustering(X):
    if len(X)<8:
        raise ValueError("At least 8 buyers are required for cluster evaluation.")

    rng=np.random.RandomState(42)
    sample_size=min(1000,len(X))
    sample_indices=np.sort(
        rng.choice(len(X),sample_size,replace=False)
    )
    X_sample=X[sample_indices]

    evaluation=[]

    # Evaluate different cluster counts
    for k in range(2,min(8,len(X)-1)+1):
        model=KMeans(n_clusters=k,random_state=42,n_init=10)
        labels=model.fit_predict(X)

        sample_labels=labels[sample_indices]

        score=silhouette_score(X_sample,sample_labels)

        evaluation.append({
            "Clusters":k,
            "WCSS":model.inertia_,
            "Silhouette Score":score
        })

    evaluation=pd.DataFrame(evaluation)

    # Select four clusters for the required buyer segmentation
    kmeans=KMeans(n_clusters=4,random_state=42,n_init=10)
    kmeans_labels=kmeans.fit_predict(X)

    # K-Means evaluation on the same sample used for Hierarchical
    kmeans_sample_labels=kmeans_labels[sample_indices]
    kmeans_score=silhouette_score(X_sample,kmeans_sample_labels)

    # Hierarchical clustering with four clusters
    hierarchical=AgglomerativeClustering(
        n_clusters=4,
        linkage="ward"
    )

    hierarchical_labels=hierarchical.fit_predict(X_sample)
    hierarchical_score=silhouette_score(
        X_sample,hierarchical_labels
    )

    # Dendrogram
    dendrogram_data=linkage(X_sample,method="ward")

    comparison=pd.DataFrame({
        "Model":["K-Means","Hierarchical"],
        "Clusters":[4,4],
        "Silhouette Score":[kmeans_score,hierarchical_score]
    })

    print("\nCLUSTER EVALUATION")
    print(evaluation.round(4))

    print("\nFOUR-CLUSTER MODEL COMPARISON")
    print(comparison.round(4))

    return {
        "labels":kmeans_labels,
        "evaluation":evaluation,
        "comparison":comparison,
        "best_k":int(
            evaluation.loc[
                evaluation["Silhouette Score"].idxmax(),"Clusters"
            ]
        ),
        "kmeans_score":kmeans_score,
        "hierarchical_score":hierarchical_score,
        "dendrogram_data":dendrogram_data
    }
