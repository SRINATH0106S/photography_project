import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import random

def preprocess_and_vectorize(texts, vectorizer=None):
    """
    Vectorize input texts using TF-IDF.
    If vectorizer is provided, use it to transform;
    else, fit a new vectorizer and transform.
    Returns vectorized features and the vectorizer.
    """
    if vectorizer is None:
        vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words='english')
        features = vectorizer.fit_transform(texts)
    else:
        features = vectorizer.transform(texts)
    return features, vectorizer

def train_kmeans(features, n_clusters=5):
    """
    Train K-Means clustering on feature vectors.
    Returns the trained model.
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(features)
    return kmeans

def evaluate_clustering(features, labels):
    """
    Evaluate clustering quality using silhouette score.
    """
    score = silhouette_score(features, labels)
    print(f"Silhouette Score: {score:.4f}")

def assign_clusters(kmeans_model, vectorizer, new_texts):
    """
    Assign cluster labels to new texts using fitted vectorizer and KMeans model.
    Returns the predicted cluster labels.
    """
    vect_features = vectorizer.transform(new_texts)
    pred_clusters = kmeans_model.predict(vect_features)
    return pred_clusters

def print_cluster_samples(df_texts, cluster_labels, n_samples=3):
    """
    Print some sample texts from each cluster to interpret.
    """
    df = pd.DataFrame({'text': df_texts, 'cluster': cluster_labels})
    clusters = df['cluster'].unique()

    for cluster in clusters:
        print(f"\nCluster {cluster} sample texts:")
        samples = df[df['cluster'] == cluster]['text'].sample(n=min(n_samples, df[df['cluster'] == cluster].shape[0]), random_state=42)
        for i, text in enumerate(samples, 1):
            print(f"{i}. {text}")

def main():
    # 1. Load your labeled dataset (for fitting vectorizer and clustering)
    df = pd.read_csv('clean_event_classification_dataset.csv')
    print(f"Loaded labeled dataset with {len(df)} samples")

    # 2. Preprocess and vectorize labeled event descriptions
    X_features, tfidf_vectorizer = preprocess_and_vectorize(df['text'])

    # 3. Train K-Means clustering on labeled data feature vectors
    n_clusters = 5  # Choose an estimated number of clusters (e.g., number of event types)
    kmeans_model = train_kmeans(X_features, n_clusters=n_clusters)

    # 4. Evaluate clustering performance (internal metric)
    evaluate_clustering(X_features, kmeans_model.labels_)

    # 5. Example new/unseen event descriptions (user input or unlabeled dataset)
    new_event_texts = [
        "Photoshoot for a grand wedding ceremony in the city gardens",
        "Team building event for a multinational corporation",
        "My son's 10th birthday party with magicians and games",
        "Rock band concert happening downtown this Saturday",
        "Football match finals at the national stadium",
        "Heavy rainfall expected in the northern regions next week",
        "New breakthrough in artificial intelligence technology announced",
        "Delicious homemade pasta recipe with fresh basil and tomatoes",
        "Stock markets closed higher after a day of volatile trading",
        "The history and architecture of medieval castles in Europe"

    ]

    # 6. Assign cluster labels to new data
    predicted_clusters = assign_clusters(kmeans_model, tfidf_vectorizer, new_event_texts)

    # 7. Show new texts with their predicted clusters
    print("\nNew event descriptions with predicted cluster assignments:")
    for text, cluster_id in zip(new_event_texts, predicted_clusters):
        print(f"Description: {text}\nPredicted Cluster: {cluster_id}\n{'-'*40}")

    # Optional: Show example samples for each cluster on original dataset to help interpret clusters
    print_cluster_samples(df['text'], kmeans_model.labels_, n_samples=3)

if __name__ == "__main__":
    main()

