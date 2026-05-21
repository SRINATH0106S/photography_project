import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import silhouette_score

# -----------------------
# 1. Load Dataset
# -----------------------
df = pd.read_csv("clean_event_classification_dataset.csv")
# This CSV must have columns: 'text' and 'label'
print(f"Loaded dataset with {len(df)} rows")
print(df['label'].value_counts())

# -----------------------
# 2. Vectorize Text
# -----------------------
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
X = tfidf.fit_transform(df['text'])
y_true = df['label'].values

# -----------------------
# 3. Train K-Means
# -----------------------
n_clusters = len(set(y_true))  # match number of unique labels
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
kmeans.fit(X)
y_clusters = kmeans.labels_

# -----------------------
# 4. Map clusters to actual labels
# -----------------------
# We find the most common true label in each cluster and map
cluster_to_label = {}
for cluster_id in range(n_clusters):
    mask = (y_clusters == cluster_id)
    if np.sum(mask) == 0:
        continue
    most_common_label = pd.Series(y_true[mask]).mode()[0]
    cluster_to_label[cluster_id] = most_common_label

# Apply mapping to cluster assignments
y_pred = [cluster_to_label.get(c) for c in y_clusters]

# -----------------------
# 5. Accuracy & Metrics
# -----------------------
acc = accuracy_score(y_true, y_pred)
print(f"\nModel Accuracy: {acc:.4f}")

print("\nClassification Report:")
print(classification_report(y_true, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

# -----------------------
# 6. Clustering Quality (optional)
# -----------------------
sil_score = silhouette_score(X, y_clusters)
print(f"\nSilhouette Score (clustering quality): {sil_score:.4f}")
