# Artificial Intelligence Project 
import pandas as pd
import matplotlib.pyplot as plt 
from sklearn.cluster import KMeans


#using Mall_Customers excel sheet as dataset
file_path = "Mall_Customers.xlsx"
data = pd.read_excel(file_path)
print(data.head())

# excel column headings set as variables
x = 'Annual Income (k$)'
y = 'Spending Score (1-100)'

# elbow method to find best k value 
features = data[[x, y]]
inertia = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(features)
    inertia.append(kmeans.inertia_)

plt.plot(range(1, 11), inertia, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')
plt.show()

features = data[[x, y]]

#implementing kmeans algorithm
k = 5 # number of clusters
kmeans = KMeans(n_clusters=k, random_state=50)
data['Cluster'] = kmeans.fit_predict(features)

print(data[[x,y,'Cluster']])

plt.scatter(data[x], data[y], c=data['Cluster'], cmap='viridis', s=50)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=200, c='red', label='Centroids')
plt.ylabel(x)
plt.xlabel(y)
plt.title('K-Means Clustering of Mall Customers')
plt.legend()
plt.show()