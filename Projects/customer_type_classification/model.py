#--This is the model section which solves the problem in the data of unsupervised learning algorithms 
#--This is to find the hidden patterns of purchasing using K-means algorithm 
# --K-means is simple algorithm first we plot the data and then randomly cluster(grouping the datas ) with respective their centroid. The centroid also randomly 
    # and then we find the means of the each cluster and calculate the distance of the datapoints and the means of the cluster later we would shift the data according to the 
    # nearest cenntroid and the make the cluster more sharp as the data will be near respect to the centroid .
# -- Before that i will do dimensionality reduction using PCA so my data will be closer and least computational power will be used for it .
import pandas as pd 
import torch 
import plotly.express as px 
from sklearn import decomposition , preprocessing


# Loading from CSV
raw_data  = pd.read_csv("/home/icave/Documents/AI/ClassicalProjects/CustomerTypeClassification/testing_sample.csv").head(20)


print(raw_data)
# Converting nnumpy_array for all the columns 
numpy_array_data =   raw_data.select_dtypes(include="number").to_numpy()


# Converting to tensor data 
pca = decomposition.PCA(n_components=3)
compressed_data = pca.fit_transform(numpy_array_data)
tensor_data = torch.tensor(data= compressed_data , dtype=torch.float32)

print("brfore PCA shape", numpy_array_data)
print("shape of the tensor data", tensor_data.shape)


rows, col = tensor_data.shape

# Now here we create  kMeans Models
class KMeans:
    def __init__(self, k ,data ):
        self.k = k
        self.data = data        


    def clustering_model(self):
        row,  col =  self.data.shape
        # print("Row",row, col)
        #here we are chossing random centroids for the data 
        random_indexes = torch.randperm(col)[:self.k]
        # random_indexes = random_indexes < 19 ? random_indexes : [0 , 1,2,]     
        
        centroids = self.data[random_indexes]
        
        
        # Clusters
        main_clusters = torch.zeros(rows, dtype=torch.long) # its empty  clustering the datas according to it 

        # Here we are checking the distance of the data 
        for i in range(100):
            print(self.data.shape)
            print(centroids.shape)
            distance = torch.sum((self.data.unsqueeze(1)-centroids.unsqueeze(0))**2, dim=2) # Here we are finding the distance of the data  from our random centroid 
            print("distance ", distance)
            
            # Secondary clusters
            new_clusters = torch.argmin(distance,dim=1) #it give a tensor with the index of the element which is smallest ignoaring the column
            print("new cluster", new_clusters)
            
            print("secondary_cluster", new_clusters) 
            # Here we will assign new clusters 
            if(torch.equal(main_clusters, new_clusters)):
                break
            else:
                main_clusters = new_clusters
                
            # In-this  block we are trying to update the centroid 
            for j in range (self.k):
                
                cluster_points = self.data[main_clusters == j] #here we are seprating in the 3 different cluster 
                # print("CLUSTER points", cluster_points)
                
                if( len(cluster_points)> 0):
                    centroids[j] = cluster_points.mean(dim=0) #it updates the points saying that hey 
    
        return main_clusters, centroids
    

                                                         
# KMeans Algorithms
kmeans_model = KMeans(3, tensor_data)
final_labels, final_centroids = kmeans_model.clustering_model()            
 


raw_data['PCA_1'] = compressed_data[:, 0]
raw_data['PCA_2'] = compressed_data[:, 1]
raw_data['PCA_3'] = compressed_data[:, 2]

# Save cluster assignments as string labels so Plotly colors them discretely
raw_data['Cluster'] = final_labels.numpy().astype(str)


fig = px.scatter_3d(
    raw_data, 
    x='PCA_1', 
    y='PCA_2', 
    z='PCA_3',
    color='Cluster',                          # Color-code the points by their cluster identity
    title='Interactive K-Means Customer Segments (3D PCA Space)',
    labels={'Cluster': 'Customer Group'},
    hover_data=raw_data.select_dtypes(include="number").columns[:4] # Shows raw metric tooltips on mouse hover
)



# Stylize the markers for clear presentation
fig.update_traces(marker=dict(size=5, opacity=0.8, line=dict(width=1, color='DarkSlateGrey')))

# Launch the interactive visualization in your default browser window!
fig.show()