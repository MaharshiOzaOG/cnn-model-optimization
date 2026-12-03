import numpy as np
from sklearn.cluster import KMeans
from pruned_layers import *
import torch.nn as nn

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def quantize_whole_model(net, bits=8):
    """
    Quantize the whole model.
    :param net: (object) network model.
    :return: centroids of each weight layer, used in the quantization codebook.
    """
    cluster_centers = []
    assert isinstance(net, nn.Module)
    layer_ind = 0
    k = 2 ** bits  # Calculate how many clusters/unique numbers we are allowed to use

    for n, m in net.named_modules():
        if isinstance(m, PrunedConv):
            pass
            """
            Apply quantization for the PrunedConv layer.
            --------------Your Code---------------------
            """
            weight_tensor = m.conv.weight
            weight_np = weight_tensor.data.cpu().numpy()
            
            # 1. Look directly at the weights to find the surviving ones! and NOT USE MASK target surviving weights (ignore the pruned 0s)
            non_zero_mask = weight_np != 0  #m.mask > 0
            non_zero_weights = weight_np[non_zero_mask].reshape(-1, 1)
            
            # ---> THE FIX IS HERE <---
            # Find out how many unique weights actually survived
            n_unique = len(np.unique(non_zero_weights))
            
            # Set clusters to 'k', UNLESS we have fewer weights than 'k'
            current_k = min(k, n_unique)

            # 2. Run K-Means to find 'k' clusters
            kmeans = KMeans(n_clusters=current_k, init='k-means++', n_init=1, max_iter=50)
            kmeans.fit(non_zero_weights)
            
            # 3. Get the new cluster values (centroids) and assignments (labels)
            centroids = kmeans.cluster_centers_.astype(np.float32)
            labels = kmeans.labels_
            
            # 4. Replace the old weights with the quantized centroids
            weight_np[non_zero_mask] = centroids[labels].reshape(-1)
            weight_tensor.data.copy_(torch.from_numpy(weight_np).to(device))
            
            # 5. Save the centroids for the codebook
            cluster_centers.append(centroids.reshape(-1))

            layer_ind += 1
            print("Complete %d layers quantization..." %layer_ind)
        elif isinstance(m, PruneLinear):
            """
            Apply quantization for the PrunedLinear layer.
            --------------Your Code---------------------
            """
            weight_tensor = m.linear.weight
            weight_np = weight_tensor.data.cpu().numpy()
            
            # 1. Look directly at the weights to find the surviving ones! and NOT USE MASK target surviving weights (ignore the pruned 0s)
            non_zero_mask = weight_np != 0  #m.mask > 0
            non_zero_weights = weight_np[non_zero_mask].reshape(-1, 1)
            
            # ---> THE FIX IS HERE <---
            # Find out how many unique weights actually survived
            n_unique = len(np.unique(non_zero_weights))
            
            # Set clusters to 'k', UNLESS we have fewer weights than 'k'
            current_k = min(k, n_unique)

            # 2. Run K-Means to find 'k' clusters
            kmeans = KMeans(n_clusters=current_k, init='k-means++', n_init=1, max_iter=50)
            kmeans.fit(non_zero_weights)
            
            # 3. Get the new cluster values (centroids) and assignments (labels)
            centroids = kmeans.cluster_centers_.astype(np.float32)
            labels = kmeans.labels_
            
            # 4. Replace the old weights with the quantized centroids
            weight_np[non_zero_mask] = centroids[labels].reshape(-1)
            weight_tensor.data.copy_(torch.from_numpy(weight_np).to(device))
            
            # 5. Save the centroids for the codebook
            cluster_centers.append(centroids.reshape(-1))
            layer_ind += 1
            print("Complete %d layers quantization..." %layer_ind)
    return np.array(cluster_centers, dtype=object)

