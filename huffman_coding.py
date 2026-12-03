import numpy as np
from sklearn.cluster import KMeans
from pruned_layers import *
import torch.nn as nn

import heapq

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def _huffman_coding_per_layer(weight, centers):
    """
    Huffman coding at each layer
    :param weight: weight parameter of the current layer.
    :param centers: KMeans centroids in the quantization codebook of the current weight layer.
    :return: 
            'encodings': Encoding map mapping each weight parameter to its Huffman coding.
            'frequency': Frequency map mapping each weight parameter to the total number of its appearance.
            'encodings' should be in this format:
            {"0.24315": '0', "-0.2145": "100", "1.1234e-5": "101", ...
            }
            'frequency' should be in this format:
            {"0.25235": 100, "-0.2145": 42, "1.1234e-5": 36, ...
            }
            'encodings' and 'frequency' does not need to be ordered in any way.
    """
    """
    Generate Huffman Coding and Frequency Map according to incoming weights and centers (KMeans centriods).
    --------------Your Code---------------------
    """

    frequency = {}
    
    # 1. Calculate the frequency of each K-Means centroid in the weight matrix
    for c in centers:
        # We use np.isclose to avoid floating-point precision mismatch errors
        count = np.count_nonzero(np.isclose(weight, c, atol=1e-5))
        if count > 0:
            frequency[str(c)] = int(count)
            
    # Handle the edge case where a layer is so heavily pruned it only uses 1 centroid
    if len(frequency) == 1:
        encodings = {list(frequency.keys())[0]: '0'}
        return encodings, frequency

    # 2. Build the Huffman Tree using a Priority Queue (Heap)
    # Each element in the heap is a list: [frequency_count, [symbol, current_binary_code]]
    heap = [[wt, [sym, ""]] for sym, wt in frequency.items()]
    heapq.heapify(heap) 
    
    # 3. Combine nodes until only the root of the tree remains
    while len(heap) > 1:
        lo = heapq.heappop(heap) # Pop the least frequent node
        hi = heapq.heappop(heap) # Pop the second least frequent node
        
        # Append '0' to all codes in the lower frequency branch
        for pair in lo[1:]:
            pair[1] = '0' + pair[1]
            
        # Append '1' to all codes in the higher frequency branch
        for pair in hi[1:]:
            pair[1] = '1' + pair[1]
            
        # Combine their frequencies and push the new merged node back into the heap
        heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])
        
    # 4. Extract the final binary encodings from the remaining root node
    encodings = {}
    if heap:
        for pair in heap[0][1:]:
            encodings[pair[0]] = pair[1]

    return encodings, frequency


def compute_average_bits(encodings, frequency):
    """
    Compute the average storage bits of the current layer after Huffman Coding.
    :param 'encodings': Encoding map mapping each weight parameter to its Huffman coding.
    :param 'frequency': Frequency map mapping each weight parameter to the total number of its appearance.
            'encodings' should be in this format:
            {"0.24315": '0', "-0.2145": "100", "1.1234e-5": "101", ...
            }
            'frequency' should be in this format:
            {"0.25235": 100, "-0.2145": 42, "1.1234e-5": 36, ...
            }
            'encodings' and 'frequency' does not need to be ordered in any way.
    :return (float) a floating value represents the average bits.
    """
    total = 0
    total_bits = 0
    for key in frequency.keys():
        total += frequency[key]
        total_bits += frequency[key] * len(encodings[key])
    return total_bits / total

def huffman_coding(net, centers):
    """
    Apply huffman coding on a 'quantized' model to save further computation cost.
    :param net: a 'nn.Module' network object.
    :param centers: KMeans centroids in the quantization codebook for Huffman coding.
    :return: frequency map and encoding map of the whole 'net' object.
    """
    assert isinstance(net, nn.Module)
    layer_ind = 0
    freq_map = []
    encodings_map = []
    for n, m in net.named_modules():
        if isinstance(m, PrunedConv):
            weight = m.conv.weight.data.cpu().numpy()
            center = centers[layer_ind]
            orginal_avg_bits = round(np.log2(len(center)))
            print("Original storage for each parameter: %.4f bits" %orginal_avg_bits)
            encodings, frequency = _huffman_coding_per_layer(weight, center)
            freq_map.append(frequency)
            encodings_map.append(encodings)
            huffman_avg_bits = compute_average_bits(encodings, frequency)
            print("Average storage for each parameter after Huffman Coding: %.4f bits" %huffman_avg_bits)
            layer_ind += 1
            print("Complete %d layers for Huffman Coding..." %layer_ind)
        elif isinstance(m, PruneLinear):
            weight = m.linear.weight.data.cpu().numpy()
            center = centers[layer_ind]
            orginal_avg_bits = round(np.log2(len(center)))
            print("Original storage for each parameter: %.4f bits" %orginal_avg_bits)
            encodings, frequency = _huffman_coding_per_layer(weight, center)
            freq_map.append(frequency)
            encodings_map.append(encodings)
            huffman_avg_bits = compute_average_bits(encodings, frequency)
            print("Average storage for each parameter after Huffman Coding: %.4f bits" %huffman_avg_bits)
            layer_ind += 1
            print("Complete %d layers for Huffman Coding..." %layer_ind)

    return freq_map, encodings_map
