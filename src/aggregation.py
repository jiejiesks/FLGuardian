import numpy as np
from collections import OrderedDict
import torch
import copy
import hdbscan
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

from options import *


def fedavg(local_parameters_array):
    sum_parameters = None
    for local_parameters in local_parameters_array:
        if sum_parameters is None:
            sum_parameters = {}
            for key, var in local_parameters.items():
                sum_parameters[key] = var.clone()
        else:
            for var in sum_parameters:
                sum_parameters[var] = sum_parameters[var] + local_parameters[var]
    for var in sum_parameters:
        sum_parameters[var] = (sum_parameters[var] / len(local_parameters_array))

    return sum_parameters

def krum(local_parameters_array, local_parameters_vector, n_attackers, dev):
    num_clients = len(local_parameters_vector)
    dist_matrix = torch.zeros((num_clients, num_clients), device=dev)
    # 计算权重之间的距离
    for i in range(num_clients):
        for j in range(i + 1, num_clients):
            dist = euclidean_distance_square(local_parameters_vector[i], local_parameters_vector[j])
            dist_matrix[i, j] = dist
            dist_matrix[j, i] = dist
    # 计算每个参与者的距离和，并选择距离和最小的模型
    min_sum_dist = float('inf')
    selected_index = -1
    for i in range(num_clients):
        # 排序并计算距离和
        sorted_indices = torch.argsort(dist_matrix[i])
        sum_dist = torch.sum(dist_matrix[i, sorted_indices[1:(num_clients - n_attackers - 2)]])
        if sum_dist < min_sum_dist:
            min_sum_dist = sum_dist
            selected_index = i
    print("selected_index", selected_index)
    # 返回选定的模型参数，保持在GPU上
    return local_parameters_array[selected_index]


def mul_krum(local_parameters_array, local_parameters_vector, n_attackers, m, dev):
    num_clients = len(local_parameters_vector)
    dist_matrix = torch.zeros((num_clients, num_clients), device=dev)
    # 计算权重之间的距离
    for i in range(num_clients):
        for j in range(i + 1, num_clients):
            dist = euclidean_distance_square(local_parameters_vector[i], local_parameters_vector[j])
            dist_matrix[i, j] = dist
            dist_matrix[j, i] = dist

    # 存储每个参与者的距离和
    sum_dists = torch.zeros(num_clients, device=dev)
    for i in range(num_clients):
        # 排序并计算距离和
        sorted_indices = torch.argsort(dist_matrix[i])
        sum_dists[i] = torch.sum(dist_matrix[i, sorted_indices[1:(num_clients - n_attackers - 2)]])

    # 选择距离和最小的前m个模型参数
    print("sum_dists", sum_dists)
    selected_indices = torch.argsort(sum_dists)[:m]
    print("selected_index", selected_indices)
    # 返回选定的模型参数列表，保持在GPU上
    return fedavg([local_parameters_array[idx] for idx in selected_indices])


def median(local_parameters_array, local_parameters_vector, n_attackers, dev):
    stacked_tensors = torch.stack(local_parameters_vector)
    sorted_tensors, _ = torch.sort(stacked_tensors, dim=0)
    median_tensor = torch.median(sorted_tensors, dim=0).values
    vector_to_parameters_dict(median_tensor, local_parameters_array[0])

    return local_parameters_array[0]


def trim(local_parameters_array, local_parameters_vector, n_attackers, dev):
    num_clients = len(local_parameters_vector)
    num_select = num_clients - 2 * n_attackers
    stacked_tensors = torch.stack(local_parameters_vector)
    sorted_tensors, _ = torch.sort(stacked_tensors, dim=0)
    local_weights = sorted_tensors[n_attackers:num_clients - n_attackers, :]
    for i in range(num_select):
        vector_to_parameters_dict(local_weights[i], local_parameters_array[i])
    return fedavg(local_parameters_array[:num_select])


def RLR(local_parameters_array, local_parameters_vector, n_attackers, dev, theta=4):
    # theta between malicious + 1 and benign - malicious
    matrix = torch.stack(local_parameters_vector)  # 拼接在第 0 维上，形成 10×10 矩阵
    sign_matrix = torch.sign(matrix)  # 对整个 matrix 计算符号矩阵
    sign_sum = torch.sum(sign_matrix, dim=0)  # 按列计算符号总和
    # 确保常量张量的数据类型与 sign_sum 一致，并且放置在相同的设备上
    one_tensor = torch.tensor(1.0, device=dev)
    minus_one_tensor = torch.tensor(-1.0, device=dev)
    new_vectors = torch.where(torch.abs(sign_sum) >= theta, one_tensor, minus_one_tensor)
    column_means = torch.mean(matrix.float(), dim=0)  # 计算每一列的均值，确保是浮点型计算
    result = new_vectors * column_means  # 符号向量和平均值逐元素相乘
    vector_to_parameters_dict(result, local_parameters_array[0])

    return local_parameters_array[0]

def analysis_distance(local_update_vector, dev, dis_type):
    if dis_type == 'L1':
        distance_func = euclidean_distance_l1
    elif dis_type == 'L2':
        distance_func = euclidean_distance_l2
    elif dis_type == 'cos':
        distance_func = cos_distance
    elif dis_type == 'cos_sim':
        distance_func = cos_distance_similarity
    else:
        raise NotImplementedError

    num_clients = len(local_update_vector)
    dist_matrix = torch.zeros((num_clients, num_clients), device=dev)
    # 计算权重之间的距离
    for i in range(num_clients):
        for j in range(i + 1, num_clients):
            dist = distance_func(local_update_vector[i], local_update_vector[j])
            dist_matrix[i, j] = dist
            dist_matrix[j, i] = dist

    return dist_matrix


def cluster_method(local_update_vector):
    # HDBSCAN
    # clusterer = hdbscan.HDBSCAN(min_cluster_size=len(local_update_vector) // 2 + 1, min_samples=1,
    #                             allow_single_cluster=True).fit(local_update_vector)
    #
    # select_index = np.where(clusterer.labels_ != -1)[0]
    # select_index = list(select_index)

    # Kmeans
    kmeans = KMeans(n_clusters=2, init='k-means++', n_init=10).fit(local_update_vector)
    labels = kmeans.labels_
    unique_labels, counts = np.unique(labels, return_counts=True)
    majority_label = unique_labels[np.argmax(counts)]
    select_index = np.where(labels == majority_label)[0]
    return select_index

def kmeans_cos(local_update_vector):
    local_weight_vector = copy.deepcopy(local_update_vector)
    cos_list = []
    for j in range(len(local_weight_vector)):
        local_parameters = local_weight_vector[j]
        cos_i = []
        # 计算cos相似度得分和向量长度裁剪值
        for m in range(len(local_weight_vector)):
            cos_ij = 1 - torch.cosine_similarity(local_parameters, local_weight_vector[m], dim=0)
            cos_i.append(cos_ij.item())
        cos_list.append(cos_i)
    kmeans = KMeans(n_clusters=2, init='k-means++', n_init=10).fit(cos_list)
    labels = kmeans.labels_
    unique_labels, counts = np.unique(labels, return_counts=True)
    majority_label = unique_labels[np.argmax(counts)]
    select_index = np.where(labels == majority_label)[0]

    return select_index

def layer_defense(layer_vector, dev):
    cos_indices = kmeans_cos(layer_vector)
    dist_matrix = analysis_distance(layer_vector, dev, 'L2')
    dis_indices = cluster_method(dist_matrix.cpu().numpy().reshape(len(layer_vector), -1))
    select_indices = np.intersect1d(cos_indices, dis_indices)
    return select_indices