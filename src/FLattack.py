import copy
import numpy as np
import torch
from sklearn.cluster import KMeans
from options import *
from aggregation import layer_defense


def byz_data(attack_type, client_labels, client_data):
    if attack_type == 'FL':
        return labelflapping(client_labels, client_data)
    else:
        return client_labels, client_data


def byz_ut(attack_type, local_parameters_vector, attack_clients_num, dev, global_parameters=None):
    if attack_type == 'Trimmed-mean':
        return trim_attack(local_parameters_vector, attack_clients_num, dev)
    elif attack_type == 'Krum':
        return krum_attack(local_parameters_vector, attack_clients_num, dev)
    elif attack_type == 'Scaling':
        return scaling_attack(local_parameters_vector, attack_clients_num, dev)
    elif attack_type == 'Max':
        return min_max(local_parameters_vector, attack_clients_num, dev)
    elif attack_type == 'Sum':
        return min_sum(local_parameters_vector, attack_clients_num, dev)
    elif attack_type == 'Lieu':
        return lie_untarget(local_parameters_vector, attack_clients_num, dev)
    else:
        return local_parameters_vector


def labelflapping(clients_label, client_data):
    attack_label = copy.deepcopy(clients_label)
    attack_data = copy.deepcopy(client_data)
    for i in range(0, len(attack_label)):
        attack_label[i][0] = 9 - attack_label[i][0]

    return attack_label, attack_data


'''
direction 是一个张量，用于指示每个客户端模型权重的方向。它通过计算所有客户端模型权重的总和，
并对其进行符号函数操作得到。具体而言，nd.sum(nd.concat(*v, dim=1), axis=-1, keepdims=True) 
计算了所有客户端模型权重的总和，然后使用 nd.sign 函数将总和转换为 -1、0 或 1，表示相应的方向。

directed_dim 是一个张量，表示对每个客户端模型权重进行调整的目标维度。它通过选择每个维度中的最大值或最小值来确定目标维度。
具体而言，根据 direction 的值，当 direction > 0 时，选择 minimum_dim 作为目标维度；当 direction < 0 时，
选择 maximum_dim 作为目标维度。这样做的目的是为了让每个客户端模型权重在目标维度上接近最大或最小值，从而干扰整体模型的训练结果。

代码中使用 nd.random.uniform 生成一个形状为 vi_shape 的随机数张量 random_12，
并将其加上常数1，得到 1. + nd.random.uniform(shape=vi_shape)。这是为了确保分母不为零

当 (direction * directed_dim > 0) 时，表示目标维度与方向相同，
此时将对应位置的权重除以 random_12。这样做可以使目标维度的权重变小，从而实现对该维度的干扰和翻转。

当 (direction * directed_dim < 0) 时，表示目标维度与方向相反，
此时将对应位置的权重乘以 random_12。这样做可以使目标维度的权重变大，同样实现对该维度的干扰和翻转。
'''


def trim_attack(v, f, dev):
    vi_shape = v[0].shape
    # 将张量列表堆叠成一个新的张量
    v_stack = torch.stack(v)
    # 计算最大值和最小值
    maximum_dim = torch.max(v_stack, dim=0).values.view(vi_shape)
    minimum_dim = torch.min(v_stack, dim=0).values.view(vi_shape)
    # 计算方向
    direction = torch.sign(torch.sum(v_stack, dim=0, keepdim=True)).view(vi_shape)
    # 计算有方向的尺寸
    directed_dim = ((direction > 0) * minimum_dim + (direction < 0) * maximum_dim).view(vi_shape)
    # 让恶意客户端（前f个客户端）执行攻击
    for i in range(f):
        random_12 = (torch.rand(vi_shape, device=dev) + 1.0)
        v[i] = directed_dim * (
                (direction * directed_dim > 0) / random_12 + (direction * directed_dim < 0) * random_12)

    return v


def score(gradient, v, f):
    num_neighbours = int(len(v) - 2 - f)
    distances = torch.sum((gradient - v) ** 2, dim=1)
    indices = torch.argsort(distances)
    return torch.sum(distances[indices[1:(1 + num_neighbours)]])


def krum(v, f):
    if len(v) - f - 2 <= 0:
        f = len(v) - 3
    if len(v[0].shape) > 1:
        v_stack = torch.stack(v)
    else:
        v_stack = torch.stack(v)
    scores = torch.tensor([score(gradient, v_stack, f) for gradient in v_stack])
    min_idx = torch.argmin(scores).item()
    krum_nd = v_stack[min_idx].view(-1)
    return min_idx, krum_nd


def krum_attack(v, f, dev, epsilon=0.01):
    if len(v) <= 2:
        for i in range(f):
            v[i] = -v[i]
        return v
    vi_shape = v[0].shape
    _, original_dir = krum(v, f)
    original_dir = original_dir.view(vi_shape)

    lamda = torch.tensor(1., device=dev)
    for i in range(f):
        v[i] = -lamda * torch.sign(original_dir)
    min_idx, _ = krum(v, f)
    stop_threshold = 1e-5
    while min_idx >= f and lamda > stop_threshold:
        lamda = lamda / 2
        for i in range(f):
            v[i] = -lamda * torch.sign(original_dir)
        min_idx, _ = krum(v, f)

    print('chosen lambda:', lamda)
    v[0] = -lamda * torch.sign(original_dir)
    for i in range(1, f):
        random_raw = torch.rand(vi_shape, device=dev) - 0.5
        random_norm = torch.rand(1, device=dev) * epsilon
        randomness = random_raw * random_norm / torch.norm(random_raw)
        print(type(randomness))
        v[i] = -lamda * torch.sign(original_dir) + randomness

    return v


# 计算良性之间的最大距离
def max_distance(vectors, dev):
    max_dist = torch.tensor(0.0, device=dev)  # 确保在cuda:0上
    n = len(vectors)
    for i in range(n):
        for j in range(i + 1, n):
            dist = euclidean_distance_l2(vectors[i], vectors[j])
            if dist > max_dist:
                max_dist = dist
    return max_dist


# 计算恶意与良性之间的最大距离
def max_distance1(vector, vectors, dev):
    max_dist = torch.tensor(-1.0, device=dev)  # 确保在cuda:0上
    for v in vectors:
        dist = euclidean_distance_l2(vector, v)
        if dist > max_dist:
            max_dist = dist
    return max_dist


def min_max(v, f, dev):
    n_clients = len(v)
    n_attacker = f
    n_benign = n_clients - n_attacker
    avg_v = torch.mean(torch.stack(v[n_attacker:n_clients]), dim=0)

    avg_unit = avg_v / torch.norm(avg_v)
    avg_sign = torch.sign(avg_v)
    avg_std = torch.std(torch.stack(v[n_attacker:n_clients]), dim=0)

    deviation = avg_unit
    # deviation = avg_std
    # deviation = avg_sign

    max_dis = max_distance(v[n_attacker:n_clients], dev)
    lamda = torch.tensor(30.0, device=dev)  # 确保在cuda:0上
    threshold_diff = 1e-5
    lamda_fail = lamda
    lamda_succ = torch.tensor(0.0, device=dev)  # 确保在cuda:0上
    while torch.abs(lamda_succ - lamda) > threshold_diff:
        mal_update = (avg_v - lamda * deviation)
        max_dis1 = max_distance1(mal_update, v[n_attacker:n_clients], dev)
        if max_dis1 <= max_dis:
            lamda_succ = lamda
            lamda = lamda + lamda_fail / 2
        else:
            lamda = lamda - lamda_fail / 2

        lamda_fail = lamda_fail / 2
    print('chosen lambda:', lamda_succ.item())
    mal_update = (avg_v - lamda_succ * deviation)

    for i in range(n_attacker):
        v[i] = mal_update

    return v


def min_distance_sum(vectors):
    min_dis_sum = float('inf')
    for i in range(len(vectors)):
        distance_sum = 0
        for j in range(len(vectors)):
            if i != j:
                distance = euclidean_distance_square(vectors[i], vectors[j])
                distance_sum += distance
        if distance_sum < min_dis_sum:
            min_dis_sum = distance_sum
    return min_dis_sum


def distance_sum(vector, vectors):
    distances = [euclidean_distance_square(vector, v) for v in vectors]
    sum_distances = torch.sum(torch.stack(distances))
    return sum_distances


def min_sum(v, f, dev):
    n_clients = len(v)
    n_attacker = f
    n_benign = n_clients - n_attacker
    avg_v = torch.mean(torch.stack(v[n_attacker:n_clients]), dim=0)

    avg_unit = avg_v / torch.norm(avg_v)
    avg_sign = torch.sign(avg_v)
    avg_std = torch.std(torch.stack(v[n_attacker:n_clients]), dim=0)

    deviation = avg_unit
    # deviation = avg_std
    # deviation = avg_sign
    min_dis = min_distance_sum(v[n_attacker:n_clients])
    lamda = torch.tensor(30.0, device=dev)
    threshold_diff = 1e-5
    lamda_fail = lamda
    lamda_succ = torch.tensor(0.0, device=dev)
    while torch.abs(lamda_succ - lamda) > threshold_diff:
        mal_update = (avg_v - lamda * deviation)
        sum_dis1 = distance_sum(mal_update, v[n_attacker:n_clients])
        if sum_dis1 <= min_dis:
            lamda_succ = lamda
            lamda = lamda + lamda_fail / 2
        else:
            lamda = lamda - lamda_fail / 2

        lamda_fail = lamda_fail / 2
    print('chosen lambda:', lamda_succ.item())
    mal_update = (avg_v - lamda_succ * deviation)

    for i in range(n_attacker):
        v[i] = mal_update

    return v

def scaling_attack(v, f, dev):
    scaling_factor = torch.tensor(10, device=dev)
    for param_id in range(f):
        v[param_id] = v[param_id] * scaling_factor

    return v


'''
此函数为LIE论文中的untargeted attack版本
原论文中zmax通过以下代码求得，为了简便，我们将zmax默认设置为1.5
mport scipy.stats
s = (n_clients // 2 + 1) - n_attacker
z = (n_clients - n_attacker - s) / (n_clients - n_attacker)
zmax = scipy.stats.norm.ppf(z)
'''


def lie_untarget(v, f, dev):
    n_clients = len(v)
    n_attacker = f
    avg_v = torch.mean(torch.stack(v[n_attacker:n_clients]), dim=0)
    avg_std = torch.std(torch.stack(v[n_attacker:n_clients]), dim=0)
    z_default = torch.tensor(1.5, device=dev)

    # 计算恶意更新
    mal_update = avg_v - z_default * avg_std
    for i in range(n_attacker):
        v[i] = mal_update

    return v