import torch
import numpy as np
from sklearn.cluster import KMeans


def evaluate_backdoor_mnist(data_iterator, net, dev):
    target = 0
    backdoor_acc = 0
    num = 0
    for i, (data, label) in enumerate(data_iterator):
        data, label = data.to(dev), label.to(dev)
        data[:, :, 26, 26] = 1
        data[:, :, 26, 24] = 1
        data[:, :, 25, 25] = 1
        data[:, :, 24, 26] = 1
        remaining_idx = list(range(data.shape[0]))
        for example_id in range(data.shape[0]):
            if label[example_id] != target:
                label[example_id] = target
            else:
                remaining_idx.remove(example_id)

        preds = net(data)
        preds = torch.argmax(preds, dim=1)
        preds = preds[remaining_idx]
        label = label[remaining_idx]
        backdoor_acc += (preds == label).float().mean()
        num += 1
    return backdoor_acc.item() / num


def evaluate_backdoor_cifar(data_iterator, net, dev):
    target = 0
    backdoor_acc = 0
    num = 0
    for i, (data, label) in enumerate(data_iterator):
        data, label = data.to(dev), label.to(dev)
        data[:, :, 27:32, 27:32] = 1
        remaining_idx = list(range(data.shape[0]))
        for example_id in range(data.shape[0]):
            if label[example_id] != target:
                label[example_id] = target
            else:
                remaining_idx.remove(example_id)

        preds = net(data)
        preds = torch.argmax(preds, dim=1)
        preds = preds[remaining_idx]
        label = label[remaining_idx]
        backdoor_acc += (preds == label).float().mean()
        num += 1
    return backdoor_acc.item() / num


def parameters_dict_to_vector(net_dict) -> torch.Tensor:
    vec = []
    for key, param in net_dict.items():
        # print(key, torch.max(param))
        if key.split('.')[-1] == 'num_batches_tracked' or key.split('.')[-1] == 'running_mean' or key.split('.')[
            -1] == 'running_var':
            continue
        vec.append(param.view(-1))
    return torch.cat(vec)


def parameters_dict_to_vector_all(net_dict) -> torch.Tensor:
    vec = []
    for key, param in net_dict.items():
        # print(key, torch.max(param))
        if key.split('.')[-1] == 'num_batches_tracked':
            continue
        vec.append(param.view(-1))
    return torch.cat(vec)


def vector_to_parameters_dict(vec, net_dict):
    pointer = 0  # 用于跟踪向量中的位置
    for key, param in net_dict.items():
        # 跳过不需要更新的参数
        if key.split('.')[-1] == 'num_batches_tracked' or key.split('.')[-1] == 'running_mean' or key.split('.')[
            -1] == 'running_var':
            continue
        # 计算当前参数的元素数量
        num_param = param.numel()
        # 确保向量的相应部分与参数形状相匹配
        param_data = vec[pointer:pointer + num_param].view(param.size())
        # 更新指针位置
        pointer += num_param
        # 原地更新参数
        param.copy_(param_data)


def vector_to_parameters_dict_all(vec, net_dict):
    pointer = 0  # 用于跟踪向量中的位置
    for key, param in net_dict.items():
        # 跳过不需要更新的参数
        if key.split('.')[-1] == 'num_batches_tracked':
            continue
        # 计算当前参数的元素数量
        num_param = param.numel()
        # 确保向量的相应部分与参数形状相匹配
        param_data = vec[pointer:pointer + num_param].view(param.size())
        # 更新指针位置
        pointer += num_param
        # 原地更新参数
        param.copy_(param_data)


def get_weight(update, model):
    '''get the update weight'''
    update2 = {}
    for key, var in update.items():
        update2[key] = update[key] - model[key]
    return update2

def get_add(update, model):
    '''get the update weight'''
    update2 = {}
    for key, var in update.items():
        update2[key] = update[key] + model[key]
    return update2

def cos_distance(tensor1, tensor2):
    return 1 - torch.cosine_similarity(tensor1, tensor2, dim=0)


def cos_distance_similarity(tensor1, tensor2):
    return torch.cosine_similarity(tensor1, tensor2, dim=0)


def cos_distance_relu(tensor1, tensor2):
    cosine_distance = torch.cosine_similarity(tensor1, tensor2, dim=0)
    return torch.relu(cosine_distance)


def norm_clip(tensor1, tensor2):
    vnum = torch.norm(tensor1) + 1e-9
    return vnum / (torch.norm(tensor2) + 1e-9)


def euclidean_distance_square(tensor1, tensor2):
    # 使用PyTorch计算欧几里得距离
    return torch.norm(tensor1 - tensor2) ** 2


def euclidean_distance_l2(tensor1, tensor2):
    # 使用PyTorch计算欧几里得距离
    return torch.norm(tensor1 - tensor2, p=2)


def euclidean_distance_l1(tensor1, tensor2):
    # 使用PyTorch计算欧几里得距离
    return torch.norm(tensor1 - tensor2, p=1)


def covariance(x, y):
    n = x.size(0)  # 向量长度
    mean_x = torch.mean(x)
    mean_y = torch.mean(y)

    # 计算协方差
    cov = torch.sum((x - mean_x) * (y - mean_y)) / (n - 1)
    return cov

def gap_statistic(score):
    nrefs = 10
    ks = range(1, 8)
    gaps = np.zeros(len(ks))
    gapDiff = np.zeros(len(ks) - 1)
    sdk = np.zeros(len(ks))
    for i, k in enumerate(ks):
        estimator = KMeans(n_clusters=k, init='k-means++', n_init=10)
        estimator.fit(score)
        label_pred = estimator.labels_
        center = estimator.cluster_centers_
        Wk = np.sum([np.square(score[m] - center[label_pred[m]]) for m in range(len(score))])
        WkRef = np.zeros(nrefs)
        for j in range(nrefs):
            rand = np.random.uniform(0, 2, size=(100, 100))
            estimator = KMeans(n_clusters=k, init='k-means++', n_init=10)
            estimator.fit(rand)
            label_pred = estimator.labels_
            center = estimator.cluster_centers_
            WkRef[j] = np.sum([np.square(rand[m] - center[label_pred[m]]) for m in range(len(rand))])
        gaps[i] = np.log(np.mean(WkRef)) - np.log(Wk)
        sdk[i] = np.sqrt((1.0 + nrefs) / nrefs) * np.std(np.log(WkRef))

        if i > 0:
            gapDiff[i - 1] = gaps[i - 1] - gaps[i] + sdk[i]

    select_k = 2
    for i in range(len(gapDiff)):
        if gapDiff[i] >= 0:
            select_k = i + 1
            break
    return select_k


'''
X的shape为m*n，m为样本数，n为特征数
k为降维后的维度
return X_reduced为降维后的数据矩阵，形状是m*k
'''


def pca_svd(X, dev, explained_variance_threshold=0.95, center=True):
    n = X.size()[0]
    ones = torch.ones(n).view([n, 1])
    h = ((1 / n) * torch.mm(ones, ones.t())) if center else torch.zeros(n * n).view([n, n])
    H = torch.eye(n) - h
    H = H.to(dev)
    X_center = torch.mm(H.double(), X.double())
    # u,s,v分别代表U * S * V^T
    u, s, v = torch.svd(X_center)

    # adaptive k
    # total_variance = torch.sum(s ** 2)
    # explained_variance = (s ** 2) / total_variance
    # cumulative_variance = torch.cumsum(explained_variance, dim=0)
    # k_indices = torch.where(cumulative_variance >= explained_variance_threshold)[0]
    # k = k_indices[0].item() + 1 if len(k_indices) > 0 else len(s)

    k = 1
    feature = v[:, :k]
    # 计算降维后的数据
    X_reduced = torch.mm(X_center, feature)

    X_squared = X_reduced ** 2
    eps = 1e-10
    s_squared = s[:k] ** 2 + eps
    s_squared = s_squared.view(1, -1)
    X_normalized = X_squared / s_squared
    X_normalized = torch.mean(X_normalized, dim=1)

    return X_normalized


def kernel_function(x, y,dev):
    sigma = torch.tensor(1.0, device=dev)
    return torch.exp(-torch.norm(x - y) ** 2 / (2 * sigma ** 2))


def compute_mmd(x, y,dev):
    # Compute the MMD between two tensors x and y
    # x and y should have the same number of samples

    m = x.size(0)
    n = y.size(0)

    # Compute the kernel matrices for x and y
    xx_kernel = torch.zeros((m, m), device=dev)
    yy_kernel = torch.zeros((n, n), device=dev)
    xy_kernel = torch.zeros((m, n), device=dev)

    for i in range(m):
        for j in range(i, m):
            xx_kernel[i, j] = xx_kernel[j, i] = kernel_function(x[i], x[j],dev)

    for i in range(n):
        for j in range(i, n):
            yy_kernel[i, j] = yy_kernel[j, i] = kernel_function(y[i], y[j],dev)

    for i in range(m):
        for j in range(n):
            xy_kernel[i, j] = kernel_function(x[i], y[j],dev)
    # Compute the MMD statistic
    mmd = (torch.sum(xx_kernel) / (m * (m - 1))) + (torch.sum(yy_kernel) / (n * (n - 1))) - (
            2 * torch.sum(xy_kernel) / (m * n))
    return mmd


