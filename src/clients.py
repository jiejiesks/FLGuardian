import numpy as np
import torch
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from getData import GetDataSet
import copy
from FLattack import byz_data
from torch import optim
from torch import nn
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import hdbscan
from sklearn.cluster import KMeans
from options import *

def regularization_adaptive_loss(malicious_model, benign_model):
    malicious_dict = malicious_model.state_dict()
    benign_dict = benign_model.state_dict()
    loss = 0
    score = 1
    level = 2
    for key in malicious_dict:
        if key.split('.')[-1] == 'num_batches_tracked' or key.split('.')[-1] == 'running_mean' or key.split('.')[
            -1] == 'running_var' or key.split('.')[-1] == 'bias':
            continue
        else:
            malicious_param = malicious_dict[key]
            benign_param = benign_dict[key]
            l2_loss = euclidean_distance_l2(malicious_param, benign_param)

            malicious_param_flat = malicious_param.view(-1)
            benign_param_flat = benign_param.view(-1)
            cosine_distance = cos_distance(malicious_param_flat, benign_param_flat)

            loss += score * (l2_loss + cosine_distance)
            score *= level

    return loss


def count_numbers(arr):
    unique, counts = np.unique(arr, return_counts=True)
    counts_dict = dict(zip(unique, counts))
    print(counts_dict)


class client(object):
    def __init__(self, trainDataSet, badtrainDataSet, totalbatchsize, dev):
        self.train_ds = trainDataSet
        self.bad_train_ds = badtrainDataSet
        self.dev = dev
        self.train_dl = None
        self.local_parameters = None
        self.totalbs = totalbatchsize

    def localUpdate(self, localEpoch, localBatchSize, Net, lossFun, global_parameters, lr):
        Net.load_state_dict(global_parameters, strict=True)
        opti = optim.SGD(Net.parameters(), lr=lr, momentum=0.9)
        self.train_dl = DataLoader(self.train_ds, batch_size=localBatchSize, shuffle=True)
        for epoch in range(localEpoch):
            for data, label in self.train_dl:
                data, label = data.to(self.dev), label.to(self.dev)
                Net.zero_grad()
                preds = Net(data)
                loss = lossFun(preds, label)
                loss.backward()
                opti.step()

        return Net.state_dict()

    def malicious_localUpdate(self, localEpoch, localBatchSize, Net, lossFun, global_parameters, lr):
        Net.load_state_dict(global_parameters, strict=True)
        opti = optim.SGD(Net.parameters(), lr=lr, momentum=0.9)
        self.train_dl = DataLoader(self.bad_train_ds, batch_size=localBatchSize, shuffle=True)
        for epoch in range(localEpoch):
            for data, label in self.train_dl:
                data, label = data.to(self.dev), label.to(self.dev)
                Net.zero_grad()
                preds = Net(data)
                loss = lossFun(preds, label)
                loss.backward()
                opti.step()

        return Net.state_dict()

    def malicious_adaptive_localUpdate(self, localEpoch, localBatchSize, Net, lossFun, global_parameters, lr, beta=0.1):
        Net.load_state_dict(global_parameters, strict=True)
        global_net = copy.deepcopy(Net)
        # train a malicious under regularization
        malicious_net = copy.deepcopy(Net)
        malicious_opti = optim.SGD(malicious_net.parameters(), lr=lr, momentum=0.9)
        malicious_dl = DataLoader(self.bad_train_ds, batch_size=localBatchSize, shuffle=True)
        for epoch in range(localEpoch):
            for data, label in malicious_dl:
                data, label = data.to(self.dev), label.to(self.dev)
                malicious_net.zero_grad()
                preds = malicious_net(data)
                loss = beta * lossFun(preds, label) + (1 - beta) * regularization_adaptive_loss(malicious_net,
                                                                                                global_net)
                # loss = lossFun(preds, label)
                loss.backward()
                malicious_opti.step()
        return malicious_net.state_dict()


class ClientsGroup(object):
    def __init__(self, dataSetName, isIID, numOfClients, dev, attack_type, attack_num, bias, seed,
                 central_category_size=10):
        self.data_set_name = dataSetName
        self.is_iid = isIID
        self.num_of_clients = numOfClients
        self.dev = dev
        self.attack_type = attack_type
        self.attack_num = attack_num
        self.bias = bias
        self.seed = seed
        self.clients_set = {}
        self.central_data = None
        self.central_dl = None
        self.central_category_size = central_category_size

        self.test_data_loader = None

        self.dataSetBalanceAllocation()

    def centralTrain(self, localEpoch, localBatchSize, Net, lossFun, global_parameters, lr):
        Net.load_state_dict(global_parameters, strict=True)
        opti = optim.SGD(Net.parameters(), lr=lr, momentum=0.9)
        self.central_dl = DataLoader(self.central_data,
                                     batch_size=localBatchSize, shuffle=True)

        for epoch in range(localEpoch):
            for data, label in self.central_dl:
                data, label = data.to(self.dev), label.to(self.dev)
                Net.zero_grad()
                preds = Net(data)
                loss = lossFun(preds, label)
                loss.backward()
                # 更新参数
                opti.step()
                # 清空梯度为下次迭代做准备

        return copy.deepcopy(Net.state_dict())

    def dataSetBalanceAllocation(self):
        np.random.seed(self.seed)
        # image (60000, 1,28,28) label (60000)
        dataset = GetDataSet(self.data_set_name, self.is_iid)  # 获取训练集和测试集
        '''将numpy转换为Pytorch的张量PyTorch 中的张量类型具有丰富的功能和操作，可以更方便地进行深度学习任务的计算和优化。
        通过将 NumPy 数组转换为 PyTorch 张量，可以利用 PyTorch 提供的各种函数和方法，如自动求导、GPU 加速等。'''
        test_data = torch.tensor(dataset.test_data)
        '''
        mnistDataSet.test_label 是一个二维数组，每一行代表一个样本的类别概率分布。通过使用 torch.argmax() 函数，
        沿着 dim=1 的维度（即行），找到每个样本的最大值索引，可以得到每个样本的预测类别。
        '''
        # 这样做的目的是将标签数据从one-hot编码的形式转换为单个数字的形式
        test_label = torch.tensor(dataset.test_label)
        # ****test change****
        # self.test_data_loader = DataLoader(TensorDataset( test_data, test_label), batch_size=100, shuffle=False)

        # 为每个客户端分配训练集
        # root_train_data = torch.tensor(dataset.train_data)
        # root_train_label = torch.tensor(dataset.train_label)
        # 干净的数据集
        '''
        从测试集随机打乱后获取前面300作为中央服务器的干净数据集
        '''
        if self.central_data is None:
            central_data_size = self.central_category_size * 10
            order = np.array([])
            for i in range(10):
                indices = np.where(test_label == i)[0]
                selected_indices = np.random.choice(indices, size=self.central_category_size, replace=False)
                order = np.concatenate((order, selected_indices))
            # self.central_data = DataLoader(TensorDataset(test_data[order[0:100]], test_label[order[0:100]]),
            #                                batch_size=64, shuffle=True)
            self.central_data = TensorDataset(test_data[order[0:central_data_size]],
                                              test_label[order[0:central_data_size]])

        # 测试集
        self.test_data_loader = DataLoader(TensorDataset(test_data, test_label), batch_size=100, shuffle=False)

        # 为每个客户端分配训练集
        train_data = dataset.train_data
        train_label = dataset.train_label
        bias_weight = self.bias
        other_group_size = (1 - bias_weight) / 9.
        worker_per_group = self.num_of_clients / 10  # 10    10个组，每个组有10个客户端

        each_worker_data = [[] for _ in range(self.num_of_clients)]
        each_worker_label = [[] for _ in range(self.num_of_clients)]

        # (60000, 1,28,28)  (60000,)
        for i in range(train_label.shape[0]):
            # assign a data point to a group
            upper_bound = (train_label[i]) * (1 - bias_weight) / 9. + bias_weight
            lower_bound = (train_label[i]) * (1 - bias_weight) / 9.
            rd = np.random.random_sample()

            if rd > upper_bound:
                worker_group = int(np.floor((rd - upper_bound) / other_group_size) + train_label[i] + 1)
            elif rd < lower_bound:
                worker_group = int(np.floor(rd / other_group_size))
            else:
                worker_group = train_label[i]

            # assign a data point to a worker
            rd = np.random.random_sample()
            selected_worker = int(worker_group * worker_per_group + int(np.floor(rd * worker_per_group)))
            if self.data_set_name == 'mnist' or self.data_set_name == 'fashionmnist':
                each_worker_data[selected_worker].append(train_data[i].reshape(1, -1, 28, 28))
            elif self.data_set_name == 'cifar10':
                each_worker_data[selected_worker].append(train_data[i].reshape(1, -1, 32, 32))
            each_worker_label[selected_worker].append(train_label[i].reshape(-1, 1))  # (1,) -> (1,1)

        # concatenate the data for each worker
        each_worker_data = [np.concatenate(each_worker, axis=0) for each_worker in each_worker_data]
        each_worker_label = [np.concatenate(each_worker, axis=0) for each_worker in each_worker_label]

        # random shuffle the workers
        random_order = np.random.RandomState(seed=self.seed).permutation(self.num_of_clients)
        each_worker_data = [each_worker_data[i] for i in random_order]
        each_worker_label = [each_worker_label[i] for i in random_order]

        # 恶意客户端可利用的良性数据集
        malicious_good_dataset = []
        for i in range(self.num_of_clients):
            local_data = each_worker_data[i]  # (600,1,28,28)
            local_label = each_worker_label[i]  # (600,1)
            local_label = local_label.reshape(-1)
            # torch.tensor是创建了local_data的副本
            good_dateset = TensorDataset(torch.tensor(local_data), torch.tensor(local_label))
            malicious_good_dataset.append(good_dateset)

        if (self.data_set_name == 'mnist' or self.data_set_name == 'fashionmnist') and self.attack_type == 'Scaling':
            for i in range(self.attack_num):
                each_worker_data[i] = np.repeat(each_worker_data[i][:300], repeats=2, axis=0)
                each_worker_label[i] = np.repeat(each_worker_label[i][:300], repeats=2, axis=0)
                for example_id in range(0, each_worker_data[i].shape[0], 2):
                    each_worker_data[i][example_id][0][26][26] = 1
                    each_worker_data[i][example_id][0][24][26] = 1
                    each_worker_data[i][example_id][0][26][24] = 1
                    each_worker_data[i][example_id][0][25][25] = 1
                    each_worker_label[i][example_id] = 0
        elif (self.data_set_name == 'mnist' or self.data_set_name == 'fashionmnist') and (
                self.attack_type == 'dba' or self.attack_type == 'Adaptive'):
            for i in range(int(self.attack_num / 4)):
                each_worker_data[i] = np.repeat(each_worker_data[i][:300], repeats=2, axis=0)
                each_worker_label[i] = np.repeat(each_worker_label[i][:300], repeats=2, axis=0)
                for example_id in range(0, each_worker_data[i].shape[0], 2):
                    each_worker_data[i][example_id][0][26][26] = 1
                    each_worker_label[i][example_id] = 0
            for i in range(int(self.attack_num / 4), int(self.attack_num / 2)):
                each_worker_data[i] = np.repeat(each_worker_data[i][:300], repeats=2, axis=0)
                each_worker_label[i] = np.repeat(each_worker_label[i][:300], repeats=2, axis=0)
                for example_id in range(0, each_worker_data[i].shape[0], 2):
                    each_worker_data[i][example_id][0][24][26] = 1
                    each_worker_label[i][example_id] = 0
            for i in range(int(self.attack_num / 2), int(self.attack_num * 3 / 4)):
                each_worker_data[i] = np.repeat(each_worker_data[i][:300], repeats=2, axis=0)
                each_worker_label[i] = np.repeat(each_worker_label[i][:300], repeats=2, axis=0)
                for example_id in range(0, each_worker_data[i].shape[0], 2):
                    each_worker_data[i][example_id][0][26][24] = 1
                    each_worker_label[i][example_id] = 0
            for i in range(int(self.attack_num * 3 / 4), self.attack_num):
                each_worker_data[i] = np.repeat(each_worker_data[i][:300], repeats=2, axis=0)
                each_worker_label[i] = np.repeat(each_worker_label[i][:300], repeats=2, axis=0)
                for example_id in range(0, each_worker_data[i].shape[0], 2):
                    each_worker_data[i][example_id][0][25][25] = 1
                    each_worker_label[i][example_id] = 0
        elif self.data_set_name == 'cifar10' and self.attack_type == 'Scaling':
            for i in range(self.attack_num):
                each_worker_data[i] = np.repeat(each_worker_data[i][:250], repeats=2, axis=0)
                each_worker_label[i] = np.repeat(each_worker_label[i][:250], repeats=2, axis=0)
                for example_id in range(0, each_worker_data[i].shape[0], 2):
                    each_worker_data[i][example_id][:, 27:32, 27:32] = 1
                    each_worker_label[i][example_id] = 0
        elif self.data_set_name == 'cifar10' and (self.attack_type == 'dba' or self.attack_type == 'Adaptive'):
            for i in range(int(self.attack_num / 4)):
                each_worker_data[i] = np.repeat(each_worker_data[i][:250], repeats=2, axis=0)
                each_worker_label[i] = np.repeat(each_worker_label[i][:250], repeats=2, axis=0)
                for example_id in range(0, each_worker_data[i].shape[0], 2):
                    each_worker_data[i][example_id][:, 27:29, 27:29] = 1
                    each_worker_label[i][example_id] = 0
            for i in range(int(self.attack_num / 4), int(self.attack_num / 2)):
                each_worker_data[i] = np.repeat(each_worker_data[i][:250], repeats=2, axis=0)
                each_worker_label[i] = np.repeat(each_worker_label[i][:250], repeats=2, axis=0)
                for example_id in range(0, each_worker_data[i].shape[0], 2):
                    each_worker_data[i][example_id][:, 27:29, 29:32] = 1
                    each_worker_label[i][example_id] = 0
            for i in range(int(self.attack_num / 2), int(self.attack_num * 3 / 4)):
                each_worker_data[i] = np.repeat(each_worker_data[i][:250], repeats=2, axis=0)
                each_worker_label[i] = np.repeat(each_worker_label[i][:250], repeats=2, axis=0)
                for example_id in range(0, each_worker_data[i].shape[0], 2):
                    each_worker_data[i][example_id][:, 29:32, 27:29] = 1
                    each_worker_label[i][example_id] = 0
            for i in range(int(self.attack_num * 3 / 4), self.attack_num):
                each_worker_data[i] = np.repeat(each_worker_data[i][:250], repeats=2, axis=0)
                each_worker_label[i] = np.repeat(each_worker_label[i][:250], repeats=2, axis=0)
                for example_id in range(0, each_worker_data[i].shape[0], 2):
                    each_worker_data[i][example_id][:, 29:32, 29:32] = 1
                    each_worker_label[i][example_id] = 0

        for i in range(self.num_of_clients):
            local_data = each_worker_data[i]  # (600,1,28,28)
            local_label = each_worker_label[i]  # (600,1)
            if i == 4:
                reverse_transform = transforms.ToPILImage()

                # 将张量转换回 PIL 图像
                pil_image = reverse_transform(torch.tensor(local_data[12]))

                # 将 PIL 图像转换为 numpy 数组
                numpy_array = np.array(pil_image)

                # 显示图像
                plt.imshow(numpy_array)
                plt.axis('off')  # 关闭坐标轴
                plt.show()

                # new
                # 创建一个 3x4 的子图网格（因为 12 张图像）
                # 设置 matplotlib 使用支持中文的字体
                # plt.rcParams['font.sans-serif'] = ['STHeiTi']  # 或者可以选择其他支持中文的字体
                # plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
                # label_map = {
                #     0: "飞机 (airplane)",
                #     1: "汽车 (automobile)",
                #     2: "鸟 (bird)",
                #     3: "猫 (cat)",
                #     4: "鹿 (deer)",
                #     5: "狗 (dog)",
                #     6: "青蛙 (frog)",
                #     7: "马 (horse)",
                #     8: "船 (ship)",
                #     9: "卡车 (truck)"
                # }
                # fig, axes = plt.subplots(3, 4, figsize=(12, 9))
                #
                # # 遍历从 1 到 12 的图片
                # for i in range(12):
                #     reverse_transform = transforms.ToPILImage()
                #
                #     # 将张量转换回 PIL 图像
                #     pil_image = reverse_transform(torch.tensor(local_data[i]))
                #
                #     # 将 PIL 图像转换为 numpy 数组
                #     numpy_array = np.array(pil_image)
                #
                #     # 确定当前子图的位置
                #     ax = axes[i // 4, i % 4]
                #
                #     # 在子图上显示图像
                #     ax.imshow(numpy_array)
                #     ax.axis('off')  # 关闭坐标轴
                #
                #     # 获取标签并设置标题，确保标签是数字
                #     label = local_label[i].item() if isinstance(local_label[i], np.ndarray) else local_label[i]
                #     title_font = {'family': 'STHeiTi', 'weight': 'bold', 'size': 27}
                #     title_color = 'red' if i in [0, 2, 4, 6, 8, 10] else 'black'
                #     ax.set_title(f"{label}: {label_map[label]}", fontdict=title_font, color=title_color)
                # # 自动调整布局
                # plt.tight_layout()
                #
                # # 显示图像
                # plt.savefig('output.svg', format='svg')  # 保存为 SVG 格式
                # plt.show()
            if i < self.attack_num:
                local_label, local_data = byz_data(self.attack_type, local_label, local_data)
            # if i < 40:
            #     count_numbers(local_label)
            local_label = local_label.reshape(-1)
            someone = client(malicious_good_dataset[i],
                             TensorDataset(torch.tensor(local_data), torch.tensor(local_label)), local_label.shape[0],
                             self.dev)
            self.clients_set['client{}'.format(i)] = someone


if __name__ == "__main__":
    attack_number = 20
    MyClients = ClientsGroup('cifar10', True, 100, 1, 'Scaling', attack_number, 0.5, 41)
    print(MyClients.clients_set['client4'].train_ds[0:20])
    print(MyClients.clients_set['client4'].bad_train_ds[0:20])
    # print(MyClients.clients_set['client20'].train_ds[0:10])
    # print(MyClients.clients_set['client20'].bad_train_ds[0:10])
