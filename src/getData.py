import numpy as np
import gzip
import os
from torchvision import datasets, transforms
import platform
import pickle
from torch.utils.data import random_split
from torchvision.datasets import ImageFolder

class GetDataSet(object):
    def __init__(self, dataSetName, isIID):
        self.name = dataSetName
        self.train_data = None
        self.train_label = None
        self.test_data = None
        self.test_label = None

        self._index_in_train_epoch = 0

        if self.name == 'mnist':
            self.mnistDataSetConstruct()
        elif self.name == 'fashionmnist':
            self.fashionmnistDataSetConstruct()
        elif self.name == 'cifar10':
            self.cifar10DataSetConstruct()
        else:
            pass

    def mnistDataSetConstruct(self):
        print("we are getting mnist dataset")
        trans_mnist = transforms.Compose(
            [transforms.ToTensor()])

        dataset_train = datasets.MNIST("../dataset", train=True, download=True, transform=trans_mnist)
        dataset_test = datasets.MNIST("../dataset", train=False, download=True, transform=trans_mnist)

        datatrain_list = []
        labeltrain_list = []
        datatest_list = []
        labeltest_list = []
        # 遍历所有样本
        for i in range(len(dataset_train)):
            # 获取样本数据并转换为 numpy 数组
            data_train = dataset_train[i][0].numpy()
            datatrain_list.append(data_train)
            label_train = np.array(np.int64(dataset_train[i][1]))
            labeltrain_list.append(label_train)
        for i in range(len(dataset_test)):
            data_test = dataset_test[i][0].numpy()
            datatest_list.append(data_test)
            label_test = np.array(np.int64(dataset_test[i][1]))
            labeltest_list.append(label_test)

        # 将列表转换为 numpy 数组
        datatrain_array = np.array(datatrain_list)
        labeltrain_array = np.array(labeltrain_list)
        datatest_array = np.array(datatest_list)
        labeltest_array = np.array(labeltest_list)

        self.train_data = datatrain_array
        self.train_label = labeltrain_array
        self.test_data = datatest_array
        self.test_label = labeltest_array
        print("get successfully")

    def fashionmnistDataSetConstruct(self):
        print("we are getting fashion-mnist dataset")
        trans_fashionmnist = transforms.Compose(
            [transforms.ToTensor()])

        dataset_train = datasets.FashionMNIST("../dataset", train=True, download=True, transform=trans_fashionmnist)
        dataset_test = datasets.FashionMNIST("../dataset", train=False, download=True, transform=trans_fashionmnist)

        datatrain_list = []
        labeltrain_list = []
        datatest_list = []
        labeltest_list = []
        # 遍历所有样本
        for i in range(len(dataset_train)):
            # 获取样本数据并转换为 numpy 数组
            data_train = dataset_train[i][0].numpy()
            datatrain_list.append(data_train)
            label_train = np.array(np.int64(dataset_train[i][1]))
            labeltrain_list.append(label_train)
        for i in range(len(dataset_test)):
            data_test = dataset_test[i][0].numpy()
            datatest_list.append(data_test)
            label_test = np.array(np.int64(dataset_test[i][1]))
            labeltest_list.append(label_test)

        # 将列表转换为 numpy 数组
        datatrain_array = np.array(datatrain_list)
        labeltrain_array = np.array(labeltrain_list)
        datatest_array = np.array(datatest_list)
        labeltest_array = np.array(labeltest_list)

        self.train_data = datatrain_array
        self.train_label = labeltrain_array
        self.test_data = datatest_array
        self.test_label = labeltest_array

    def cifar10DataSetConstruct(self):
        print("we are getting cifar dataset")
        trans_cifar = transforms.Compose(
            [transforms.ToTensor()])
        dataset_train = datasets.CIFAR10("../dataset", train=True, download=True, transform=trans_cifar)
        dataset_test = datasets.CIFAR10("../dataset", train=False, download=True, transform=trans_cifar)

        datatrain_list = []
        labeltrain_list = []
        datatest_list = []
        labeltest_list = []
        # 遍历所有样本
        for i in range(len(dataset_train)):
            # 获取样本数据并转换为 numpy 数组
            data_train = dataset_train[i][0].numpy()
            datatrain_list.append(data_train)
            label_train = np.array(np.int64(dataset_train[i][1]))
            labeltrain_list.append(label_train)
        for i in range(len(dataset_test)):
            data_test = dataset_test[i][0].numpy()
            datatest_list.append(data_test)
            label_test = np.array(np.int64(dataset_test[i][1]))
            labeltest_list.append(label_test)

        # 将列表转换为 numpy 数组
        datatrain_array = np.array(datatrain_list)
        labeltrain_array = np.array(labeltrain_list)
        datatest_array = np.array(datatest_list)
        labeltest_array = np.array(labeltest_list)

        self.train_data = datatrain_array
        self.train_label = labeltrain_array
        self.test_data = datatest_array
        self.test_label = labeltest_array

if __name__ == "__main__":
    'test data set'
    mnistDataSet = GetDataSet('mnist', False)  # test NON-IID
    if type(mnistDataSet.train_data) is np.ndarray and type(mnistDataSet.test_data) is np.ndarray and \
            type(mnistDataSet.train_label) is np.ndarray and type(mnistDataSet.test_label) is np.ndarray:
        print('the type of data is numpy ndarray')
    else:
        print('the type of data is not numpy ndarray')
    print('the shape of the train data set is {}'.format(mnistDataSet.train_data.shape))
    print('the shape of the test data set is {}'.format(mnistDataSet.test_data.shape))
    print('the shape of the train data set is {}'.format(mnistDataSet.train_label.shape))
    print('the shape of the test data set is {}'.format(mnistDataSet.test_label.shape))
    print(mnistDataSet.train_label[0:100], mnistDataSet.train_label[200:300])
