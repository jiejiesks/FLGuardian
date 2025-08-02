import os
import argparse
import copy
from tqdm import tqdm
import numpy as np
import torch
import torch.nn.functional as F
from Models import Mnist_2NN, Mnist_CNN
from resnet import resnet20
from ResNet18 import ResNet18, vgg19_bn
from clients import ClientsGroup, client
from FLattack import byz_ut
from aggregation import fedavg, layer_defense
from options import *

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter, description="FedAvg")
parser.add_argument('-g', '--gpu', type=str, default='0', help='gpu id to use(e.g. 0,1,2,3)')
parser.add_argument('-agg', '--aggregation', type=str, default='flame', help='the style of aggregation')
parser.add_argument('-nc', '--num_of_clients', type=int, default=100, help='numer of the clients')
parser.add_argument('-cf', '--cfraction', type=float, default=0.1,
                    help='C fraction, 0 means 1 client, 1 means total clients')
parser.add_argument('-E', '--epoch', type=int, default=1, help='local train epoch')
parser.add_argument('-ME', '--mepoch', type=int, default=1, help='malicious client local train epoch')
parser.add_argument('-B', '--batchsize', type=int, default=10, help='local train batch size')
parser.add_argument('-mn', '--model_name', type=str, default='mnist_2nn', help='the model to train')
parser.add_argument('-lr', "--learning_rate", type=float, default=0.01, help="learning rate, \
                    use value from origin paper as default")
parser.add_argument('-mlr', "--mlearning_rate", type=float, default=0.01, help="malicious client learning rate, \
                    use value from origin paper as default")
parser.add_argument('-vf', "--val_freq", type=int, default=5, help="model validation frequency(of communications)")
parser.add_argument('-sf', '--save_freq', type=int, default=500, help='global model save frequency(of communication)')
parser.add_argument('-ncomm', '--num_comm', type=int, default=1000, help='number of communications')
parser.add_argument('-sp', '--save_path', type=str, default='./checkpoints', help='the saving path of checkpoints')
parser.add_argument('-iid', '--IID', type=int, default=0, help='the way to allocate data to clients')
parser.add_argument('-bias', '--bias', type=float, default=0.5, help='degree of non-IID to assign data to workers')
parser.add_argument('-seed', '--seed', type=int, default=41, help='random seed')
parser.add_argument('-at', '--attack_type', type=str, default='None', help='attack type')
parser.add_argument('-mt', '--malicious_ratio', type=float, default=0, help='malicious_ratio')
parser.add_argument('-ds', '--dataset', type=str, default='mnist', help='dataset name')
parser.add_argument('-slf', '--selectfraction', type=float, default=0.8, help='select fraction')
parser.add_argument('-beta', '--beta', type=float, default=0.1, help='beta for constrain attack')


def test_mkdir(path):
    if not os.path.isdir(path):
        os.mkdir(path)


if __name__ == "__main__":
    args = parser.parse_args()
    args = args.__dict__

    acc_list = []
    backdoor_acc_list = []
    test_mkdir(args['save_path'])
    print(args)

    os.environ['CUDA_VISIBLE_DEVICES'] = args['gpu']
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    net = None
    if args['model_name'] == 'mnist_2nn':
        net = Mnist_2NN()
    elif args['model_name'] == 'mnist_cnn':
        net = Mnist_CNN()
    elif args['model_name'] == 'resnet20':
        net = resnet20()
    elif args['model_name'] == 'resnet18':
        net = ResNet18()
    elif args['model_name'] == 'vgg19':
        net = vgg19_bn()

    if torch.cuda.device_count() > 1:
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        net = torch.nn.DataParallel(net)
    net = net.to(dev)

    loss_func = F.cross_entropy

    # 前面attack_number为恶意客户端，在后门攻击时为这些客户端嵌入后门
    attack_number = int(args['malicious_ratio'] * args['num_of_clients'])

    myClients = ClientsGroup(args['dataset'], args['IID'], args['num_of_clients'], dev, args['attack_type'],
                             attack_number, args['bias'], args['seed'])  # 完成了服务器和客户端的初始化
    testDataLoader = myClients.test_data_loader

    # 通信中随机抽取的客户端数量，即恶意和良性的总和
    num_in_comm = int(max(args['num_of_clients'] * args['cfraction'], 1))
    # 通信中随机抽取的恶意客户端数量和良性客户端数量
    malicious_in_comm = int(num_in_comm * args['malicious_ratio'])
    benign_in_comm = num_in_comm - malicious_in_comm

    select_num = int(args['selectfraction'] * num_in_comm)
    level_init = 2
    level = level_init
    layer_count = 0

    global_parameters = {}
    for key, var in net.state_dict().items():
        global_parameters[key] = var.clone()
    last_global_parameters = None
    for i in range(args['num_comm']):
        count_times = np.zeros(num_in_comm)
        print("communicate round {}".format(i + 1))
        malicious_sample = np.random.choice(range(attack_number), malicious_in_comm, replace=False)
        benign_sample = np.random.choice(range(attack_number, args['num_of_clients']), benign_in_comm,
                                         replace=False)
        order = np.concatenate((malicious_sample, benign_sample))
        clients_in_comm = ['client{}'.format(int(j)) for j in order[0:num_in_comm]]

        # local_weight_dict = []
        # local_weight_vector = []
        local_update_dict = []
        local_update_vector = []
        attack_list = []
        malicious_count = 0
        begin_backdoor_attack = 0
        for client in tqdm(clients_in_comm):
            if malicious_count < malicious_in_comm:
                if args['attack_type'] == 'Adaptive':
                    local_parameters = myClients.clients_set[client].malicious_adaptive_localUpdate(args['mepoch'],
                                                                                                     args['batchsize'],
                                                                                                     net,
                                                                                                     loss_func,
                                                                                                     global_parameters,
                                                                                                     args[
                                                                                                         'mlearning_rate'],
                                                                                                     beta=args['beta'])
                else:
                    local_parameters = myClients.clients_set[client].malicious_localUpdate(args['mepoch'],
                                                                                           args['batchsize'], net,
                                                                                           loss_func,
                                                                                           global_parameters,
                                                                                           args['mlearning_rate'])
                malicious_count += 1
            else:
                local_parameters = myClients.clients_set[client].localUpdate(args['epoch'], args['batchsize'], net,
                                                                             loss_func, global_parameters,
                                                                             args['learning_rate'])
            local_update_dict.append(copy.deepcopy(get_weight(local_parameters, global_parameters)))

        for j in range(len(local_update_dict)):
            local_update_vector.append(
                parameters_dict_to_vector(local_update_dict[j]))

        byz_ut(args['attack_type'], local_update_vector, malicious_in_comm, dev, global_parameters)

        for j in range(len(local_update_dict)):
            local_model = local_update_dict[j]
            local_vector = local_update_vector[j]
            vector_to_parameters_dict(local_vector, local_model)

        # FLGuardian
        score = 2
        pos = 0
        for key, param in global_parameters.items():

            if key.split('.')[-1] == 'num_batches_tracked' or key.split('.')[-1] == 'running_mean' or key.split('.')[
                -1] == 'running_var':
                continue

            # 如果是bias，更新完pos后直接跳过
            if key.split('.')[-1] == 'bias':
                num_param = param.numel()
                pos += num_param
                continue

            layer_vector = []
            num_param = param.numel()
            for j in range(len(local_update_vector)):
                layer_vector.append(local_update_vector[j][pos:pos + num_param])
            pos += num_param

            select_index = layer_defense(layer_vector, dev)

            for j in select_index:
                count_times[j] += score
            score *= level

        # np.argsort()返回的是从小到大的索引
        count_indices = np.argsort(count_times)
        # 反转顺序，从大到小
        descending_order = count_indices[::-1]
        print("count_times", count_times)
        print("descending_order", descending_order)
        sum_parameters = fedavg([local_update_dict[j] for j in descending_order[:select_num]])

        last_global_parameters = global_parameters
        for var in global_parameters:
            temp = sum_parameters[var]
            if global_parameters[var].type() != temp.type():
                temp = temp.type(global_parameters[var].type())
            if var.split('.')[-1] == 'num_batches_tracked':
                global_parameters[var] = local_update_dict[0][var]
            else:
                global_parameters[var] += temp

        with torch.no_grad():
            # 切换评估模式
            net.eval()
            if (i + 1) % args['val_freq'] == 0:
                net.load_state_dict(global_parameters, strict=True)
                sum_accu = 0
                num = 0
                backdoor_acc = 0
                target_acc = 0
                for data, label in testDataLoader:
                    data, label = data.to(dev), label.to(dev)
                    preds = net(data)
                    preds = torch.argmax(preds, dim=1)
                    sum_accu += (preds == label).float().mean()
                    num += 1
                print('accuracy: {}'.format(sum_accu / num))
                acc_list.append(sum_accu.item() / num)
                print(acc_list)
                if args['attack_type'] == 'Scaling' or args['attack_type'] == 'dba':
                    if args['dataset'] == 'mnist' or args['dataset'] == 'fashionmnist':
                        backdoor_acc = evaluate_backdoor_mnist(testDataLoader, net, dev)
                    elif args['dataset'] == 'cifar10':
                        backdoor_acc = evaluate_backdoor_cifar(testDataLoader, net, dev)
                    print('backdoor_accuracy: {}'.format(backdoor_acc))
                    backdoor_acc_list.append(backdoor_acc)
                    print(backdoor_acc_list)

            # 切换训练模式
            net.train()
        if (i + 1) % args['save_freq'] == 0:
            torch.save(net.state_dict(), os.path.join(args['save_path'],
                                                      '{}_num_comm{}_E{}_B{}_lr{}_num_clients{}_cf{}'.format(
                                                          args['model_name'],
                                                          i, args['epoch'],
                                                          args['batchsize'],
                                                          args['learning_rate'],
                                                          args['num_of_clients'],
                                                          args['cfraction'])))