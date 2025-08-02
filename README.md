# [TIFS] FLGuardian: Defending against Model Poisoning Attacks via Fine-grained Detection in Federated Learning

![](./FLGuardian.png)

# Requirements

python=3.9

pytorch=1.13.1

scikit-learn==1.0.2

hdbscan==0.8.33

# Quick Start

```
python FLGuardian.py -nc 100 -cf 0.1 -E 2 -ME 2 -B 64 -mn mnist_cnn -ncomm 200 -iid 0 -lr 0.01 -mlr 0.01 -vf 10 -g 0 -at Trimmed-mean -mt 0.2 -ds fashionmnist
```

也可通过run_commands.sh脚本在服务器后台运行，将需要运行的命令输入在commands中，然后输入以下命令

```
chmod +x run_commands.sh
nohup ./run_commands.sh & 1>nohup.out 2>&1
```
