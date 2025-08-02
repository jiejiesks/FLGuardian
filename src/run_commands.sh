#!/bin/bash

# 命令列表
commands=(
"python FLGuardian.py -nc 100 -cf 0.1 -E 2 -ME 2 -B 64 -mn mnist_cnn -ncomm 200 -iid 0 -lr 0.01 -mlr 0.01 -vf 10 -g 0 -at Trimmed-mean -mt 0.2 -ds fashionmnist"
"python FLGuardian.py -nc 100 -cf 0.1 -E 2 -ME 2 -B 64 -mn mnist_cnn -ncomm 200 -iid 0 -lr 0.01 -mlr 0.01 -vf 10 -g 0 -at Scaling -mt 0.2 -ds fashionmnist"
)

# 依次执行命令
for command in "${commands[@]}"; do
  $command
done

# nohup ./run_commands.sh & 1>nohup.out 2>&1