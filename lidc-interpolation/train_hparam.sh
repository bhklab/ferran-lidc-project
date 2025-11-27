#!/bin/bash

#SBATCH -A radiomics_gpu -p gpu_radiomics -c 6 -t 4:0:0 --gres=gpu:4 --mem 32G --signal=SIGUSR1@90

source ~/env/bin/activate
python train_hparam.py  
cp -n logs/*.zip ~/logs
