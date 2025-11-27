#!/bin/bash

#SBATCH -A radiomics_gpu -p gpu_radiomics -c 6 -t 20:0 --gres=gpu:1 --mem 32G --signal=SIGUSR1@90

source ~/env/bin/activate
python test.py  
