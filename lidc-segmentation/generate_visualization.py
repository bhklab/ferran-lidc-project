from typing import OrderedDict
from model import Model
from data import LidcDataModule
from pytorch_lightning import Trainer
import pickle
import torch


data = LidcDataModule()
data.prepare_data()
data.setup()

model = Model.load_from_checkpoint('trained.ckpt')

m = 0
for i, d in enumerate(data.train_dataloader()):
    # if i <= 35:
    #     continue
    # if d[1][0].max() == 0:
    #     continue
    m += 1
    print(i)
    res = model(d[0])
    # res = d[1][0]
    # visualize_with_mask(d[0][0], d[1][0])
    # visualize_with_mask(d[0][0], (res[0]).detach())
    # with open(f'toview{m}.pickle', 'wb') as f:
    with open(f'toview{m}.pickle', 'wb') as f:
        pickle.dump([d[0][0], d[1][0], res[0].detach()], f)
    if m >= 50:
        break
