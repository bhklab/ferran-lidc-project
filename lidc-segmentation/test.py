from typing import OrderedDict
from model import Model
from data import LidcDataModule
from pytorch_lightning import Trainer
import pickle
import torch


data = LidcDataModule()
data.prepare_data()
data.setup()

# model = Model()
model = Model.load_from_checkpoint('trained.ckpt')

trainer = Trainer(accelerator='dp', gpus=-1)
trainer.test(model, test_dataloaders=[data.train_dataloader()])
trainer.test(model, test_dataloaders=[data.val_dataloader()])
trainer.test(model, test_dataloaders=[data.test_dataloader()])
