#!/usr/bin/python3

from comet_ml import OfflineExperiment
from data import LidcDataModule
from model import Model
import pytorch_lightning as pl
from pytorch_lightning.loggers import CometLogger
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
import os
from configparser import ConfigParser


config = ConfigParser()
config.read('config.ini')


TRAINER_SETTINGS = {
    'accelerator': 'dp',
    # 'callbacks': [EarlyStopping(monitor='val_loss', patience=10)],
    'deterministic': True,
    'gpus': -1,  # All available
    # 'gpus': 1,
    'max_epochs': 3,
    # 'precision': 16,
    'progress_bar_refresh_rate': 1,
    'terminate_on_nan': True,
    # 'profiler': True
}

data = LidcDataModule()
data.prepare_data()
data.setup()

for par in [1e-3, 1e-4, 1e-5, 1e-6]:
    print(f"\n===== PARAMETER = 1 - {par} ====\n")

    model = Model(1-par)

    trainer = pl.Trainer(**TRAINER_SETTINGS)

    lr_finder = trainer.tuner.lr_find(model, data)
    new_lr = lr_finder.suggestion()
    # new_lr = 0.007
    print('Using tuned learning rate', new_lr)
    model.lr = new_lr

    trainer.fit(model, data)

