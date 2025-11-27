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
    'max_epochs': 50,
   # 'precision': 16,
    'progress_bar_refresh_rate': 1,
    'terminate_on_nan': True,
    'profiler': True,
    # 'gradient_clip_val': 1
}

data = LidcDataModule()
data.prepare_data()
data.setup()

# if os.path.exists('ckpt.ckpt'):
#     model = Model.load_from_checkpoint('ckpt.ckpt')
# else:
#     model = Model()
model = Model()

comet_logger = CometLogger(
    api_key=os.environ.get("COMET_API_KEY"),
    project_name="lidc-segmentation",
    workspace="flopgui",
    experiment_name="test",
    save_dir=config.get('train', 'logs_dir'),
    offline=True
)
comet_logger.experiment.log_code(file_name='model.py')
comet_logger.experiment.log_code(file_name='data.py')
comet_logger.experiment.log_code(file_name='config.ini')

trainer = pl.Trainer(**TRAINER_SETTINGS, logger=comet_logger)

# lr_finder = trainer.tuner.lr_find(model, train_dataloader=data.train_dataloader(), val_dataloaders=data.train_dataloader(), min_lr=1e-12, max_lr=1e2, num_training=100)
# new_lr = lr_finder.suggestion()
new_lr = 1e-3
print('Using tuned learning rate', new_lr)
# print(lr_finder.results)
# exit(0)
model.lr = new_lr

trainer.fit(model, data)

trainer.save_checkpoint('trained.ckpt')
