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

# checkpoint = torch.load('trained.ckpt', map_location=lambda storage, loc: storage)
# nsd = OrderedDict()
# for k, v in checkpoint['state_dict'].items():
#     nsd[k.replace('4.weight','3.weight').replace('4.bias','3.bias')] = v
# del checkpoint
# model.load_state_dict(nsd)

# trainer = Trainer(accelerator='dp', gpus=-1)
# trainer.test(model, test_dataloaders=[data.train_dataloader()])
# trainer.test(model, test_dataloaders=[data.val_dataloader()])
# # TODO trainer.test(model, test_dataloaders=data.test_dataloader())
# exit(0)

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
    if m == 1:
        with open('toview.pickle', 'wb') as f:
            pickle.dump([d[0][0], d[1][0], res[0].detach()], f)
    else:
        with open('toview.pickle', 'ab') as f:
            pickle.dump([d[0][0], d[1][0], res[0].detach()], f)
    if m >= 4:
        break
