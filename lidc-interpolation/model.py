import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.metrics import MetricCollection, Accuracy, Precision, Recall
import random as rnd


class ConvLayer(nn.Module):

    def __init__(self, inc, outc, activation_prob=1):
        super(ConvLayer, self).__init__()
        self.layer = nn.Sequential(
            nn.BatchNorm2d(inc),
            nn.LeakyReLU(),
            nn.Conv2d(inc, outc, 3, padding=1, stride=1),
            nn.BatchNorm2d(outc),
            nn.LeakyReLU(),
            nn.Conv2d(outc, outc, 3, padding=1, stride=1),
            # nn.BatchNorm3d(outc),
            # nn.LeakyReLU(),
            # nn.Conv3d(outc, outc, 3, padding=1, stride=1),
        )
        self.projection = nn.Conv2d(inc, outc, 1)
        self.activation_prob = activation_prob
        for l in self.layer:
            if type(l) == nn.Conv3d or type(l) == nn.Conv2d:
                nn.init.xavier_uniform_(l.weight)
        nn.init.xavier_uniform_(self.projection.weight)

    def forward(self, x):
        if not self.training or rnd.random() < self.activation_prob:
            res = self.layer(x)
            x = self.projection(x)
            return res + x
        else:
            x = self.projection(x)
            return x


class Encoder(nn.Module):

    def __init__(self):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList()
        self.layers.append(ConvLayer(1, 64, 1))
        self.layers.append(ConvLayer(64, 64, 1-0.5*1/9))
        self.layers.append(ConvLayer(64, 128, 1-0.5*2/9))
        self.layers.append(ConvLayer(128, 256, 1-0.5*3/9))
        self.layers.append(ConvLayer(256, 512, 1-0.5*3/9))

    def forward(self, x):
        partial = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            partial.append(x)
            if i > 0:
                # x = F.interpolate(x, scale_factor=(0.5, 0.5))
                x = F.max_pool2d(x, 2)
        return x, partial


class Decoder(nn.Module):

    def __init__(self):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList()
        self.layers.append(ConvLayer(512+512, 256, 1-0.5*5/9))
        self.layers.append(ConvLayer(256+256, 128, 1-0.5*6/9))
        self.layers.append(ConvLayer(128+128, 64, 1-0.5*7/9))
        self.layers.append(ConvLayer(64+64, 64, 1-0.5*8/9))

    def forward(self, x, partial):
        for i, layer in enumerate(self.layers):
            x = F.interpolate(x, scale_factor=(2, 2))
            x = torch.cat((x, partial[-i-1]), dim=1)
            x = layer(x)
        return x


class UNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.bridge = ConvLayer(512, 512, 1-0.5*4/9)
        # self.bridge = ConvLayer(256, 256, True)
        self.final_layer = nn.Sequential(
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        add, partial = self.encoder(x)
        add = self.bridge(add)
        add = self.decoder(add, partial)
        return self.final_layer(add)


class Model(pl.LightningModule):

    def __init__(self):
        super().__init__()
        self.add_network = UNet()
        self.sub_network = UNet()
        self.lr = 0.01

    def loss_fn(self, y_hat, y):
        return torch.nn.functional.mse_loss(y_hat, y)

    def forward(self, x):
        # add = self.add_network(x)
        # sub = self.sub_network(x)
        # y = x + add - sub
        y = x
        return y[:, 0, :, :]

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)  
        y = y.reshape(len(y), -1)
        y_hat = y_hat.reshape(len(y), -1)
        loss = 0
        for i in range(len(y)):
            loss += self.loss_fn(y_hat[i, :], y[i, :])
        loss /= len(y)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)  
        y = y.reshape(len(y), -1)
        y_hat = y_hat.reshape(len(y), -1)
        loss = 0
        for i in range(len(y)):
            loss += self.loss_fn(y_hat[i, :], y[i, :])
        loss /= len(y)
        return loss

    def validation_epoch_end(self, outputs):
        self.log('val_loss', sum(outputs)/len(outputs), prog_bar=True)
        self.log('lr', self.optimizers().param_groups[0]['lr'], prog_bar=True)

    def test_step(self, batch, batch_idx):
        return self.validation_step(batch, batch_idx)

    def test_step_end(self, outputs):
        return self.validation_step_end(outputs)

    def test_epoch_end(self, outputs):
        return self.validation_epoch_end(outputs)

    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.95)
        return {
            'optimizer': optimizer,
            'lr_scheduler': torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, eps=1e-10),
            'monitor': 'val_loss',
            'interval': 'epoch',
            'frequency': 1
            }
