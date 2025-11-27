

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.metrics import MetricCollection, Accuracy, Precision, Recall
import random as rnd


class ConvLayer(nn.Module):

    def __init__(self, inc, outc, downsample, activation_prob=1):
        super(ConvLayer, self).__init__()
        self.downsample = downsample
        self.layer = nn.Sequential(
            nn.Conv3d(inc, outc, 3, padding=1, stride=1),
            nn.BatchNorm3d(outc),
            nn.ReLU(),
            nn.Conv3d(outc, outc, 3, padding=1, stride=1),
            nn.BatchNorm3d(outc),
            nn.ReLU(),
            nn.Conv3d(outc, outc, 3, padding=1, stride=1),
            nn.ReLU(),
        )
        self.projection = nn.Conv3d(inc, outc, 1)
        self.activation_prob = activation_prob
        self.activation_prob = 1
        for l in self.layer:
            if type(l) == nn.Conv3d or type(l) == nn.Conv2d:
                nn.init.xavier_uniform_(l.weight)
        nn.init.xavier_uniform_(self.projection.weight)

    def forward(self, x):
        if not self.training or rnd.random() < self.activation_prob:
            res = self.layer(x)
            x = self.projection(x)
            x = res + x
            if self.downsample:
                x = F.max_pool3d(x, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))
                # x = F.interpolate(x, scale_factor=(0.5, 0.5, 1), recompute_scale_factor=True)
            return x
        else:
            x = self.projection(x)
            if self.downsample:
                x = F.max_pool3d(x, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))
                # x = F.interpolate(x, scale_factor=(0.5, 0.5, 1), recompute_scale_factor=True)
            return x


class Encoder(nn.Module):

    def __init__(self):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList()
        self.layers.append(ConvLayer(1, 64, False, 1))
        self.layers.append(ConvLayer(64, 128, True, 1-0.5*1/9))
        self.layers.append(ConvLayer(128, 256, True, 1-0.5*2/9))
        self.layers.append(ConvLayer(256, 512, True, 1-0.5*3/9))

    def forward(self, x):
        partial = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            partial.append(x)
        return x, partial


class Decoder(nn.Module):

    def __init__(self):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList()
        self.layers.append(ConvLayer(1024, 256, False, 1-0.5*5/9))
        self.layers.append(ConvLayer(512, 128, False, 1-0.5*6/9))
        self.layers.append(ConvLayer(256, 64, False, 1-0.5*7/9))
        self.layers.append(ConvLayer(128, 64, False, 1-0.5*8/9))
        # self.uplayers = nn.ModuleList()
        # self.uplayers.append(nn.ConvTranspose3d(512, 512, 2, 2))
        # self.uplayers.append(nn.ConvTranspose3d(256, 256, 2, 2))
        # self.uplayers.append(nn.ConvTranspose3d(128, 128, 2, 2))
        # self.uplayers.append(nn.ConvTranspose3d(64, 64, 2, 2))

    def forward(self, x, partial):
        for i, layer in enumerate(self.layers):
            # x = self.uplayers[i](x) 
            x = F.interpolate(x, scale_factor=(2, 2, 2))
            x = torch.cat((x, partial[-i-1]), dim=1)
            x = layer(x)
        return x


class Network(nn.Module):

    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.bridge = ConvLayer(512, 512, True, 1-0.5*4/9)
        # self.bridge = ConvLayer(256, 256, True)
        self.final_layer = nn.Sequential(
            nn.Conv3d(64, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x, partial = self.encoder(x)
        x = self.bridge(x)
        x = self.decoder(x, partial)
        x = self.final_layer(x)
        return x


class Model(pl.LightningModule):

    def __init__(self):
        super().__init__()
        self.network = Network()

        self.lr = 0.01

        self.val_metrics = MetricCollection({
            'val_accuracy': Accuracy(),
            'val_precision': Precision(),
            'val_recall': Recall()
        })

    def loss_fn(self, y_hat, y):
        tp = torch.sum(y * y_hat)
        eps = 1e-8
        loss = 1 - 2 * (tp + eps) / (torch.sum(y_hat) + torch.sum(y) + eps) 
        return loss 

        tp = torch.sum(y * y_hat) + eps
        tn = torch.sum((1-y) * (1-y_hat)) + eps
        p_den = y.sum() + y_hat.sum() + eps
        n_den = torch.sum(2 - y - y_hat) + eps
        loss = 2 - tp/p_den - tn/n_den
        # loss = 1 - (2*tp + eps) / (torch.sum(y_hat) + torch.sum(y) + eps) 
        return loss

    def forward(self, x):
        x = x.view(x.size(0), 1, x.size(1), x.size(2), x.size(3))
        x = self.network(x)
        x = x[:, 0, :, :]
        return x

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)  
        # y = y[:, 16:-16, 16:-16, 4:-4]
        # y_hat = y_hat[:, 16:-16, 16:-16, 4:-4]
        y = y.reshape(-1)
        y_hat = y_hat.reshape(-1)
        loss = self.loss_fn(y_hat, y)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)  
        # y = y[:, 16:-16, 16:-16, 4:-4]
        # y_hat = y_hat[:, 16:-16, 16:-16, 4:-4]
        y = y.reshape(len(y), -1)
        y_hat = y_hat.reshape(len(y), -1)
        y = y.reshape(-1)
        y_hat = y_hat.reshape(-1)
        loss = self.loss_fn(y_hat, y)
        # loss = 0
        # for i in range(len(y)):
        #     loss += self.loss_fn(y_hat[i, :], y[i, :])
        # loss /= len(y)
        return {'loss': loss, 'pred': y_hat, 'target': y.long()}

    def validation_step_end(self, outputs):
        self.val_metrics(outputs['pred'], outputs['target'])
        if outputs['loss'].dim() == 0:
            return outputs['loss']
        return sum(outputs['loss'])/len(outputs['loss'])

    def validation_epoch_end(self, outputs, log_lr=True):
        cm = self.val_metrics.compute()
        self.log_dict(self.val_metrics, on_step=False, on_epoch=True, prog_bar=True)
        prec = cm['val_precision']
        rec = cm['val_recall']
        fsc = 2*prec*rec / (prec+rec) if (prec+rec) != 0 else 0
        self.log('val_fscore_epoch', fsc, prog_bar=True)
        self.log('val_loss', sum(outputs)/len(outputs), prog_bar=True)
        if log_lr:
            self.log('lr', self.optimizers().param_groups[0]['lr'], prog_bar=True)

    def test_step(self, batch, batch_idx):
        return self.validation_step(batch, batch_idx)

    def test_step_end(self, outputs):
        return self.validation_step_end(outputs)

    def test_epoch_end(self, outputs):
        return self.validation_epoch_end(outputs, log_lr=False)

    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr=self.lr, weight_decay=1e-5)
        return {
            'optimizer': optimizer,
            # 'lr_scheduler': torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, eps=1e-10),
            # 'monitor': 'val_loss',
            # 'interval': 'epoch',
            # 'frequency': 1,
            # 'lr_scheduler': torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.001, steps_per_epoch=600, epochs=50),
            # 'interval': 'step',
            }

