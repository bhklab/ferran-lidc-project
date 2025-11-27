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
        if downsample:
            first_stride = 2
        else:
            first_stride = 1
        self.layer = nn.Sequential(
            nn.BatchNorm2d(inc),
            # nn.LeakyReLU(),
            nn.ReLU(),
            nn.Conv2d(outc, outc, 3, padding=1, stride=1),
            nn.BatchNorm2d(outc),
            # nn.LeakyReLU(),
            nn.ReLU(),
            nn.Conv2d(outc, outc, 3, padding=1, stride=1),
            # nn.BatchNorm3d(outc),
            # nn.LeakyReLU(),
            # nn.Conv3d(outc, outc, 3, padding=1, stride=1),
        )
        self.projection = nn.Conv2d(inc, outc, 3, padding=1, stride=1)
        self.activation_prob = activation_prob
        for l in self.layer:
            if type(l) == nn.Conv3d or type(l) == nn.Conv2d:
                nn.init.xavier_uniform_(l.weight)
        nn.init.xavier_uniform_(self.projection.weight)

    def forward(self, x):
        if not self.training or rnd.random() < self.activation_prob:
            x = self.projection(x)
            res = self.layer(x)
            if self.downsample:
                # x = F.interpolate(x, scale_factor=(0.5, 0.5), recompute_scale_factor=True)
                x = F.max_pool2d(x, 2)
            return res + x
        else:
            x = self.projection(x)
            if self.downsample:
                # x = F.interpolate(x, scale_factor=(0.5, 0.5), recompute_scale_factor=True)
                x = F.max_pool2d(x, 2)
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
        self.bridge = ConvLayer(512, 512, True, 1-0.5*4/9)
        # self.bridge = ConvLayer(256, 256, True)
        # self.final_layer = nn.Sequential(
        #     nn.Conv2d(64, 1, 1),
        #     nn.Sigmoid(),
        # )

    def forward(self, x):
        x, partial = self.encoder(x)
        x = self.bridge(x)
        x = self.decoder(x, partial)
        # x = self.final_layer(x)
        return x


class ConvGRU(nn.Module):
    # See doi:10.1109/wacv.2017.11

    def __init__(self, inc, hidc):
        super().__init__()
        self.inc = inc
        self.hidc = hidc
        self.update = nn.Sequential(
            nn.Conv2d(inc + hidc, hidc, 3, padding=1),
            nn.Sigmoid(),
        )
        self.reset = nn.Sequential(
            nn.Conv2d(inc + hidc, hidc, 3, padding=1),
            nn.Sigmoid(),
        )
        self.cact = nn.Sequential(
            nn.Conv2d(inc + hidc, hidc, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, inp, hid):
        if hid is None:
            hid = torch.zeros(inp.size(), device=inp.device)
        z = self.update(torch.cat([inp, hid], dim=1))
        r = self.reset(torch.cat([inp, hid], dim=1))
        hh = self.cact(torch.cat([inp, r * hid], dim=1))
        return (1-z) * hid + z * hh


class Model(pl.LightningModule):

    def __init__(self):
        super().__init__()
        self.network = UNet()
        self.forward_gru = ConvGRU(64, 64)
        self.backward_gru = ConvGRU(64, 64)
        self.final_layer = nn.Sequential(
            nn.Conv2d(128, 1, 1),
            nn.Sigmoid(),
        )

        self.lr = 0.01

        self.val_metrics = MetricCollection({
            'val_accuracy': Accuracy(),
            'val_precision': Precision(),
            'val_recall': Recall()
        })

    def loss_fn(self, y_hat, y):
        # ez = torch.exp(y_hat)
        # # ez_margin = torch.exp(y_hat - 0.5)
        # enz = torch.exp(1-y_hat)
        # focus = 0.5
        # loss = torch.sum(y * torch.log(ez / (ez + enz))) + torch.sum((1 - enz / (ez + enz))**focus * (1-y) * torch.log(enz / (ez + enz))) 
        # # loss = torch.sum(y * torch.log(ez_margin / (ez_margin + enz))) + torch.sum((1-y) * torch.log(enz / (ez + enz))) 
        # # print([a.item() for a in [torch.sum(ez + enz), loss, torch.exp(-loss/y.numel())]])
        # loss = -loss/y.numel()
        # return loss

        # eps = 1
        # tp = torch.sum(y * y_hat)
        # prec = (eps + tp) / (eps + torch.sum(y_hat))
        # rec = (eps + tp) / (eps + torch.sum(y))
        # return 1 - 2 * prec * rec / (prec + rec)

        # w0 = 1 / (1 + torch.sum(1-y))**2
        # w1 = 1 / (1 + torch.sum(y))**2
        # num = 1e-8 + w1 * torch.sum(y * y_hat) + w0 * torch.sum((1-y) * (1-y_hat))
        # den = 1e-8 + w1 * torch.sum(y + y_hat) + w0 * torch.sum(2 - y - y_hat)
        # # print([a.item() for a in [w0, w1, num, den]])
        # return 1 - 2*num/den

        # alpha = 0.5
        # beta = 0.5
        # tn = torch.sum((1-y_hat) * (1-y))
        # tp = torch.sum(y * y_hat)
        # fp = torch.sum(y_hat * (1-y))
        # fn = torch.sum((1-y_hat) * y)
        # return 1 - tp / (tp + alpha * fp + beta * fn)

        tp = torch.sum(y * y_hat)
        eps = 1e-8
        loss = 1 - 2 * tp / (torch.sum(y_hat) + torch.sum(y) + eps) 
        if loss < 0:
            print([torch.min(y*y_hat), torch.max(y*y_hat), tp, torch.sum(y), torch.sum(y_hat), tp+eps, (torch.sum(y_hat) + torch.sum(y) + eps), 2 * (tp + eps) / (torch.sum(y_hat) + torch.sum(y) + eps), loss])
        return loss 
    
        y_hat = torch.stack([1-y_hat, y_hat], dim=1)
        # beta = 0.5
        # beta = 1 - 0.0030  # Proportion of positive pixels in the dataset
        # beta = 1 - sum(y)/y.numel()
        # beta = self.weight_beta
        # return 1 - (torch.sum(y * y_hat)) / (torch.sum(y * y_hat) + (1-beta) * torch.sum((1-y) * y_hat) + beta * torch.sum(y * (1-y_hat)))
        # return 1 - 1 / (1 + (1-beta) * torch.sum((1-y) * y_hat) + beta * torch.sum(y * (1-y_hat)))
        # p = 0.0030  # Proportion of positive pixels in the dataset
        weight = torch.tensor([torch.sum(y), torch.sum(1-y)], device=y.device)
        return torch.nn.NLLLoss(weight=weight)(y_hat, y.long()) + 1

    def forward(self, x):
        # y = []
        # hid = None
        # for z in range(x.size(3)):
        #     inp = x[:, :, :, z].view(x.size(0), 1, x.size(1), x.size(2))
        #     inp = self.network(inp)
        #     inp = self.gru(inp, hid)
        #     hid = inp
        #     inp = self.final_layer(inp)
        #     y.append(inp[:, 0, :, :])
        # y = torch.stack(y, dim=3)
        # return y
        proc = []
        for z in range(x.size(3)):
            inp = x[:, :, :, z].view(x.size(0), 1, x.size(1), x.size(2))
            proc.append(self.network(inp))
        hid = None
        forward = []
        for z in range(x.size(3)):
            hid = self.forward_gru(proc[z], hid)
            forward.append(hid)
        hid = None
        backward = []
        for z in range(x.size(3)-1, -1, -1):
            hid = self.backward_gru(proc[z], hid)
            backward.append(hid)
        y = [self.final_layer(torch.cat((f, b), dim=1)) for f, b in zip(forward, backward)]
        y = [i[:, 0, :, :] for i in y]
        y = torch.stack(y, dim=3)
        return y
            

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)  
        y = y[:, 16:-16, 16:-16, 4:-4]
        y_hat = y_hat[:, 16:-16, 16:-16, 4:-4]
        y = y.reshape(len(y), -1)
        y_hat = y_hat.reshape(len(y), -1)
        # loss = self.loss_fn(y_hat, y)
        loss = 0
        for i in range(len(y)):
            loss += self.loss_fn(y_hat[i, :], y[i, :])
        loss /= len(y)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)  
        y = y[:, 16:-16, 16:-16, 4:-4]
        y_hat = y_hat[:, 16:-16, 16:-16, 4:-4]
        y = y.reshape(len(y), -1)
        y_hat = y_hat.reshape(len(y), -1)
        # loss = self.loss_fn(y_hat, y)
        loss = 0
        for i in range(len(y)):
            loss += self.loss_fn(y_hat[i, :], y[i, :])
        loss /= len(y)
        return {'loss': loss, 'pred': y_hat, 'target': y.long()}

    def validation_step_end(self, outputs):
        self.val_metrics(outputs['pred'], outputs['target'])
        if outputs['loss'].dim() == 0:
            return outputs['loss']
        return sum(outputs['loss'])/len(outputs['loss'])

    def validation_epoch_end(self, outputs):
        cm = self.val_metrics.compute()
        self.log_dict(self.val_metrics, on_step=False, on_epoch=True, prog_bar=True)
        prec = cm['val_precision']
        rec = cm['val_recall']
        fsc = 2*prec*rec / (prec+rec) if (prec+rec) != 0 else 0
        self.log('val_fscore_epoch', fsc, prog_bar=True)
        self.log('val_loss', sum(outputs)/len(outputs), prog_bar=True)
        self.log('lr', self.optimizers().param_groups[0]['lr'], prog_bar=True)

    def test_step(self, batch, batch_idx):
        return self.validation_step(batch, batch_idx)

    def test_step_end(self, outputs):
        return self.validation_step_end(outputs)

    def test_epoch_end(self, outputs):
        return self.validation_epoch_end(outputs)

    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.99, weight_decay=1e-5)
        return {
            'optimizer': optimizer,
            'lr_scheduler': torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, eps=1e-10),
            'monitor': 'val_loss',
            'interval': 'epoch',
            'frequency': 1
            }
