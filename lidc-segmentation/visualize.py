
import matplotlib.pyplot as plt
import nrrd
import sys
import torch
import numpy as np
from scipy.ndimage import zoom
from configparser import ConfigParser


class IndexTracker(object):
    def __init__(self, ax, X, X2, ind=None):
        self.ax = ax
        ax.set_title('use scroll wheel to navigate images')

        self.X = X
        self.X2 = X2
        rows, cols, self.slices = X.shape
        if ind is None:
            self.ind = self.slices//2
        else:
            self.ind = ind

        self.im = ax.imshow(self.X[:, :, self.ind], vmin=0, vmax=1)
        self.update()

    def onscroll(self, event):
        if event.button == 'up':
            self.ind = (self.ind - 1) % self.slices
        else:
            self.ind = (self.ind + 1) % self.slices
        self.update()

    def update(self):
        self.im.set_data(self.X[:, :, self.ind])
        self.ax.set_ylabel('slice %s' % self.ind)
        self.im.axes.figure.canvas.draw()

    def onclick(self, b):
        self.im.set_data(self.X2[:, :, self.ind])
        self.ax.set_ylabel('slice %s' % self.ind)
        self.im.axes.figure.canvas.draw()

    def onrelease(self, b):
        self.im.set_data(self.X[:, :, self.ind])
        self.ax.set_ylabel('slice %s' % self.ind)
        self.im.axes.figure.canvas.draw()


def visualize_with_mask(d, mask):
    lsl = []
    for sl in range(mask.shape[2]):
        if (mask[:, :, sl] > 0.5).any():
            lsl.append(sl)
    print(lsl)
    if len(lsl) == 0:
        lsl = [0]

    fig, ax = plt.subplots(1, 1)
    tracker = IndexTracker(ax, d, mask, lsl[0])
    fig.canvas.mpl_connect('scroll_event', tracker.onscroll)
    fig.canvas.mpl_connect('button_press_event', tracker.onclick)
    fig.canvas.mpl_connect('button_release_event', tracker.onrelease)
    plt.show()

import torch.nn.functional as F
def resize(im, mdata):
    st = float(mdata['slice_thickness'])
    ps = float(mdata['pixel_spacing'])
    im = F.interpolate(im.view(1, 1, im.size(0), im.size(1), im.size(2)), scale_factor=(ps, ps, st), mode='trilinear', align_corners=False, recompute_scale_factor=False)[0, 0, :, :, :]
    # im = F.interpolate(im.view(1, 1, im.size(0), im.size(1), im.size(2)), scale_factor=(ps, ps, st), mode='trilinear', align_corners=False, recompute_scale_factor=False)[0, 0, :, :, :]
    return im

if __name__ == "__main__":
    if len(sys.argv) > 1:
        config = ConfigParser()
        config.read('config.ini')
        IMAGES_DIR = config.get('data', 'images_dir')
        MASKS_DIR = config.get('data', 'masks_dir')

        i = int(sys.argv[1])
        filename = f'LIDC-IDRI-{i:04}.nrrd'
        # d, md = nrrd.read(IMAGES_DIR+'/'+filename)
        d, md = nrrd.read('stdi.nrrd')
        d = torch.tensor(d)
        d -= d.min()
        d = d / d.max()
        # mask, md = nrrd.read(MASKS_DIR+'/'+filename)
        mask, md = nrrd.read('stdm.nrrd')
        visualize_with_mask(mask, mask)
    else:
        import pickle
        for i in range(1, 50):
            print(i)
            with open(f'ccc{i}.pickle', 'rb') as f:
                p, q, r = pickle.load(f)
                if p.numel() == 0:
                    continue
                p -= p.min()
                p /= p.max()
                visualize_with_mask(p,q)
                visualize_with_mask(p,r)
                # visualize_with_mask(p[16:128-16, 16:128-16, :],q[16:128-16, 16:128-16, :])
                # visualize_with_mask(p[16:128-16, 16:128-16, :],r[16:128-16, 16:128-16, :])
