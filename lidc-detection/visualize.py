
import matplotlib.pyplot as plt
import nrrd
import sys
import torch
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
        if mask[:, :, sl].bool().any():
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


if __name__ == "__main__":
    if len(sys.argv) > 1:
        config = ConfigParser()
        config.read('config.ini')
        IMAGES_DIR = config.get('data', 'images_dir')
        MASKS_DIR = config.get('data', 'masks_dir')
        IMAGES_DIR = MASKS_DIR

        i = int(sys.argv[1])
        filename = f'LIDC-IDRI-{i:04}.nrrd'
        d = torch.tensor(nrrd.read(IMAGES_DIR+'/'+filename)[0])
        d -= d.min()
        d = d / d.max()
        mask = torch.tensor(nrrd.read(MASKS_DIR+'/'+filename)[0])

        visualize_with_mask(d, mask)
    else:
        import pickle
        with open('toview.pickle', 'rb') as f:
            while True:
                p, q, r = pickle.load(f)
                visualize_with_mask(p,q)
                visualize_with_mask(p,r)
