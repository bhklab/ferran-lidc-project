

from itertools import chain
import nrrd
from numpy import random
import os
import pytorch_lightning as pl
from torch.utils.data import IterableDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms
import torch
from configparser import ConfigParser
import pickle
import math
import pylidc
import pylidc.utils


config = ConfigParser()
config.read('config.ini')

random.seed(config.getint('main', 'random_seed'))


class RandomCrop(object):

    def __init__(self, size):
        self.size = size

    def is_valid(self, d, x, y, z):
        return torch.sum(d[1][x:x+self.size[0], y:y+self.size[1], z:z+self.size[2]]) > 0

    def get_random_crop(self, idx, d):
        maxv = [d[0].size()[i] - self.size[i] + 1 for i in range(3)]
        return (random.randint(0, maxv[i]) for i in range(3))

    def get_positive_crop(self, idx, d):
        scan = pylidc.query(pylidc.Scan).filter(pylidc.Scan.patient_id == f'LIDC-IDRI-{idx:04}').first()
        # nods = scan.cluster_annotations()
        nods = scan.annotations
        if len(nods) == 0:
            return self.get_random_crop(idx, d)
        nod_idx = random.randint(0, len(nods)-1) if len(nods) > 1 else 0
        bbox = nods[nod_idx].bbox()
        # _, bbox, _ = pylidc.utils.consensus(nods[nod_idx], clevel=0.5)
        bbox = [x.start for x in bbox] + [x.stop for x in bbox]
        for i in [0,1,3,4]:
            bbox[i] *= scan.pixel_spacing
            bbox[i] = int(bbox[i])
        for i in [2,5]:
            bbox[i] *= scan.slice_spacing
            bbox[i] = int(bbox[i])
        for i in [0,1,2]:
            bbox[i] = max(bbox[i] - self.size[i], 0)
            bbox[i+3] = min(bbox[i+3], d[0].size(i) - self.size[i])
            if i != 2:
                bbox[i] += 8
                bbox[i+3] -= 8
                if bbox[i] >= bbox[i+3]:
                    bbox[i], bbox[i+3] = bbox[i+3]-2, bbox[i]+2
        bbox = [(bbox[i] + bbox[i+3])//2 - 1 for i in range(3)] + [(bbox[i] + bbox[i+3])//2 + 1 for i in range(3)]
        return (random.randint(bbox[i], bbox[i+3]) for i in range(3))

    def __call__(self, idx, d, debug=False):
        if random.random() < 1:  # Forced positive samples
            x, y, z = self.get_positive_crop(idx, d)
            attempts = 20
            while attempts > 0 and not self.is_valid(d, x, y, z):
                x, y, z = self.get_positive_crop(idx, d)
                attempts -= 1
            if not self.is_valid(d, x, y, z):
                return None
        else:
            x, y, z = self.get_random_crop(idx, d)
        if debug:
            print(x, y, z)
        return tuple(i[x:x+self.size[0], y:y+self.size[1], z:z+self.size[2]] for i in d)



class LidcDataset(IterableDataset):

    def __init__(self, images_path, masks_path, start, end, ncrops):
        self.images_path = images_path
        self.masks_path = masks_path
        self.start, self.end = start, end
        self.ncrops = ncrops
        self.cached_idx = -1
        self.cached_image = None
        self.cached_mask = None
        # self.crop = RandomCrop((128, 128, 12))
        # self.crop = RandomCrop((128, 128, 16))
        # self.crop = RandomCrop((64, 64, 332))
        self.crop = RandomCrop((48, 48, 48))

    def load_image(self, idx):
        if idx == self.cached_idx:
            return
        self.cached_idx = idx
        mask_name = os.path.join(self.masks_path, f"LIDC-IDRI-{idx:04}.nrrd")
        self.cached_mask = torch.tensor(nrrd.read(mask_name)[0], dtype=torch.float32)
        torch.clamp(self.cached_mask, min=0, max=1, out=self.cached_mask)
        img_name = os.path.join(self.images_path, f"LIDC-IDRI-{idx:04}.nrrd")
        self.cached_image = torch.tensor(nrrd.read(img_name)[0], dtype=torch.float32)
        # self.cached_image = self.normalization(self.cached_image)
        if self.cached_mask.dim() < 3:
            self.cached_mask = torch.zeros(self.cached_image.size(), dtype=torch.float32)

    '''def __len__(self):
        return (self.end - self.start) * self.ncrops'''

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:  # Single-process
            iter_start = self.start
            iter_end = self.end
        else:
            per_worker = int(math.ceil((self.end - self.start) / float(worker_info.num_workers)))
            worker_id = worker_info.id
            iter_start = self.start + worker_id * per_worker
            iter_end = min(iter_start + per_worker, self.end)

        def it():
            for idx in range(iter_start, iter_end):
                # if idx <= 600:
                #     idx = idx % 5 + 1  # TODO Debug, remove line 
                if idx in [238, 585]:  # Images 238 and 585 don't exist
                    continue
                self.load_image(idx)
                for _ in range(self.ncrops):
                    rc = self.crop(idx, (self.cached_image, self.cached_mask))
                    if rc is not None:
                        yield rc
        return it()


class LidcPartialDataset(LidcDataset):

    def __init__(self, images_path, masks_path, image_list, ncrops):
        super(LidcPartialDataset, self).__init__(images_path, masks_path, 0, len(image_list), ncrops)
        self.image_list = image_list

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:  # Single-process
            iter_start = 0
            iter_end = len(self.image_list)
        else:
            per_worker = int(math.ceil(len(self.image_list) / float(worker_info.num_workers)))
            worker_id = worker_info.id
            iter_start = worker_id * per_worker
            iter_end = min(iter_start + per_worker, len(self.image_list))

        def it():
            idxs = list(range(iter_start, iter_end))
            random.shuffle(idxs)
            for idx in idxs:
                self.load_image(self.image_list[idx])
                for _ in range(self.ncrops * len(self.cached_image)):
                    i = random.randint(0, len(self.cached_image))
                    rc = self.crop((self.cached_image[i], self.cached_mask[i]))
                    yield rc
        return it()


class LidcDataModule(pl.LightningDataModule):

    def __init__(self):
        pass

    def prepare_data(self):
        pass

    def setup(self):
        self.train = LidcDataset(config.get('data', 'images_dir'),
                                 config.get('data', 'masks_dir'), 1, 601,
                                 ncrops=config.getint('data','train_number_of_crops'))
        self.val = LidcDataset(config.get('data', 'images_dir'),
                                 config.get('data', 'masks_dir'), 601, 701,
                                 ncrops=config.getint('data','val_number_of_crops'))
        self.test = LidcDataset(config.get('data', 'images_dir'),
                                 config.get('data', 'masks_dir'), 701, 1110,
                                 ncrops=config.getint('data','val_number_of_crops'))
        # Thickness 1.25
        # train = [1, 3, 5, 6, 7, 8, 11, 12, 13, 14, 16, 18, 21, 22, 23, 24, 27, 28, 30, 31, 33, 35, 37, 38, 40, 41, 42, 43, 44, 45, 46, 47, 49, 50, 51, 53, 54, 55, 58, 59, 60, 61, 62, 63, 64, 70, 73, 74, 77, 81, 87]
        # val = [89, 90, 93, 96, 102, 105, 108, 111, 112, 113, 116, 122, 124, 126, 135, 137]
        # Thickness 2.5
        # train = [2, 4, 9, 10, 15, 17, 19, 20, 25, 26, 29, 32, 34, 36, 39, 48, 52, 56, 57, 65, 67, 68, 71, 72, 75, 76, 80, 82, 83, 85, 88, 91, 92, 97, 99, 100, 109, 114, 118, 121, 123, 125, 128, 129, 131, 133, 138, 146, 155, 158, 161]
        # val = [164, 168, 169, 170, 176, 180, 192, 199, 206, 207, 211, 215, 218, 220, 223]
        # Thickness 50/50
        # train = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 48, 52, 56, 57, 65, 67, 68, 71, 72, 75, 76]
        # val = [42, 43, 44, 45, 46, 47, 49, 50, 80, 82, 83, 85, 88, 91, 92, 97]
        # self.train = LidcPartialDataset(config.get('data', 'images_dir'),
        #                          config.get('data', 'masks_dir'), train,
        #                          ncrops=config.getint('data','train_number_of_crops'))
        # self.val = LidcPartialDataset(config.get('data', 'images_dir'),
        #                          config.get('data', 'masks_dir'), val,
        #                          ncrops=config.getint('data','val_number_of_crops'))

    def train_dataloader(self):
        def worker_init_fn(worker_id):
            random.seed(torch.initial_seed() % 2**32)
        return DataLoader(self.train, batch_size=config.getint('data', 'batch_size'),
                          num_workers=config.getint('data', 'num_workers'), pin_memory=True,
                          worker_init_fn=worker_init_fn)

    def val_dataloader(self):
        def worker_init_fn(worker_id):
            random.seed(torch.initial_seed() % 2**32)
        return DataLoader(self.val, batch_size=config.getint('data', 'batch_size'),
                          num_workers=config.getint('data', 'num_workers'), pin_memory=True,
                          worker_init_fn=worker_init_fn)

    def test_dataloader(self):
        def worker_init_fn(worker_id):
            random.seed(torch.initial_seed() % 2**32)
        return DataLoader(self.test, batch_size=config.getint('data', 'batch_size'),
                          num_workers=config.getint('data', 'num_workers'), pin_memory=True,
                          worker_init_fn=worker_init_fn)

if __name__ == "__main__":
    dm = LidcDataModule()
    dm.setup()
    p = 0
    t = 0
    for i, a in enumerate(dm.train_dataloader()):
        b = a[1][:,:,:,4:-4].reshape(-1)
        p += b.sum()
        t += len(b)
        if i % 10 == 0:
            print(i, p/t)
    print(p/t)

