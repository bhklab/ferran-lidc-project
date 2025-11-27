import nrrd
import os
from configparser import ConfigParser
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms


PADDING = 8


def cut_relevant(image, mask):
    try:
        relevant_slices = [i for i in range(mask.size(2)) if mask[:, :, i].bool().any()]
    except IndexError:
        sl = image.size(2) // 2
        return [(image[:, :, sl-PADDING:sl+PADDING+1],
                torch.zeros(image.size(0), image.size(1), 2*PADDING+1), (sl-PADDING, sl+PADDING+1))]
    print(relevant_slices)
    if len(relevant_slices) == 0:
        minslice = image.size(2) // 2 - PADDING
        maxslice = image.size(2) // 2 + PADDING + 1
        return (image[:, :, minslice:maxslice], mask[:, :, minslice:maxslice], (minslice, maxslice))
    intervals = []
    for i, c in enumerate(relevant_slices):
        if i == 0:
            start = c
            continue
        if c > relevant_slices[i-1] + PADDING:
            intervals.append((start, relevant_slices[i-1]))
            start = c
    intervals.append((start, relevant_slices[-1]))
    intervals = [(max(x - PADDING, 0), min(y + PADDING + 1, mask.size(2) - 1)) for x, y in intervals]
    print(intervals)
    return [(image[:, :, x:y], mask[:, :, x:y], (x,y)) for x, y in intervals]


def resize(im, mdata):
    st = float(mdata['slice_thickness'])
    ps = float(mdata['pixel_spacing'])
    # im = F.interpolate(im.view(1, 1, im.size(0), im.size(1), im.size(2)), scale_factor=(ps, ps, st/1.25), mode='trilinear', align_corners=False, recompute_scale_factor=False)[0, 0, :, :, :]
    im = F.interpolate(im.view(1, 1, im.size(0), im.size(1), im.size(2)), scale_factor=(ps, ps, st), mode='trilinear', align_corners=False, recompute_scale_factor=False)[0, 0, :, :, :]
    return im

config = ConfigParser()
config.read('config.ini')

images_path = "/cluster/projects/radiomics/Temp/sejin/LIDC_IDRI_save/images"
masks_path = "/cluster/projects/radiomics/Temp/sejin/LIDC_IDRI_save/masks"
# images_path = "/home/ferran/datasets/lidc-idri/images"
# masks_path = "/home/ferran/datasets/lidc-idri/masks"
cut_images_path = "/cluster/projects/radiomics/Temp/ferran/datasets/images-std"
cut_masks_path = "/cluster/projects/radiomics/Temp/ferran/datasets/masks-std"
cut_images_path2 = "/cluster/projects/radiomics/Temp/ferran/datasets/images-std2"
cut_masks_path2 = "/cluster/projects/radiomics/Temp/ferran/datasets/masks-std2"


MEAN = -433.34765397465287
STD = 477.70377566671095
for img_idx in range(601, 1001):
    if img_idx in [238, 585]:
        continue
    fname = f"LIDC-IDRI-{img_idx:04}"
    img_name = os.path.join(images_path, fname+".nrrd")
    image, mdata = nrrd.read(img_name)
    image = torch.tensor(image, dtype=torch.float32)
    circle = image > image.min()
    image = np.clip(image, -1000, 1000)
    image = (image - MEAN) / STD
    mask_name = os.path.join(masks_path, fname+".nrrd")
    mask = torch.tensor(nrrd.read(mask_name)[0], dtype=torch.float32)
    nrrd.write(os.path.join(cut_images_path, fname+".nrrd"), image.numpy(), header=mdata)
    nrrd.write(os.path.join(cut_masks_path, fname+".nrrd"), mask.numpy().astype('int8'), header=mdata)
    image = resize(image, mdata)
    if mask.dim() == 0:
        mask = torch.zeros(image.size())
    else:
        mask = resize(mask, mdata)
    mask = mask > torch.tensor([0.5])
    nrrd.write(os.path.join(cut_images_path2, fname+".nrrd"), image.numpy(), header=mdata)
    nrrd.write(os.path.join(cut_masks_path2, fname+".nrrd"), mask.numpy().astype('int8'), header=mdata)
    print(img_idx, mask.size(0), mask.size(2))
