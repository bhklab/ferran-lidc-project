from model import Model
from data import LidcDataModule
import os
import nrrd
import torch


device = torch.device('cuda')
model = Model.load_from_checkpoint('trained.ckpt')
model.to(device)

images_path = "/cluster/projects/radiomics/Temp/ferran/datasets/images-cut-2"
masks_path = "/cluster/projects/radiomics/Temp/ferran/datasets/masks-cut-2"
new_images_path = "/cluster/projects/radiomics/Temp/ferran/datasets/images-cut-3"
new_masks_path = "/cluster/projects/radiomics/Temp/ferran/datasets/masks-cut-3"


for img_idx in range(1, 11):
    fname = f"LIDC-IDRI-{img_idx:04}"
    image_name = os.path.join(images_path, fname)
    mask_name = os.path.join(masks_path, fname)
    os.mkdir(os.path.join(new_images_path, fname))
    os.mkdir(os.path.join(new_masks_path, fname))
    ld = nrrd.read(os.path.join(image_name, '0.nrrd'))
    thickness = float(ld[1]['slice_thickness'])
    print(img_idx, thickness)
    for imn in os.listdir(image_name):
        ld = nrrd.read(os.path.join(image_name, imn))
        im = torch.tensor(ld[0], dtype=torch.float32)
        res = []
        for z in range(im.size(2) - 1):
            res.append(im[:, :, z])
            if thickness >= 2:
                with torch.no_grad():
                    avgi = (im[:, :, z] + im[:, :, z+1]/2)
                    # inp = torch.stack([im[:, :, z-1], avgi, im[:, :, z+1]], dim=0)
                    inp = avgi
                    inp = inp.to(device)
                    pr = model(inp.view(1, 1, inp.size(0), inp.size(1)))[0, :, :]
                    res.append(pr.to(torch.device('cpu')))
                    torch.cuda.empty_cache()
        res.append(im[:, :, -1])
        res = torch.stack(res, dim=2)
        nrrd.write(os.path.join(new_images_path, fname, imn), res.numpy(), ld[1])
    for imn in os.listdir(mask_name):
        ld = nrrd.read(os.path.join(mask_name, imn))
        im = torch.tensor(ld[0], dtype=torch.float32)
        res = []
        for z in range(im.size(2) - 1):
            res.append(im[:, :, z])
            if thickness >= 2:
                res.append(-torch.ones(im[:,:,z].size()))
        res.append(im[:, :, -1])
        res = torch.stack(res, dim=2)
        nrrd.write(os.path.join(new_masks_path, fname, imn), res.numpy(), ld[1])
