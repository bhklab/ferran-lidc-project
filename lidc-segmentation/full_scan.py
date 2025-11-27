
import nrrd
import os
import pickle
import sys
import torch
import gc
from model import Model
import itertools

IMAGES_PATH = "/cluster/projects/radiomics/Temp/ferran/datasets/images-std2"
MASKS_PATH = "/cluster/projects/radiomics/Temp/ferran/datasets/masks-std2"
MODEL_PATH = "trained.ckpt"
CROP_SIZE = (128, 128, 16)
STRIDE = (128, 128, 16)
BATCH_SIZE = 20
DEVICE = torch.device("cuda")

def load_image(idx):
    mask_name = os.path.join(MASKS_PATH, f"LIDC-IDRI-{idx:04}.nrrd")
    mask = torch.tensor(nrrd.read(mask_name)[0], dtype=torch.float32, device=DEVICE)
    torch.clamp(mask, min=0, max=1, out=mask)
    img_name = os.path.join(IMAGES_PATH, f"LIDC-IDRI-{idx:04}.nrrd")
    image = torch.tensor(nrrd.read(img_name)[0], dtype=torch.float32, device=DEVICE)
    # image = self.normalization(image)
    if mask.dim() < 3:
        mask = torch.zeros(image.size(), dtype=torch.float32, device=DEVICE)
    return image, mask

def run_batch(model, batch, batch_cut, result, divisor):
    batch = torch.stack(batch, dim=0)
    res = model(batch)
    for cut, cut_res in zip(batch_cut, res):
        x, y, z = cut
        print(cut)
        print(cut_res.sum())
        print(cut_res.size())
        result[x:x+CROP_SIZE[0], y:y+CROP_SIZE[1], z:z+CROP_SIZE[2]] += cut_res
        divisor[x:x+CROP_SIZE[0], y:y+CROP_SIZE[1], z:z+CROP_SIZE[2]] += 1
    return result, divisor

idx = int(sys.argv[1])
torch.autograd.set_grad_enabled(False)

model = Model.load_from_checkpoint(MODEL_PATH, map_location=DEVICE)
model.cuda(0)
model.eval()

image, mask = load_image(idx)
print(image.size())
result = torch.zeros(image.size(), device=DEVICE)
divisor = torch.zeros(image.size(), device=DEVICE)

batch = []
batch_cut = []

for cut in itertools.product(*[range(0, image.size(i), STRIDE[i]) for i in range(3)]):
    x, y, z = [min(x, image.size(i) - CROP_SIZE[i]) for i, x in enumerate(cut)]
    batch_cut.append((x, y, z))
    batch.append(image[x:x+CROP_SIZE[0], y:y+CROP_SIZE[1], z:z+CROP_SIZE[2]])
    if len(batch) >= BATCH_SIZE:
        progress = (batch_cut[-1][0] * image.size(1)/STRIDE[1] + batch_cut[-1][1]) / (image.size(0) * image.size(1)/STRIDE[1])
        print(f"{progress*100:.2f}%")
        result, divisor = run_batch(model, batch, batch_cut, result, divisor)
        batch = []
        batch_cut = []
if len(batch) > 0:
    result, divisor = run_batch(model, batch, batch_cut, result, divisor)

result /= divisor
loss = model.loss_fn(result, mask)
binresult = torch.round(result)
tp = (binresult * mask).sum()
accuracy = (binresult == mask).sum() / binresult.numel()
precision = tp / binresult.sum()
recall = tp / mask.sum()
fscore = 2 * precision * recall / (precision + recall)
print(f"loss: {loss}\naccuracy: {accuracy}\nprecision: {precision}\nrecall: {recall}\nf-score: {fscore}")

with open(f'fullview{idx}.pickle', 'wb') as f:
    pickle.dump([image, mask, result], f)
