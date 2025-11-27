
import nrrd
import os
import pickle
import sys
import torch
import gc
from model import Model
import itertools
import pylidc

IMAGES_PATH = "/cluster/projects/radiomics/Temp/ferran/datasets/images-std2"
MASKS_PATH = "/cluster/projects/radiomics/Temp/ferran/datasets/masks-std2"
MODEL_PATH = "trained.ckpt"
CROP_SIZE = (64, 64, 64)
STRIDE = (2, 2, 2)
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
        result[x:x+CROP_SIZE[0], y:y+CROP_SIZE[1], z:z+CROP_SIZE[2]] += cut_res
        divisor[x:x+CROP_SIZE[0], y:y+CROP_SIZE[1], z:z+CROP_SIZE[2]] += 1
    return result, divisor

def get_bboxes(idx, im):
    scan = pylidc.query(pylidc.Scan).filter(pylidc.Scan.patient_id == f'LIDC-IDRI-{idx:04}').first()
    # nods = scan.cluster_annotations()
    nods = scan.annotations
    bboxes = []
    for nd in nods:
        bbox = nd.bbox() # _, bbox, _ = pylidc.utils.consensus(nods[nod_idx], clevel=0.5)
        bbox = [x.start for x in bbox] + [x.stop for x in bbox]
        for i in [0,1,3,4]:
            bbox[i] *= scan.pixel_spacing
            bbox[i] = int(bbox[i])
        for i in [2,5]:
            bbox[i] *= scan.slice_spacing
            bbox[i] = int(bbox[i])
        bboxes.append(bbox)
    return bboxes

def calculate_measurements(model, result, mask):
    loss = model.loss_fn(result, mask)
    binresult = torch.round(result)
    dice = 2 * (binresult * mask).sum() / (binresult.sum() + mask.sum())
    tp = (binresult * mask).sum()
    accuracy = (binresult == mask).sum() / binresult.numel()
    precision = tp / binresult.sum()
    recall = tp / mask.sum()
    fscore = 2 * precision * recall / (precision + recall)
    print(f"loss: {loss}\ndice: {dice}\naccuracy: {accuracy}\nprecision: {precision}\nrecall: {recall}\nf-score: {fscore}")



torch.autograd.set_grad_enabled(False)
model = Model.load_from_checkpoint(MODEL_PATH, map_location=DEVICE)
model.cuda(0)
model.eval()

#for idx in range(int(sys.argv[1]), int(sys.argv[2])):
#for idx in [772, 796, 807, 860, 875, 884]:
for idx in [911, 923, 968, 706, 708, 712, 713, 717, 740]:
    print(f"IDX {idx}")
    image, mask = load_image(idx)
    print(image.size())

    bboxes = get_bboxes(idx, image)
    print(bboxes)
    print(len(bboxes))

    for box_idx, box in enumerate(bboxes):
        print(box)
        center = [(box[i] + box[i+3])//2 for i in range(3)]
        nbox = [center[i] - CROP_SIZE[i]//2 - 1 for i in range(3)] + [center[i] + CROP_SIZE[i]//2 + 1 for i in range(3)]
        nbox[0:3] = [max(0,x) for x in nbox[0:3]]
        nbox[3:6] = [min(image.size(i),x) for i,x in enumerate(nbox[3:6])]
        cim = image[nbox[0]:nbox[3], nbox[1]:nbox[4], nbox[2]:nbox[5]]
        cmk = mask[nbox[0]:nbox[3], nbox[1]:nbox[4], nbox[2]:nbox[5]]
        if cmk.sum() == 0:
            continue
        result = torch.zeros(cim.size(), device=DEVICE)
        divisor = torch.zeros(cim.size(), device=DEVICE)
        batch = []
        batch_cut = []
        print(nbox)
        for cut in itertools.product(*[range(0, cim.size(i) - CROP_SIZE[i] - 1, STRIDE[i]) for i in range(3)]):
            batch_cut.append(cut)
            batch.append(cim[cut[0]:cut[0]+CROP_SIZE[0], cut[1]:cut[1]+CROP_SIZE[1], cut[2]:cut[2]+CROP_SIZE[2]])
            if len(batch) >= BATCH_SIZE:
                progress = (batch_cut[-1][0] * image.size(1)/STRIDE[1] + batch_cut[-1][1]) / (image.size(0) * image.size(1)/STRIDE[1])
                print(f"{((box_idx+progress)/len(bboxes))*100:.2f}%")
                result, divisor = run_batch(model, batch, batch_cut, result, divisor)
                batch = []
                batch_cut = []
        if len(batch) > 0:
            result, divisor = run_batch(model, batch, batch_cut, result, divisor)
        divisor = torch.clip(divisor, min=1)
        print(divisor.max())
        result /= divisor
        calculate_measurements(model, result, cmk)
        with open(f'im{idx}no{box_idx}.pickle', 'wb') as f:
            pickle.dump([cim.cpu(), cmk.cpu(), result.cpu()], f)

exit(0)

relevant = []
for begin, end in sorted([[b[2], b[5]] for b in bboxes]):
    if relevant and relevant[-1][1] >= begin - 1:
        relevant[-1][1] = max(relevant[-1][1], end)
    else:
        relevant.append([begin, end])
print(relevant)

for box_idx, r in enumerate(relevant):
    b = [0 for _ in range(6)]
    b[0] = b[1] = 0
    b[3] = b[4] = image.size(0) - CROP_SIZE[0] + STRIDE[0]
    b[2], b[5] = r[0], r[1]
    for cut in itertools.product(*[range(b[i], b[i+3], STRIDE[i]) for i in range(3)]):
        x, y, z = [min(x, image.size(i) - CROP_SIZE[i] - 1) for i, x in enumerate(cut)]
        batch_cut.append((x, y, z))
        batch.append(image[x:x+CROP_SIZE[0], y:y+CROP_SIZE[1], z:z+CROP_SIZE[2]])
        if len(batch) >= BATCH_SIZE:
            progress = (batch_cut[-1][0] * image.size(1)/STRIDE[1] + batch_cut[-1][1]) / (image.size(0) * image.size(1)/STRIDE[1])
            print(f"{((box_idx+progress)/len(relevant))*100:.2f}%")
            result, divisor = run_batch(model, batch, batch_cut, result, divisor)
            batch = []
            batch_cut = []
if len(batch) > 0:
    result, divisor = run_batch(model, batch, batch_cut, result, divisor)


divisor = torch.clip(divisor, min=1)
print(divisor.max())
result /= divisor

rel = []
for begin, end in relevant:
    rel.extend(range(begin, end+1))

image = image[:, :, rel]
mask = mask[:, :, rel]
result = result[:, :, rel]

print(result.sum())


# with open(f'focused{idx}.pickle', 'wb') as f:
#     pickle.dump([image.cpu(), mask.cpu(), result.cpu()], f)

