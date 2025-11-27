import nrrd
import os
from configparser import ConfigParser
import numpy as np

images_path = "/cluster/projects/radiomics/Temp/sejin/LIDC_IDRI_save/images"
masks_path = "/cluster/projects/radiomics/Temp/sejin/LIDC_IDRI_save/masks"


st = []
ps = []
for img_idx in range(1, 600):
    try:
        if img_idx in [238, 585]:
            continue
        fname = f"LIDC-IDRI-{img_idx:04}"
        mask_name = os.path.join(masks_path, fname+".nrrd")
        mask, mdata = nrrd.read(mask_name)
        st.append(float(mdata['slice_thickness']))
        ps.append(float(mdata['pixel_spacing']))
        print(img_idx)
    except Exception:
        print(f'E {img_idx}')
        continue

print(len(st))
print(sum(st)/len(st))
print(min(st))
print(max(st))
print(sum(ps)/len(ps))
print(min(ps))
print(max(ps))
