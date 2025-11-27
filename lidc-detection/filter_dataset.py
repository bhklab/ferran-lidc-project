from configparser import ConfigParser
import nrrd
import os
import pickle

config = ConfigParser()
config.read('config.ini')
masks_path = config.get('data', 'masks_dir')
lst = []
for i in range(1,101):
    mask_name = os.path.join(masks_path, f"LIDC-IDRI-{i:04}.nrrd")
    thickness = nrrd.read(mask_name)[1]['slice_thickness']
    if i % 10 == 0:
        print(i)
    if thickness == "1.25":
        lst.append(i)
with open(config.get('data', 'index'), 'wb') as f:
    pickle.dump(lst, f)
