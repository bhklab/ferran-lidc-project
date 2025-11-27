
import pylidc as pl

ths = {}
for i in range(1, 500):
    if i == 238:
        continue
    sl = pl.query(pl.Scan).filter(pl.Scan.patient_id == f"LIDC-IDRI-{i:04}").first()
    th = sl.slice_thickness
    ths[th] = ths.get(th, 0) + 1
print(ths)

cst = [int(s.patient_id[-4:]) for s in pl.query(pl.Scan).filter(pl.Scan.slice_thickness == 2.5)]
cst = list(filter(lambda x: x <= 500, cst))
print(cst[:101])
print(cst[101:126])

cst2 = [int(s.patient_id[-4:]) for s in pl.query(pl.Scan).filter(pl.Scan.slice_thickness == 1.25)]
cst2 = list(filter(lambda x: x <= 500, cst2))
print(cst2[:101])
print(cst2[101:126])

print(sorted(cst[:26] + cst2[:26]))
print(sorted(cst[26:26+8] + cst2[26:26+8]))

