
import pylidc as pl

ths = {}
for i in range(1, 201):
    sl = pl.query(pl.Scan).filter(pl.Scan.patient_id == f"LIDC-IDRI-{i:04}").first()
    th = sl.slice_thickness
    ths[th] = ths.get(th, 0) + 1
print(ths)

cst = [int(s.patient_id[-4:]) for s in pl.query(pl.Scan).filter(pl.Scan.slice_thickness == 2.5)]
cst = list(filter(lambda x: x <= 230, cst))
print(cst[:51])
print(cst[51:67])

cst2 = [int(s.patient_id[-4:]) for s in pl.query(pl.Scan).filter(pl.Scan.slice_thickness == 1.25)]
cst2 = list(filter(lambda x: x <= 230, cst2))
print(cst2[:51])
print(cst2[51:67])

print(sorted(cst[:26] + cst2[:26]))
print(sorted(cst[26:26+8] + cst2[26:26+8]))

