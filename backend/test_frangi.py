import numpy as np
from segmentation import VesselSegmentor

vs = VesselSegmentor()
prep = vs.preprocessor.preprocess_for_vessel_segmentation(
    open('../frontend/ocuscan-app/public/samples/sample_dr_left.png', 'rb').read()
)
pm = vs._predict_frangi(prep['processed']) * prep['fov_mask']
fov = prep['fov_mask'] > 0

print("Frangi max:", pm.max())
print("Mean in FOV:", pm[fov].mean())
print("90th percentile:", np.percentile(pm[fov], 90))
print("95th percentile:", np.percentile(pm[fov], 95))

for th in [0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.5]:
    mask = (pm > th).astype(np.uint8)
    clean = vs._post_process(mask, min_size=30)
    density = clean.sum() / fov.sum()
    print(f"Thresh {th:4.2f}: pixels={clean.sum():6d}, density={density*100:5.2f}%")
