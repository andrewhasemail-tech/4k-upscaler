"""python compare.py RENDER_DIR SRC_DIR MASK_DIR OUT_PREFIX  -> per-frame alignment metrics (outside people)."""
import sys, glob, os, json, cv2, numpy as np
rd, sd, md, outp = sys.argv[1:5]
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
rows = []
for rp in sorted(glob.glob(f"{rd}/r*.png")):
    fr = int(os.path.basename(rp)[1:5]); r = cv2.imread(rp); s = cv2.imread(f"{sd}/f{fr:04d}.png")
    if r.shape != s.shape: r = cv2.resize(r, (s.shape[1], s.shape[0]), interpolation=cv2.INTER_AREA)
    m = cv2.dilate(cv2.imread(f"{md}/m{fr:04d}.png", 0), np.ones((31, 31), np.uint8)) == 0
    valid = m & (r.sum(2) > 0)  # also ignore empty (black) background
    mse = ((r.astype(float) - s) ** 2).mean(2)[valid].mean(); psnr = 10 * np.log10(255 ** 2 / mse)
    fl = dis.calc(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), None)
    mag = np.linalg.norm(fl, axis=2)[valid]
    rows.append(dict(frame=fr, psnr=round(psnr, 2), shift_px_median=round(float(np.median(mag)), 2),
                     shift_px_p90=round(float(np.percentile(mag, 90)), 2), coverage=round(float(valid.mean() / m.mean()), 4)))
    print(rows[-1], flush=True)
json.dump(rows, open(outp + "_metrics.json", "w"), indent=1)
