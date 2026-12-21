import sys, cv2, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import viz as V, measure as M
def fitw(im, w): return cv2.resize(im, (w, int(im.shape[0] * w / im.shape[1])), interpolation=cv2.INTER_AREA)
def fith(im, h): return cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h), interpolation=cv2.INTER_AREA)
W = 1440
# 1. lines
r = V.label(fitw(cv2.imread('viz/real_19120224_bend.jpg'), W), 'REAL drone shot of a house: straight edges stay straight', 'Line bend 0.32 px (typical real footage 0.25-0.58)')
a = fith(cv2.imread('viz/ours_house_pushin_bend.jpg'), 1280); b = fith(cv2.imread('viz/ours_house_orbit_bend.jpg'), 1280)
o = V.label(np.hstack([a, b])[:, :W] if a.shape[1] + b.shape[1] >= W else cv2.copyMakeBorder(np.hstack([a, b]), 0, 0, 0, W - a.shape[1] - b.shape[1], cv2.BORDER_CONSTANT), 'OURS: house push-in (left) and orbit (right)', 'Line bend 0.78-0.88 px, about 2.5x real')
key = np.full((70, W, 3), 25, np.uint8)
cv2.putText(key, 'Coloured line = a straight edge followed for half a second, sideways wobble drawn 15x larger.', (12, 28), 0, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
cv2.putText(key, 'Green: stays straight   Amber: bends a little   Red: bends more than 1.5 px', (12, 56), 0, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
cv2.imwrite('viz/1_lines_real_vs_ours.jpg', np.vstack([r, o, key]), [cv2.IMWRITE_JPEG_QUALITY, 85])
# 2. shape
r = V.label(fitw(cv2.imread('viz/real_19120224_shape.jpg'), W), 'REAL: every point moves like one solid 3D world', '3D wobble 0.12 px (typical real 0.13-0.39)')
s = V.label(fitw(cv2.imread('viz/seedance_kitchen_shape.jpg'), W), 'SEEDANCE kitchen: more points drift off', '3D wobble 0.35 px, top of the real range (the zoom clip: 0.58)')
key = np.full((44, W, 3), 25, np.uint8)
cv2.putText(key, 'Green: fits one rigid scene within 0.5 px   Amber: 0.5-1.5 px off   Red: more than 1.5 px off', (12, 28), 0, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
cv2.imwrite('viz/3_shape_real_vs_seedance.jpg', np.vstack([r, s, key]), [cv2.IMWRITE_JPEG_QUALITY, 85])
# 3. detail crops: same 1:1 4K window at start and end of a forward move
def crop_at(path, t, cx=0.5, cy=0.45, sz=420):
    cap = cv2.VideoCapture(path); fps = cap.get(5); n = cap.get(7)
    cap.set(1, min(int(t * fps), n - 1)); ok, f = cap.read(); f = M.to4k(f)
    H, Wd = f.shape[:2]; x = int(cx * Wd - sz / 2); y = int(cy * H - sz / 2)
    return f[y:y + sz, x:x + sz]
P = '/mnt/project-files/upscale4k/house-3d/house_pushin_4k.mp4'
R = '/home/user/dl/pexels/7578552.mp4'
pad = lambda im: cv2.copyMakeBorder(cv2.resize(im, (W // 2 - 6, W // 2 - 6), interpolation=cv2.INTER_NEAREST), 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(25, 25, 25))
row1 = V.label(np.hstack([pad(crop_at(R, 1.0)), pad(crop_at(R, 6.5))]), 'REAL walk-in: start (left) and 5 s later (right)', 'Same 4K pixel size. New detail appears as the camera gets closer: 96% kept')
row2 = V.label(np.hstack([pad(crop_at(P, 0.0)), pad(crop_at(P, 2.95))]), 'OUR house push-in: start (left) and end (right)', 'Same 4K pixel size. The still is stretched, so detail falls to 29%')
cv2.imwrite('viz/2_detail_real_vs_ours.jpg', np.vstack([row1, row2]), [cv2.IMWRITE_JPEG_QUALITY, 88])
print('ok')
