#!/usr/bin/env python3
"""Side-by-side sheet: original frame | render from tracked camera | difference.
  python compare.py DIR out.jpg"""
import sys
from pathlib import Path

import cv2
import numpy as np

d = Path(sys.argv[1])
rows = []
for tr in sorted((d / "roundtrip").glob("track_*.png")):
    f = int(tr.stem.split("_")[1])
    orig = cv2.imread(str(d / "frames" / f"f_{f:04d}.png"))
    trk = cv2.imread(str(tr))
    diff = cv2.absdiff(orig, trk)
    diff = cv2.applyColorMap(cv2.convertScaleAbs(cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY), alpha=3),
                             cv2.COLORMAP_INFERNO)
    row = np.hstack([orig, trk, diff])
    for i, t in enumerate((f"original clip, frame {f}", "render from tracked camera",
                           "difference (bright = mismatch)")):
        cv2.putText(row, t, (12 + i * orig.shape[1], 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(row, t, (12 + i * orig.shape[1], 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2, cv2.LINE_AA)
    rows.append(row)
sheet = np.vstack(rows)
cv2.imwrite(sys.argv[2], sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
