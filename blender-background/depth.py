"""DepthPro metric depth for chosen frames -> depth_XXXX.npy (HxW metres, at source res)."""
import sys, numpy as np, torch
from PIL import Image
from transformers import DepthProForDepthEstimation, DepthProImageProcessorFast
torch.set_num_threads(4)
src, out = sys.argv[1], sys.argv[2]; frames = [int(x) for x in sys.argv[3].split(",")]
proc = DepthProImageProcessorFast.from_pretrained("apple/DepthPro-hf")
model = DepthProForDepthEstimation.from_pretrained("apple/DepthPro-hf", use_fov_model=True).eval()
for f in frames:
    im = Image.open(f"{src}/f{f:04d}.png").convert("RGB"); w, h = im.size
    inp = proc(images=im, return_tensors="pt")
    with torch.no_grad(): o = model(**inp)
    p = proc.post_process_depth_estimation(o, target_sizes=[(h, w)])[0]
    d = p["predicted_depth"].cpu().numpy().astype(np.float32)
    np.save(f"{out}/depth_{f:04d}.npy", d); print(f, d.min(), np.median(d), d.max(), "focal", float(p["focal_length"]), flush=True)
