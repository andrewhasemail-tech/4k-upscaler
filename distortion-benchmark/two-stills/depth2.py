import torch, numpy as np, cv2, time
from PIL import Image
from transformers import DepthProImageProcessorFast, DepthProForDepthEstimation
torch.set_num_threads(4)
proc = DepthProImageProcessorFast.from_pretrained('apple/DepthPro-hf')
model = DepthProForDepthEstimation.from_pretrained('apple/DepthPro-hf').eval()
for name, path in [('still', '/mnt/project-files/house in the water 4k.png'), ('closeup', '/mnt/project-files/upscale4k/window-closeup/best/window_closeup_4k_v2.png')]:
    t = time.time(); im = Image.open(path).convert('RGB')
    inp = proc(images=im, return_tensors='pt')
    with torch.no_grad(): out = model(**inp)
    post = proc.post_process_depth_estimation(out, target_sizes=[(im.height, im.width)])
    d = post[0]['predicted_depth'].numpy().astype(np.float32)
    np.save(f'depth_{name}.npy', d)
    print(name, 'focal', float(post[0]['focal_length']), 'median', float(np.median(d)), 'sec', round(time.time() - t))
