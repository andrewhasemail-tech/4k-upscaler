"""Cut objects out of a photo with SAM from boxes. usage: sam_masks.py photo.jpg '{"name":[x0,y0,x1,y1],...}' out_dir
Union of SAM's candidate masks inside the box, holes filled, small gaps closed."""
import sys, json, numpy as np, torch
from PIL import Image
from scipy import ndimage as ndi
from transformers import SamModel, SamProcessor
img=Image.open(sys.argv[1]).convert('RGB'); boxes=json.loads(sys.argv[2]); out=sys.argv[3]
m=SamModel.from_pretrained('facebook/sam-vit-large').eval(); p=SamProcessor.from_pretrained('facebook/sam-vit-large')
for name,b in boxes.items():
    inp=p(img, input_boxes=[[b]], return_tensors='pt')
    with torch.no_grad(): o=m(**inp, multimask_output=True)
    masks=p.image_processor.post_process_masks(o.pred_masks, inp['original_sizes'], inp['reshaped_input_sizes'])[0][0].numpy()
    s=o.iou_scores[0,0].numpy()
    u=np.logical_or.reduce([masks[k] for k in range(len(s)) if s[k]>=s.max()-0.08])
    box=np.zeros_like(u); box[b[1]:b[3],b[0]:b[2]]=True; u&=box
    r=max(2,int(0.006*max(img.size)))
    u=ndi.binary_closing(u,iterations=r); u=ndi.binary_fill_holes(u); u=ndi.binary_opening(u,iterations=2)
    Image.fromarray((u*255).astype(np.uint8)).save(f'{out}/{name}.png'); print(name, s.round(3), u.mean().round(4))
