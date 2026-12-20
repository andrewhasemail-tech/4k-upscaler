# Usage: python nb_chain.py GUIDE_PNG OUTLINE_PNG TAG   -> one Nano Banana Pro edit (2K, $0.15), saved as chain_<TAG>_try<n>.png
# Shares spend_log.json with nb_run.py; refuses past 20 images ($3.00 total).
import os, sys, json, time, urllib.request, pathlib
import fal_client
HERE=pathlib.Path(__file__).parent; BED=pathlib.Path(r'C:\Users\andre\Desktop\bedroom3d\bed')
os.environ['FAL_KEY']=pathlib.Path(r'C:\Users\andre\Desktop\fal_key.txt').read_text().strip()
LOG=HERE/'spend_log.json'; log=json.loads(LOG.read_text()) if LOG.exists() else []
if len(log)>=20: sys.exit('BUDGET REACHED')
guide,outline,tag=sys.argv[1],sys.argv[2],sys.argv[3]
PROMPT=("Image 1 is a frame from a camera move through a bedroom. Most of the bed in image 1 is ALREADY a correct photograph "
 "(the linen duvet and the waffle-knit throw) projected from an earlier frame. Keep every fold, every wrinkle and the exact position "
 "and shape of the throw exactly as they are in image 1: do not move, redraw, re-drape or re-style the throw or the duvet. "
 "Only repair the parts of the bed that look smooth, smeared, stretched or untextured (mainly near the right edge and the pillows) "
 "so they match the same real linen and knit, using images 3 and 4 as the reference for the bedding. "
 "Image 2 is a mask: the bed fills exactly the white area, no bigger, no smaller, not moved. There is exactly ONE bed; add no other "
 "bed, headboard or furniture. Do not change walls, floor, rug, desk, lamp, windows or framing. Same camera, same lens, same framing, no crop, no zoom.")
urls=[fal_client.upload_file(str(HERE/guide)),fal_client.upload_file(str(HERE/outline)),
      fal_client.upload_file(str(BED/'bed_front.png')),fal_client.upload_file(str(BED/'bed_left.png'))]
r=fal_client.subscribe('fal-ai/nano-banana-pro/edit',arguments={'prompt':PROMPT,'image_urls':urls,'resolution':'2K','aspect_ratio':'16:9','num_images':1,'output_format':'png'})
url=r['images'][0]['url']; n=sum(1 for e in log if e.get('angle')==f'chain_{tag}')+1
out=HERE/f'chain_{tag}_try{n}.png'; urllib.request.urlretrieve(url,out)
log.append({'angle':f'chain_{tag}','try':n,'file':out.name,'url':url,'cost':0.15,'time':time.time()}); LOG.write_text(json.dumps(log,indent=1))
print('saved',out.name,url,'total spent $%.2f'%(0.15*len(log)))
