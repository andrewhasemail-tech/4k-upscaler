#!/bin/bash
# usage: fbiter.sh name params.json  -> build, render 5 views, measure vs photos
cd "$(dirname "$0")"; n=$1
python3 -c "import json;c=json.load(open('$2'));c['out']='$n';json.dump(c,open('$n.json','w'))"
${BPY:-python} build.py -- $n.json 2>&1 | grep -E "^MEAS|Trace"
${BPY:-python} render_fb.py -- $n.blend fb_$n 2>&1 | grep -E "Trace|Error"
${MPPY:-python} fbmeasure.py fb_${n}_front.png:front fb_${n}_front_arms_out.png:front fb_${n}_threequarter.png:threequarter fb_${n}_profile.png:profile fb_${n}_back.png:back 2>/dev/null > model_$n.json
python3 compare.py ${PHOTO:-../maria/checks/fullbody_photo_measurements.json} model_$n.json
