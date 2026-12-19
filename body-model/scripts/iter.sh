#!/bin/bash
# usage: iter.sh name '{json cfg}'
cd "$(dirname "$0")"; n=$1; echo "$2" | python3 -c "import json,sys;c=json.load(sys.stdin);c['out']='$n';json.dump(c,open('$n.json','w'))"
${BPY:-python} build.py -- $n.json 2>&1 | grep -E "^MEAS|Error|Trace"
SAMPLES=10 DIST=3.4 AIMZ=1.2 RW=700 RH=1500 VIEWS='{"front":0,"threequarter":35,"side":80}' ${BPY:-python} render.py -- $n.blend u_$n 2>&1 | grep -E "Error|Trace"
${MPPY:-python} mpmeasure.py u_${n}_front.png:front u_${n}_threequarter.png:threequarter u_${n}_side.png:side 2>/dev/null | python3 -c "
import json,sys;d=json.load(sys.stdin)
for k,v in d.items(): print(k,{a:b for a,b in v.items() if a!='vis'})"
