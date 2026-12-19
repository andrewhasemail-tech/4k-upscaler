import cv2, mediapipe as mp, math, sys
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
hl=vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=__import__("os").environ.get("HAND_MODEL","hand.task")),num_hands=2,min_hand_detection_confidence=0.3))
po=vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=__import__("os").environ.get("POSE_MODEL","pose_heavy.task"))))
for f in sys.argv[1:]:
    img=cv2.imread(f); h,w=img.shape[:2]; m=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(img,cv2.COLOR_BGR2RGB).copy())
    r=hl.detect(m); p=po.detect(m)
    L=p.pose_landmarks[0]; P=lambda i:(L[i].x*w,L[i].y*h)
    em=math.dist(((P(2)[0]+P(5)[0])/2,(P(2)[1]+P(5)[1])/2),((P(9)[0]+P(10)[0])/2,(P(9)[1]+P(10)[1])/2))
    ipd=math.dist(P(2),P(5))
    for hd in r.hand_landmarks:
        q=lambda i:(hd[i].x*w,hd[i].y*h)
        ln=sum(math.dist(q(a),q(b)) for a,b in [(0,9),(9,10),(10,11),(11,12)])
        palm=math.dist(q(5),q(17))
        print(f.split('/')[-1], "hand/eye_mouth %.3f  hand/ipd %.3f palmwidth/hand %.3f"%(ln/em, ln/ipd, palm/ln))
