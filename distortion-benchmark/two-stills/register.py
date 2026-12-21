import cv2, numpy as np
house=cv2.imread('/mnt/project-files/house in the water 4k.png')
cu=cv2.imread('/mnt/project-files/upscale4k/window-closeup/best/window_closeup_4k_v2.png')
x0,y0,x1,y1=1700,1300,3200,2900
reg=house[y0:y1,x0:x1]
sift=cv2.SIFT_create(20000)
g=lambda im: cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
# match close-up at reduced scale to roughly match
s=0.35
cus=cv2.resize(cu,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
k1,d1=sift.detectAndCompute(g(cus),None); k2,d2=sift.detectAndCompute(g(reg),None)
m=cv2.BFMatcher().knnMatch(d1,d2,k=2)
good=[a for a,b in m if a.distance<0.8*b.distance]
p1=np.float32([k1[a.queryIdx].pt for a in good])/s; p2=np.float32([k2[a.trainIdx].pt for a in good])+[x0,y0]
H,inl=cv2.findHomography(p1,p2,cv2.RANSAC,6.0)
print(len(good), inl.sum()); print(H)
np.save('H_closeup_to_still.npy',H)
c=np.float32([[0,0],[3840,0],[3840,2164],[0,2164]]).reshape(-1,1,2)
print(cv2.perspectiveTransform(c,H).reshape(-1,2))
