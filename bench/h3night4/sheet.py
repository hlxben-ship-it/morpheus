"""Frame rows of several clips under each other: python sheet.py out.jpg clip.mp4 ..."""
import sys, cv2, numpy as np
rows=[]
for p in sys.argv[2:]:
    c=cv2.VideoCapture(p); n=int(c.get(7)); r=[]
    for i in np.linspace(3,n-4,8).astype(int):
        c.set(1,int(i)); ok,f=c.read(); r.append(cv2.resize(f,(300,int(f.shape[0]*300/f.shape[1])),interpolation=cv2.INTER_AREA))
    rows.append(np.hstack(r))
cv2.imwrite(sys.argv[1],np.vstack(rows),[1,88])
