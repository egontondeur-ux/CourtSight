"""CourtSight v0.3 — offline filter for v0.2 detection CSVs.
No AI inference. Manual pitch ROI, camera-motion compensation and persistent
stationary ball-candidate rejection. Not a verified ball tracker.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np


def select_polygon(frame, title):
    h,w=frame.shape[:2]; s=min(1,1100/w,650/h)
    view=cv2.resize(frame,(round(w*s),round(h*s))); pts=[]
    def click(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN: pts.append((x/view.shape[1],y/view.shape[0]))
    cv2.namedWindow(title); cv2.setMouseCallback(title,click)
    while True:
        canvas=view.copy()
        p=np.array([(round(x*view.shape[1]),round(y*view.shape[0])) for x,y in pts],np.int32)
        if len(p)>1: cv2.polylines(canvas,[p],len(p)>2,(0,255,0),2)
        for q in p: cv2.circle(canvas,tuple(q),4,(0,255,0),-1)
        cv2.putText(canvas,'Click field corners in order. Enter=save, R=reset, Esc=cancel',(8,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),2)
        cv2.imshow(title,canvas); k=cv2.waitKey(25)&255
        if k in (10,13) and len(pts)>=3: break
        if k==ord('r'): pts.clear()
        if k==27: cv2.destroyWindow(title); raise SystemExit('Cancelled.')
    cv2.destroyWindow(title); return pts


def roi_at(keys, i, w, h):
    if i<=keys[0][0]: p=keys[0][1]
    elif i>=keys[-1][0]: p=keys[-1][1]
    else:
        for (a,p0),(b,p1) in zip(keys,keys[1:]):
            if a<=i<=b:
                t=(i-a)/(b-a); p=p0*(1-t)+p1*t; break
    return (p*np.array([w,h])).astype(np.float32)


def box(row): return np.array([float(row[k]) for k in ('x1','y1','x2','y2')])


def center(row):
    x,y,X,Y=box(row); return np.array([(x+X)/2,(y+Y)/2])


def inside(poly, point, margin=0):
    return cv2.pointPolygonTest(poly,tuple(map(float,point)),True)>=-margin


def camera_step(prev,cur,poly,rows,sx,sy):
    # Track texture on the pitch, not moving players or the audience.
    mask=np.zeros(prev.shape,np.uint8)
    # Foreground fencing is not on the pitch plane; restrict motion features
    # to the upper portion of the manually selected ground region.
    cv2.fillPoly(mask,[np.round(poly).astype(np.int32)],255)
    # Use a sloped cut-off based on the upper/lower intersections per column.
    for x in range(mask.shape[1]):
        yy=np.flatnonzero(mask[:,x])
        if len(yy): mask[int(yy[0]+.52*(yy[-1]-yy[0])):,x]=0
    mask=cv2.erode(mask,np.ones((13,13),np.uint8))
    for r in rows:
        if r['class']=='person':
            x,y,X,Y=box(r)*[sx,sy,sx,sy]
            cv2.rectangle(mask,(int(x)-5,int(y)-5),(int(X)+5,int(Y)+5),0,-1)
    p=cv2.goodFeaturesToTrack(prev,700,.008,7,mask=mask)
    if p is None or len(p)<12: return None
    q,st,_=cv2.calcOpticalFlowPyrLK(prev,cur,p,None,winSize=(25,25),maxLevel=3)
    if q is None: return None
    back,st2,_=cv2.calcOpticalFlowPyrLK(cur,prev,q,None,winSize=(25,25),maxLevel=3)
    if back is None: return None
    good=(st.ravel()==1)&(st2.ravel()==1)&(np.linalg.norm(back-p,axis=2).ravel()<1.5)
    if good.sum()<12: return None
    H,inliers=cv2.findHomography(p[good],q[good],cv2.RANSAC,2.0)
    if H is None or inliers is None or inliers.sum()<12 or inliers.mean()<.5 or not np.isfinite(H).all(): return None
    # Reject implausible frame-to-frame transformations.
    h,w=prev.shape; corners=np.float32([[[0,0],[w,0],[w,h],[0,h]]]); moved=cv2.perspectiveTransform(corners,H)
    if not np.isfinite(moved).all() or np.max(np.linalg.norm(moved-corners,axis=2))>w*.15: return None
    return H


def stationary_clusters(points, fps, radius, seconds):
    # points: (row index, frame, stabilized position, camera segment)
    # A persistent spatial cluster is a suspected marking, not proof.
    groups=[]
    for idx,frame,p,segment in points:
        matches=[(np.linalg.norm(p-g['center']),g) for g in groups if g['segment']==segment]
        if matches and min(x[0] for x in matches)<=radius:
            g=min(matches,key=lambda x:x[0])[1]; g['items'].append((idx,frame,p)); g['center']=np.median([v[2] for v in g['items']],axis=0)
        else: groups.append({'center':p.copy(),'items':[(idx,frame,p)],'segment':segment})
    rejected=set(); suspects=[]
    for g in groups:
        frames=sorted({v[1] for v in g['items']})
        if len(frames)>=max(5,int(fps*seconds*.5)) and frames[-1]-frames[0]>=fps*seconds and len(frames)/(frames[-1]-frames[0]+1)>=.35:
            rejected.update(v[0] for v in g['items']); suspects.append(g)
    return rejected,suspects


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--video',default='videos/match.mp4'); ap.add_argument('--detections',default='output_v02/match_detections.csv')
    ap.add_argument('--roi',default='pitch_roi.json',help='Normalized pitch polygon keyframes; created interactively if absent')
    ap.add_argument('--output',default='output_v03'); ap.add_argument('--radius',type=float,default=7.0,help='Stationary cluster radius at 960px width')
    ap.add_argument('--stationary-seconds',type=float,default=1.0); ap.add_argument('--show',action='store_true'); ap.add_argument('--show-rejected',action='store_true')
    a=ap.parse_args()
    if a.radius<=0 or a.stationary_seconds<=0: ap.error('Radius and seconds must be positive.')
    with open(a.detections,newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f); rows=list(reader); fields=reader.fieldnames
    if not rows or not fields or not {'frame','class','x1','y1','x2','y2','confidence','track_id'}.issubset(fields): raise ValueError('Expected v0.2 detection CSV.')
    by_frame=defaultdict(list)
    for j,r in enumerate(rows): by_frame[int(r['frame'])].append((j,r))
    cap=cv2.VideoCapture(a.video); ok,first=cap.read()
    if not ok: raise RuntimeError('Cannot read original video.')
    h,w=first.shape[:2]; fps=cap.get(cv2.CAP_PROP_FPS) or 30; n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    roi_path=Path(a.roi)
    if not roi_path.exists():
        print('Click the visible ground-level field boundary, not the top of the fence. Use the same vertex order in both frames.')
        p=select_polygon(first,'First frame: pitch boundary')
        keys_raw=[{'frame':0,'points':p}]
        if n>1:
            cap.set(cv2.CAP_PROP_POS_FRAMES,n-1); ok,last=cap.read()
            if ok:
                q=select_polygon(last,'Last frame: same corners in same order')
                if len(q)!=len(p): raise ValueError('First and last polygons need the same number of vertices.')
                keys_raw.append({'frame':n-1,'points':q})
        roi_path.parent.mkdir(parents=True,exist_ok=True); roi_path.write_text(json.dumps({'keyframes':keys_raw},indent=2))
    data=json.loads(roi_path.read_text()); keys=sorted([(int(k['frame']),np.array(k['points'],np.float32)) for k in data['keyframes']],key=lambda x:x[0])
    if not keys or len(keys[0][1])<3 or any(p.shape!=keys[0][1].shape or not np.isfinite(p).all() for _,p in keys): raise ValueError('Invalid ROI polygons.')
    cap.set(cv2.CAP_PROP_POS_FRAMES,0)
    sw=960; sh=round(h*sw/w); sx,sy=sw/w,sh/h
    decisions={}; points=[]; prev=None; H=np.eye(3); segment=0; failures=0; i=0
    while True:
        ok,frame=cap.read()
        if not ok: break
        gray=cv2.cvtColor(cv2.resize(frame,(sw,sh),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        if prev is not None:
            step=camera_step(prev,gray,roi_at(keys,i-1,sw,sh),[r for _,r in by_frame[i-1]],sx,sy)
            if step is None:
                # Never assume a failed motion estimate means zero camera motion.
                segment+=1; failures+=1; H=np.eye(3)
            else: H=step@H
        inv=np.linalg.inv(H); poly=roi_at(keys,i,w,h)
        for j,r in by_frame[i]:
            x,y,X,Y=box(r)
            if r['class']=='person':
                decisions[j]='keep' if inside(poly,((x+X)/2,Y),margin=w*.002) else 'outside_pitch'
            elif r['class']=='ball_candidate':
                p=center(r)
                if not inside(poly,p,margin=w*.002): decisions[j]='outside_pitch'
                else:
                    decisions[j]='keep'; q=cv2.perspectiveTransform(np.float32([[p*[sx,sy]]]),inv)[0,0]
                    if np.isfinite(q).all(): points.append((j,i,q,segment))
            else: decisions[j]='keep'
        prev=gray; i+=1
        if i%50==0: print(f'Analysed {i} frames',flush=True)
    cap.release()
    if any(int(r['frame'])>=i for r in rows): raise ValueError('CSV does not match video length.')
    rejected,clusters=stationary_clusters(points,fps,a.radius,a.stationary_seconds)
    for j in rejected: decisions[j]='stationary_candidate'
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    dest=out/(Path(a.video).stem+'_filtered.mp4'); csv_out=out/(Path(a.video).stem+'_detections.csv'); audit=out/(Path(a.video).stem+'_audit.csv')
    if dest.resolve()==Path(a.video).resolve() or csv_out.resolve()==Path(a.detections).resolve(): raise ValueError('Output would overwrite input.')
    with csv_out.open('w',newline='',encoding='utf-8') as f, audit.open('w',newline='',encoding='utf-8') as g:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); aw=csv.DictWriter(g,fieldnames=fields+['filter_status']); aw.writeheader()
        for j,r in enumerate(rows):
            status=decisions.get(j,'unprocessed'); aw.writerow(dict(r,filter_status=status))
            if status=='keep': writer.writerow(r)
    cap=cv2.VideoCapture(a.video); ow=min(1920,w)//2*2; oh=round(h*ow/w)//2*2; scale=np.array([ow/w,oh/h,ow/w,oh/h]); writer=cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*'mp4v'),fps,(ow,oh))
    if not writer.isOpened(): cap.release(); raise RuntimeError('Cannot create video.')
    try:
        for k in range(i):
            ok,frame=cap.read()
            if not ok: break
            view=cv2.resize(frame,(ow,oh),interpolation=cv2.INTER_AREA); poly=roi_at(keys,k,ow,oh)
            cv2.polylines(view,[np.round(poly).astype(np.int32)],True,(0,220,0),2)
            for j,r in by_frame[k]:
                status=decisions[j]; ball=r['class']=='ball_candidate'
                if status!='keep' and not a.show_rejected: continue
                color=(0,230,255) if ball else (255,160,50)
                label=f"Ball? {float(r['confidence']):.2f}" if ball else f"On pitch {r['track_id']}"
                if status!='keep': color=(80,80,240); label=status
                x,y,X,Y=np.round(box(r)*scale).astype(int); cv2.rectangle(view,(x,y),(X,Y),color,2); cv2.putText(view,label,(x,max(18,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
            writer.write(view)
            if a.show:
                cv2.imshow('CourtSight v0.3',view)
                if cv2.waitKey(1)&255==ord('q'): break
    finally:
        cap.release(); writer.release()
        if a.show: cv2.destroyAllWindows()
    for cls in ('person','ball_candidate'):
        subset=[j for j,r in enumerate(rows) if r['class']==cls]; print(cls, 'kept',sum(decisions[j]=='keep' for j in subset),'of',len(subset))
    print('Stationary clusters:',len(clusters),'| Camera motion failures:',failures,'of',max(0,i-1))
    print('Remaining ball-candidate frames:',len({int(r['frame']) for j,r in enumerate(rows) if r['class']=='ball_candidate' and decisions[j]=='keep'}),'of',i)
    print('Output:',dest,'\nAudit:',audit,'\nCandidates are not verified ball positions.')

if __name__=='__main__': main()
