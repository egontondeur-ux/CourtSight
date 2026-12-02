"""CourtSight v0.4: automatic, conservative pitch and stationary-candidate filters.
Offline analysis. No clip-specific polygons or trained pitch segmentation.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import time
import cv2
import numpy as np


def box(row):
    return np.array([float(row[k]) for k in ('x1', 'y1', 'x2', 'y2')], dtype=float)


def is_ball(row):
    return row['class'].strip().lower() in {'ball_candidate', 'ball', 'football', 'sports ball', 'soccer ball'}


def is_person(row):
    return row['class'].strip().lower() in {'person', 'player', 'goalkeeper', 'referee'}


def pitch_mask(image):
    """Largest plausible grass region. Return None if evidence is weak.
    Green surroundings can merge with the field; this is NOT line segmentation.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (20, 20, 25), (95, 255, 255))
    h, w = green.shape
    k = max(3, int(min(h, w) * .035) | 1)
    closed = cv2.morphologyEx(green, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour) / (h * w)
    if area < .12:
        return None
    mask = np.zeros_like(green)
    cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
    green_fraction = cv2.countNonZero(cv2.bitwise_and(green, mask)) / max(1, cv2.countNonZero(mask))
    if green_fraction < .55:
        return None
    return mask


def motion_step(prev, cur, mask, rows, sx, sy):
    """Estimate camera motion on grass/field texture, excluding people.
    Return None on unreliable estimates, never silently assume no motion.
    """
    if mask is None:
        return None
    mask = mask.copy()
    # Prefer the interior farther from the near-camera foreground. Fences and
    # other foreground texture can otherwise dominate motion estimation.
    for x in range(mask.shape[1]):
        yy = np.flatnonzero(mask[:,x])
        if len(yy): mask[int(yy[0]+.60*(yy[-1]-yy[0])):,x] = 0
    mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
    for _, row in rows:
        if is_person(row):
            x, y, X, Y = np.round(box(row) * [sx, sy, sx, sy]).astype(int)
            cv2.rectangle(mask, (x-4, y-4), (X+4, Y+4), 0, -1)
    p = cv2.goodFeaturesToTrack(prev, 450, .008, 6, mask=mask)
    if p is None or len(p) < 12:
        return None
    q, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p, None, winSize=(25, 25), maxLevel=3)
    if q is None or st is None:
        return None
    back, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, q, None, winSize=(25, 25), maxLevel=3)
    if back is None or st2 is None:
        return None
    good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(back-p, axis=2).ravel() < 1.5)
    if good.sum() < 12:
        return None
    src, dst = p[good].reshape(-1, 2), q[good].reshape(-1, 2)
    H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
    if H is None or inliers is None or inliers.sum() < 12 or inliers.mean() < .6 or not np.isfinite(H).all():
        return None
    h, w = prev.shape
    accepted = src[inliers.ravel().astype(bool)]
    if np.ptp(accepted[:, 0]) < w*.12 or np.ptp(accepted[:, 1]) < h*.06:
        return None
    corners = np.float32([[[0,0],[w,0],[w,h],[0,h]]])
    moved = cv2.perspectiveTransform(corners, H)
    if not np.isfinite(moved).all() or abs(np.linalg.det(H)) < 1e-8 or np.max(np.linalg.norm(moved-corners, axis=2)) > max(w,h)*.15:
        return None
    return H


def stationary_clusters(points, fps, radius, seconds):
    """Find persistent nearly static candidates in each reliable camera segment.
    Fixed thresholds across all clips. A stationary real ball can also be flagged.
    """
    groups = defaultdict(list)
    finished = []
    max_gap = max(2, round(fps*.5))
    for idx, frame, p, segment in points:
        candidates = groups[segment]
        active = [g for g in candidates if frame-g['last'] <= max_gap]
        finished.extend(g for g in candidates if frame-g['last'] > max_gap)
        candidates[:] = active
        matches = [(float(np.linalg.norm(p-g['center'])), g) for g in active if g['last'] != frame]
        if matches and min(d for d, _ in matches) <= radius:
            g = min(matches, key=lambda x:x[0])[1]
            g['items'].append((idx, frame, p)); g['last'] = frame
            # Fixed initial anchor prevents slowly moving balls from drifting into a static cluster.
        else:
            candidates.append({'center': p.copy(), 'last': frame, 'items': [(idx,frame,p)]})
    rejected = set()
    count = 0
    for g in finished + [g for group in groups.values() for g in group]:
        frames = [v[1] for v in g['items']]
        span = frames[-1]-frames[0]+1
        if len(frames) >= max(5, math.ceil(fps*seconds*.6)) and span >= fps*seconds and len(frames)/span >= .6:
            rejected.update(v[0] for v in g['items']); count += 1
    return rejected, count


def analyse(video, detections, output, radius=7., stationary_seconds=1., show_rejected=False, keep_stationary=False):
    start = time.perf_counter()
    video, detections, output = Path(video), Path(detections), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with detections.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f); rows = list(reader); fields = reader.fieldnames
    required = {'frame','class','track_id','confidence','x1','y1','x2','y2'}
    if not fields or not required.issubset(fields):
        raise ValueError('Expected v0.2 detection CSV header.')
    by_frame = defaultdict(list)
    for j,r in enumerate(rows):
        if int(r['frame']) < 0 or not np.isfinite(box(r)).all():
            raise ValueError('Invalid detection coordinates/frame.')
        by_frame[int(r['frame'])].append((j,r))
    cap = cv2.VideoCapture(str(video))
    decisions, points, masks = {}, [], []
    i = valid_masks = failures = segment = 0
    prev = prev_mask = None
    H = np.eye(3)
    try:
        if not cap.isOpened(): raise RuntimeError(f'Cannot open {video}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0: fps = 25.
        while True:
            ok, frame = cap.read()
            if not ok: break
            if i == 0:
                h,w = frame.shape[:2]; s = min(1.,960/max(h,w))
                sw,sh = max(2,round(w*s)),max(2,round(h*s)); sx,sy = sw/w,sh/h
            elif frame.shape[:2] != (h,w):
                raise RuntimeError('Video dimensions changed during decoding.')
            small = cv2.resize(frame,(sw,sh),interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
            mask = pitch_mask(small)
            if mask is not None: valid_masks += 1
            if prev is not None:
                step = motion_step(prev,gray,prev_mask,by_frame.get(i-1,[]),sx,sy) if mask is not None else None
                if step is None:
                    segment += 1; failures += 1; H = np.eye(3)
                else:
                    H = step @ H
            inv = np.linalg.inv(H)
            # Store only compact contours, not all full-resolution masks.
            if mask is not None:
                contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                poly = cv2.approxPolyDP(max(contours,key=cv2.contourArea), 2., True)
                masks.append(poly)
                distance = cv2.distanceTransform(cv2.bitwise_not(mask),cv2.DIST_L2,5)
            else:
                masks.append(None); distance = None
            for j,r in by_frame.get(i,[]):
                x,y,X,Y = box(r)
                ball = is_ball(r)
                if not ball and not is_person(r):
                    decisions[j] = 'keep'; continue
                p = np.array([(x+X)/2*sx, ((y+Y)/2 if ball else Y)*sy])
                px,py = np.clip(np.round(p).astype(int),[0,0],[sw-1,sh-1])
                # Ball may be airborne or outside the field; keep it unless temporal filter flags it.
                margin = max(5.,min(sw,sh)*.018, (Y-y)*sy*.12)
                if not ball and distance is not None and distance[py,px] > margin:
                    decisions[j] = 'outside_grass_region'
                else:
                    decisions[j] = 'keep' if distance is not None else 'keep_pitch_uncertain'
                    if ball and distance is not None and distance[py,px] <= margin:
                        q = cv2.perspectiveTransform(np.float32([[p]]),inv)[0,0]
                        if np.isfinite(q).all(): points.append((j,i,q,segment))
            prev,prev_mask = gray,mask
            i += 1
            if i%100 == 0: print(f'Filter: {i} frames',flush=True)
    finally:
        cap.release()
    if i == 0: raise RuntimeError('No readable frames.')
    if by_frame and max(by_frame) >= i: raise ValueError('CSV has frames beyond the video.')
    suspects, clusters = stationary_clusters(points,fps,radius,stationary_seconds)
    for j in suspects:
        decisions[j] = 'keep_stationary_suspect' if keep_stationary else 'stationary_suspect'
    def kept(j): return decisions[j].startswith('keep')
    stem = video.stem
    dest = output/f'{stem}_filtered.mp4'; csv_out = output/f'{stem}_detections.csv'; audit = output/f'{stem}_audit.csv'
    if dest.resolve() == video.resolve() or csv_out.resolve() == detections.resolve():
        raise ValueError('Output would overwrite input.')
    with csv_out.open('w',newline='',encoding='utf-8') as f, audit.open('w',newline='',encoding='utf-8') as g:
        wr = csv.DictWriter(f,fieldnames=fields); wr.writeheader()
        aw = csv.DictWriter(g,fieldnames=fields+['filter_status']); aw.writeheader()
        for j,r in enumerate(rows):
            aw.writerow(dict(r,filter_status=decisions[j]))
            if kept(j): wr.writerow(r)
    s = min(1.,1920/w,1080/h); ow,oh = max(2,int(w*s)//2*2),max(2,int(h*s)//2*2)
    scale = np.array([ow/w,oh/h,ow/w,oh/h]); poly_scale = np.array([ow/sw,oh/sh])
    cap = cv2.VideoCapture(str(video)); writer = cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*'mp4v'),fps,(ow,oh))
    try:
        if not writer.isOpened(): raise RuntimeError('Cannot create output video.')
        for k in range(i):
            ok,frame = cap.read()
            if not ok: raise RuntimeError(f'Video reread failed at frame {k}.')
            view = cv2.resize(frame,(ow,oh),interpolation=cv2.INTER_AREA)
            if masks[k] is not None:
                cv2.polylines(view,[np.round(masks[k]*poly_scale).astype(np.int32)],True,(0,220,0),2)
            else:
                cv2.putText(view,'Pitch uncertain - no person filtering',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,220,255),2,cv2.LINE_AA)
            for j,r in by_frame.get(k,[]):
                if not kept(j) and not show_rejected: continue
                color = (0,230,255) if is_ball(r) else (255,160,50)
                label = f"Ball? {float(r['confidence']):.2f}" if is_ball(r) else f"{r['class']} {r['track_id']}"
                if not kept(j): color = (80,80,240); label = decisions[j]
                elif decisions[j] == 'keep_stationary_suspect': color = (0,140,255); label = 'Static ball?'
                x,y,X,Y = np.round(box(r)*scale).astype(int)
                cv2.rectangle(view,(x,y),(X,Y),color,2)
                cv2.putText(view,label,(x,max(18,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
            writer.write(view)
    finally:
        cap.release(); writer.release()
    persons = [j for j,r in enumerate(rows) if is_person(r)]
    balls = [j for j,r in enumerate(rows) if is_ball(r)]
    raw_frames = len({int(rows[j]['frame']) for j in balls})
    kept_frames = len({int(rows[j]['frame']) for j in balls if kept(j)})
    report = dict(video=video.name, frames=i, source_fps=round(fps,3), duration_seconds=round(i/fps,3),
                  pitch_region_frames=valid_masks, pitch_uncertain_frames=i-valid_masks,
                  camera_motion_failures=failures, person_detections_raw=len(persons),
                  person_detections_kept=sum(kept(j) for j in persons),
                  person_detections_filtered=sum(not kept(j) for j in persons),
                  ball_candidates_raw=len(balls),ball_candidates_kept=sum(kept(j) for j in balls),
                  stationary_candidates_flagged=len(suspects),stationary_clusters=clusters,
                  ball_candidate_frames_raw=raw_frames,ball_candidate_frames_kept=kept_frames,
                  raw_candidate_coverage_pct=round(100*raw_frames/i,2),
                  kept_candidate_coverage_pct=round(100*kept_frames/i,2),
                  filter_seconds=round(time.perf_counter()-start,2),
                  accuracy='NOT_MEASURED', manual_review='PENDING')
    (output/'filter_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',required=True); p.add_argument('--detections',required=True); p.add_argument('--output',required=True)
    p.add_argument('--radius',type=float,default=7.); p.add_argument('--stationary-seconds',type=float,default=1.)
    p.add_argument('--show-rejected',action='store_true'); p.add_argument('--keep-stationary',action='store_true')
    a = p.parse_args()
    if not (a.radius > 0 and a.stationary_seconds > 0): p.error('Positive thresholds required.')
    analyse(a.video,a.detections,a.output,a.radius,a.stationary_seconds,a.show_rejected,a.keep_stationary)

if __name__ == '__main__': main()
