"""CourtSight v0.2: local player tracking + tiled ball candidate detection.

Ball candidates are raw detections, not verified football positions or tracks.
CSV coordinates are in original video pixels; preview/output video is resized.
"""
import argparse
import csv
import math
import time
from pathlib import Path


def tile_regions(w, h, count):
    if count == 1:
        return [(0, 0, w, h)]
    tw, th = min(w, math.ceil(w * 0.60)), min(h, math.ceil(h * 0.60))
    return [(x, y, x + tw, y + th)
            for y in (0, h - th) for x in (0, w - tw)]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = ((a[2]-a[0])*(a[3]-a[1])
             + (b[2]-b[0])*(b[3]-b[1]) - inter)
    return inter / union if union > 0 else 0.0


def merge_candidates(candidates):
    kept = []
    for candidate in sorted(candidates, key=lambda x: x[1], reverse=True):
        if all(iou(candidate[0], k[0]) < 0.3 for k in kept):
            kept.append(candidate)
    return kept


def find_classes(model, aliases):
    return [int(i) for i, n in model.names.items()
            if str(n).lower().strip() in aliases]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', default='videos/match.mp4')
    p.add_argument('--weights', default='yolo11s.pt')
    p.add_argument('--ball-weights', default=None)
    p.add_argument('--imgsz', type=int, default=1280)
    p.add_argument('--ball-imgsz', type=int, default=1280)
    p.add_argument('--conf', type=float, default=0.15)
    p.add_argument('--ball-conf', type=float, default=0.10)
    p.add_argument('--tiles', type=int, choices=(1, 2), default=2,
                   help='1 = full frame, 2 = four overlapping tiles')
    p.add_argument('--device', default='auto')
    p.add_argument('--show', action='store_true')
    p.add_argument('--output', default='output_v02')
    args = p.parse_args()
    source = Path(args.video)
    if not source.is_file():
        p.error(f'Video not found: {source}')
    if min(args.imgsz, args.ball_imgsz) < 32 or not (
            0 < args.conf <= 1 and 0 < args.ball_conf <= 1):
        p.error('Invalid image size or confidence.')

    import cv2
    import torch
    from ultralytics import YOLO

    device = ('0' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    print(f'Device: {device}; CUDA available: {torch.cuda.is_available()}')
    # Separate instances: tracking callbacks must not affect raw ball predictions.
    people_model = YOLO(args.weights)
    ball_model = YOLO(args.ball_weights or args.weights)
    people = find_classes(people_model, {'person', 'player', 'goalkeeper', 'referee'})
    balls = find_classes(ball_model, {'sports ball', 'ball', 'football', 'soccer ball'})
    if not people or not balls:
        raise ValueError(f'Check class names. People: {people_model.names}; ball: {ball_model.names}')

    cap = cv2.VideoCapture(str(source))
    writer = None
    count = ball_frames = 0
    candidate_count = 0
    start = time.perf_counter()
    try:
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open {source}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
            print('Unknown FPS; using 25.')
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError('No readable frames.')
        h, w = frame.shape[:2]
        regions = tile_regions(w, h, args.tiles)
        scale = min(1.0, 1920 / w, 1080 / h)
        ow, oh = max(2, int(w*scale)//2*2), max(2, int(h*scale)//2*2)
        sx, sy = ow/w, oh/h
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        out_video = output / f'{source.stem}_tracked.mp4'
        out_csv = output / f'{source.stem}_detections.csv'
        if out_video.resolve() == source.resolve():
            raise ValueError('Output video would overwrite input.')
        writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*'mp4v'), fps, (ow, oh))
        if not writer.isOpened():
            raise RuntimeError('Could not create output video.')

        def draw(image, box, label, color):
            x1,y1,x2,y2 = [int(v*s) for v,s in zip(box, (sx,sy,sx,sy))]
            x1,x2 = max(0,x1), min(ow-1,x2)
            y1,y2 = max(0,y1), min(oh-1,y2)
            cv2.rectangle(image, (x1,y1), (x2,y2), color, 2)
            cv2.putText(image, label, (x1,max(18,y1-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (0,0,0), 4, cv2.LINE_AA)
            cv2.putText(image, label, (x1,max(18,y1-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1, cv2.LINE_AA)

        with out_csv.open('w', newline='', encoding='utf-8') as f:
            log = csv.writer(f)
            log.writerow(['frame','video_seconds','class','track_id','confidence','x1','y1','x2','y2','method'])
            while ok:
                result = people_model.track(frame, persist=True, tracker='bytetrack.yaml',
                    classes=people, conf=args.conf, imgsz=args.imgsz, device=device, verbose=False)[0]
                preview = cv2.resize(frame, (ow,oh), interpolation=cv2.INTER_AREA)
                boxes = result.boxes
                timestamp = round(count/fps, 3)
                if boxes is not None and len(boxes):
                    ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None]*len(boxes)
                    for cls, tid, conf, xy in zip(boxes.cls.int().cpu().tolist(), ids,
                            boxes.conf.cpu().tolist(), boxes.xyxy.cpu().tolist()):
                        name = people_model.names[cls]
                        log.writerow([count,timestamp,name,'' if tid is None else tid,round(conf,4),
                                      *[round(v,1) for v in xy],'person_tracking'])
                        draw(preview,xy,f'{name} {tid if tid is not None else "?"}',(255,160,50))
                candidates = []
                for x0,y0,x1,y1 in regions:
                    # Sequential inference limits VRAM usage compared with batching tiles.
                    r = ball_model.predict(frame[y0:y1,x0:x1], classes=balls,
                        conf=args.ball_conf, imgsz=args.ball_imgsz, device=device, verbose=False)[0]
                    if r.boxes is not None and len(r.boxes):
                        for xy, conf in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist()):
                            candidates.append(([xy[0]+x0,xy[1]+y0,xy[2]+x0,xy[3]+y0],conf))
                candidates = merge_candidates(candidates)
                ball_frames += bool(candidates)
                candidate_count += len(candidates)
                for xy, conf in candidates:
                    log.writerow([count,timestamp,'ball_candidate','',round(conf,4),
                                  *[round(v,1) for v in xy],'raw_ball_prediction'])
                    draw(preview,xy,f'Ball? {conf:.2f}',(0,230,255))
                writer.write(preview)
                count += 1
                if count % 25 == 0:
                    print(f'{count} frames | {count/max(time.perf_counter()-start,1e-9):.1f} FPS', flush=True)
                if args.show:
                    cv2.imshow('CourtSight v0.2 - Q to stop', preview)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                ok,frame = cap.read()
        print(f'Frames: {count}; processing speed: {count/max(time.perf_counter()-start,1e-9):.1f} FPS')
        print(f'Frames with raw ball candidates: {ball_frames}/{count} ({100*ball_frames/max(count,1):.1f}%)')
        print(f'Total ball candidates: {candidate_count}. Coverage is not accuracy.')
        print(f'Video: {out_video}\nCSV: {out_csv}')
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
