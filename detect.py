"""CourtSight v0.1: offline person/ball detection and tracking in a video."""
import argparse
import csv
import math
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', default='videos/match.mp4')
    parser.add_argument('--weights', default='yolo11n.pt')
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--conf', type=float, default=0.15)
    parser.add_argument('--device', default='auto', help='auto, cpu, or GPU index such as 0')
    parser.add_argument('--show', action='store_true', help='Show the video while processing; Q stops')
    parser.add_argument('--output', default='output')
    args = parser.parse_args()
    source = Path(args.video)
    if not source.is_file():
        parser.error(f'Video not found: {source}. Put your clip in videos/match.mp4 or use --video.')
    if not 0 < args.conf <= 1 or args.imgsz < 32:
        parser.error('--conf must be in (0, 1] and --imgsz must be at least 32')

    import cv2
    import torch
    from ultralytics import YOLO

    device = ('0' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    print(f'Device: {device} | CUDA available: {torch.cuda.is_available()}')
    if device == 'cpu':
        print('CPU mode: processing may be slow. Check the CUDA installation for GPU use.')
    model = YOLO(args.weights)
    # Standard COCO weights: 0 = person, 32 = sports ball.
    # Resolve class IDs by name so differently ordered weights can also be used.
    names = model.names
    people = [i for i, name in names.items() if name.lower() in ('person', 'player')]
    balls = [i for i, name in names.items() if name.lower() in ('sports ball', 'ball', 'football', 'soccer ball')]
    if not people or not balls:
        raise ValueError(f'Weights must contain person/player and ball classes. Found: {names}')
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f'Cannot open video: {source}')
    writer = None
    frame_count = 0
    ball_frames = 0
    output = Path(args.output)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
            print('Warning: video FPS unknown; assuming 25 FPS for output and timestamps.')
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError('No readable frames in video.')
        h, w = frame.shape[:2]
        output.mkdir(parents=True, exist_ok=True)
        out_video = output / f'{source.stem}_tracked.mp4'
        out_csv = output / f'{source.stem}_detections.csv'
        if out_video.resolve() == source.resolve():
            raise ValueError('Output video would overwrite input video.')
        writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError('Could not create MP4 output.')
        started = time.perf_counter()
        with out_csv.open('w', newline='', encoding='utf-8') as f:
            log = csv.writer(f)
            log.writerow(['frame', 'video_seconds', 'class', 'track_id', 'confidence', 'x1', 'y1', 'x2', 'y2'])
            while ok:
                result = model.track(frame, persist=True, tracker='bytetrack.yaml',
                                     classes=people + balls, conf=args.conf, imgsz=args.imgsz,
                                     device=device, verbose=False)[0]
                boxes = result.boxes
                if boxes is not None and len(boxes):
                    ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
                    classes = boxes.cls.int().cpu().tolist()
                    confidences = boxes.conf.cpu().tolist()
                    coords = boxes.xyxy.cpu().tolist()
                    if any(c in balls for c in classes):
                        ball_frames += 1
                    for c, track_id, confidence, xyxy in zip(classes, ids, confidences, coords):
                        log.writerow([frame_count, round(frame_count / fps, 3), names[c],
                                      '' if track_id is None else track_id, round(confidence, 4),
                                      *[round(v, 1) for v in xyxy]])
                annotated = result.plot()
                writer.write(annotated)
                frame_count += 1
                if frame_count % 100 == 0:
                    print(f'Processed {frame_count} frames...')
                if args.show:
                    cv2.imshow('CourtSight v0.1 - press Q to stop', annotated)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                ok, frame = cap.read()
        elapsed = time.perf_counter() - started
        print(f'Frames processed: {frame_count}')
        print(f'Processing speed: {frame_count / max(elapsed, 1e-9):.1f} FPS (source: {fps:.1f} FPS)')
        print(f'Frames with reported ball: {ball_frames}/{frame_count} ({100 * ball_frames / max(frame_count, 1):.1f}%)')
        print('Ball coverage is NOT accuracy: false positives and invisible balls are possible.')
        print(f'Video: {out_video}\nDetections: {out_csv}')
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
