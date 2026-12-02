r"""Process each video in its own subprocess, using identical settings.
Run from your CourtSight folder: .venv\Scripts\python.exe batch_v04.py
"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
EXTENSIONS = {'.mp4','.mov','.avi','.mkv','.m4v','.webm'}


def run_command(command, log_path):
    start = time.perf_counter()
    with log_path.open('w',encoding='utf-8') as log:
        log.write(subprocess.list2cmdline(command)+'\n'); log.flush()
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True,encoding='utf-8',errors='replace',cwd=ROOT)
        try:
            for line in proc.stdout:
                print(line.rstrip(),flush=True); log.write(line); log.flush()
            code = proc.wait()
        except KeyboardInterrupt:
            proc.terminate(); proc.wait(); raise
        finally:
            proc.stdout.close()
    if code != 0: raise RuntimeError(f'Exit code {code}; see {log_path.name}')
    return round(time.perf_counter()-start,2)


def save_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    if not fields: return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        wr = csv.DictWriter(f,fieldnames=fields); wr.writeheader(); wr.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--videos',type=Path,default=ROOT/'videos')
    p.add_argument('--output',type=Path,default=ROOT/'output_v04')
    p.add_argument('--weights',default='yolo11s.pt')
    p.add_argument('--ball-weights',default=None)
    p.add_argument('--imgsz',type=int,default=1280); p.add_argument('--ball-imgsz',type=int,default=1280)
    p.add_argument('--conf',type=float,default=.15); p.add_argument('--ball-conf',type=float,default=.10)
    p.add_argument('--tiles',type=int,choices=(1,2),default=2); p.add_argument('--device',default='auto')
    p.add_argument('--radius',type=float,default=7.); p.add_argument('--stationary-seconds',type=float,default=1.)
    p.add_argument('--keep-stationary',action='store_true',help='Flag static candidates instead of hiding them')
    p.add_argument('--show-rejected',action='store_true',help='Draw rejected detections in red')
    p.add_argument('--only',nargs='+',help='Process only these exact filenames')
    a = p.parse_args()
    if not a.videos.is_dir(): p.error(f'Video folder not found: {a.videos}')
    if min(a.imgsz,a.ball_imgsz)<32 or not (0<a.conf<=1 and 0<a.ball_conf<=1 and a.radius>0 and a.stationary_seconds>0): p.error('Invalid thresholds.')
    videos = sorted((v.resolve() for v in a.videos.iterdir() if v.is_file() and v.suffix.lower() in EXTENSIONS),key=lambda v:v.name.casefold())
    if a.only:
        requested = {n.casefold() for n in a.only}
        videos = [v for v in videos if v.name.casefold() in requested]
        if {v.name.casefold() for v in videos} != requested: p.error('Some --only filenames were not found.')
    if not videos: p.error('No supported videos found.')
    run = a.output.resolve()/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    run.mkdir(parents=True,exist_ok=False)
    config = vars(a).copy(); config['videos'] = [str(v) for v in videos]; config['output'] = str(run)
    (run/'settings.json').write_text(json.dumps(config,indent=2,default=str),encoding='utf-8')
    print(f'{len(videos)} videos. Output: {run}\nSame settings for every video; no manual ROI.',flush=True)
    results, review = [], []
    for i,video in enumerate(videos,1):
        folder = run/f'{i:02d}_{video.stem}'
        raw = folder/'raw'; filtered = folder/'filtered'; raw.mkdir(parents=True)
        print(f'\n[{i}/{len(videos)}] {video.name}',flush=True)
        detect = [sys.executable,'-u',str(ROOT/'detect_v04_raw.py'),'--video',str(video),'--output',str(raw),
                  '--weights',a.weights,'--imgsz',str(a.imgsz),'--ball-imgsz',str(a.ball_imgsz),
                  '--conf',str(a.conf),'--ball-conf',str(a.ball_conf),'--tiles',str(a.tiles),'--device',a.device]
        if a.ball_weights: detect += ['--ball-weights',a.ball_weights]
        filt = [sys.executable,'-u',str(ROOT/'filter_v04.py'),'--video',str(video),'--detections',str(raw/f'{video.stem}_detections.csv'),
                '--output',str(filtered),'--radius',str(a.radius),'--stationary-seconds',str(a.stationary_seconds)]
        if a.show_rejected: filt.append('--show-rejected')
        if a.keep_stationary: filt.append('--keep-stationary')
        result = {'video':video.name,'status':'ERROR','folder':folder.name}
        stage = 'detection'
        try:
            result['detection_seconds'] = run_command(detect,folder/'detection.log')
            stage = 'filter'
            run_command(filt,folder/'filter.log')
            metrics = json.loads((filtered/'filter_report.json').read_text(encoding='utf-8'))
            result.update(metrics); result['status']='OK'; result['error']=''
            result['detection_fps_including_startup'] = round(metrics['frames']/max(result['detection_seconds'],.001),2)
            n = metrics['frames']; fps = metrics['source_fps']
            for frame in sorted({round((n-1)*f) for f in (0,.25,.5,.75,1)}):
                review.append(dict(video=video.name,folder=folder.name,frame=frame,video_seconds=round(frame/fps,3),
                    ball_visible='',true_ball_detected='',false_ball_boxes='',players_visible='',players_detected='',spectator_boxes='',notes=''))
        except KeyboardInterrupt:
            result['status']='INTERRUPTED'; result['error']=stage
            results.append(result); save_csv(run/'summary.csv',results); save_csv(run/'manual_review.csv',review)
            print(f'Interrupted. Completed results: {run}',flush=True); return 130
        except Exception as exc:
            result['error']=f'{stage}: {exc}'; print(f'ERROR: {result["error"]}. Continuing.',flush=True)
        results.append(result); save_csv(run/'summary.csv',results); save_csv(run/'manual_review.csv',review)
    print(f'\nFinished: {sum(r["status"]=="OK" for r in results)}/{len(results)} videos processed.')
    print(f'Summary: {run / "summary.csv"}\nManual review: {run / "manual_review.csv"}\nCoverage is not accuracy.')
    return int(any(r['status']!='OK' for r in results))

if __name__ == '__main__': sys.exit(main())
