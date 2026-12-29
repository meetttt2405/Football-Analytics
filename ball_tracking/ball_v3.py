"""Offline V3 candidate tracker. Run from Football-Analytics after ball_v21.py.
Assumes continuous wide shots and a light ball. No model downloads or labels required.
Local_Visual means a candidate supported by image contrast, not a verified detection.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def xy(row):
    try:
        p = [float(row['Ball_X']), float(row['Ball_Y'])]
        if np.isfinite(p).all():
            return p
    except (ValueError, TypeError):
        pass
    return [np.nan, np.nan]


def reject_jumps(p, width, fps):
    # Compare complete runs before changing any positions.
    ids = np.flatnonzero(np.isfinite(p[:, 0]))
    if len(ids) < 2:
        return []
    dt = np.diff(ids) / fps
    shift = np.linalg.norm(np.diff(p[ids], axis=0), axis=1) / width
    runs = np.split(ids, np.flatnonzero((dt > .18) | (shift > .035 + .9*dt)) + 1)
    rejected = []
    for k, run in enumerate(runs):
        a, b = run[0], run[-1]
        if b-a > 2*fps:
            continue
        left = runs[k-1][-1] if k else None
        right = runs[k+1][0] if k+1 < len(runs) else None
        edge = np.median(np.minimum(p[run, 0], width-p[run, 0])) < .07*width

        def jump(i, j):
            return (i is not None and j is not None and j-i <= .5*fps
                    and math.dist(p[i], p[j]) > width*(.09 + .65*(j-i)/fps))

        before, after = jump(left, a), jump(b, right)
        if (edge and (before or after)) or (
                before and after and math.dist(p[left], p[right]) < .12*width
                and len(run) < .4*fps):
            rejected.extend(run)
    return rejected


def candidates(frame, center, radius, feet):
    h, w = frame.shape[:2]
    unit = w / 1920
    x, y = center.round().astype(int)
    x0, y0 = max(0, x-radius), max(0, y-radius)
    crop = frame[y0:y+radius+1, x0:x+radius+1]
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY).astype('float32')
    # Center versus surroundings at two apparent ball sizes.
    small = cv.GaussianBlur(gray, (0, 0), max(.8, 1.4*unit))
    response = small - cv.GaussianBlur(gray, (0, 0), 5*unit)
    peaks = (response == cv.dilate(response, np.ones((5, 5), np.uint8)))
    yy, xx = np.where(peaks & (response > 19) & (small > 105))
    if not len(xx):
        return np.empty((0, 2)), np.empty(0)
    order = np.argsort(response[yy, xx])[-60:]
    xx, yy = xx[order], yy[order]
    pts = np.column_stack((xx+x0, yy+y0)).astype(float)
    angles = np.arange(12)*np.pi/6
    ring = np.stack([np.cos(angles), np.sin(angles)])
    scores = []
    for r in (max(3, 5*unit), max(4, 8*unit)):
        dx, dy = np.rint(r*ring).astype(int)
        around = small[(yy[:, None]+dy).clip(0, gray.shape[0]-1),
                       (xx[:, None]+dx).clip(0, gray.shape[1]-1)]
        contrast = small[yy, xx, None] - around
        # Lines and shirts usually have other bright pixels on the ring.
        scores.append(.5*contrast.mean(1) + .5*np.sort(contrast, axis=1)[:, 2])
    score = np.maximum(*scores).clip(0, 85)/55
    if len(feet):
        near = np.linalg.norm(pts[:, None]-feet, axis=2).min(1)/unit
        score += .22*np.exp(-(near/36)**2)
    # Prefer candidates surrounded by grass over signage and clothing.
    dx, dy = np.rint(max(5, 10*unit)*ring).astype(int)
    colors = crop[(yy[:, None]+dy).clip(0, gray.shape[0]-1),
                  (xx[:, None]+dx).clip(0, gray.shape[1]-1)].astype(float)
    green = (colors[:,:,1] > colors[:,:,2]+4) & (colors[:,:,1] > colors[:,:,0]+4)
    score -= .95*(1-green.mean(1))
    score -= .65*(np.linalg.norm(pts-center, axis=1)/radius)**2
    keep = np.argsort(score)[-16:]
    keep = keep[score[keep] > .22]
    return pts[keep], score[keep]


def best_path(layers, scale):
    costs = np.zeros(1)
    links = []
    for (old, _), (new, score) in zip(layers, layers[1:]):
        steps = np.linalg.norm(new[:, None]-old, axis=2)/scale
        matrix = costs + .25*steps + .55*steps**2
        links.append(matrix.argmin(1))
        costs = matrix.min(1) - score
    j = 0
    path = []
    for k in range(len(links)-1, -1, -1):
        j = links[k][j]
        path.append(j)
    return path[::-1][1:]


def repair(cap, p, feet, w, fps, status):
    ids = np.flatnonzero(np.isfinite(p[:, 0]))
    cursor = 0
    last_tiny = None
    for a, b in zip(ids, ids[1:]):
        n = b-a
        if n < 2 or n > fps*3.2 or math.dist(p[a], p[b])/w > min(.32, .04+.8*n/fps):
            continue
        radius = round(w*min(.065, .018+.001*n*25/fps))
        layers = [(p[a:a+1], np.zeros(1))]
        prev = last_tiny if cursor == a+1 else None
        cut = False
        for i in range(cursor, b+1):
            if not cap.grab():
                raise SystemExit(f'Video decode failed at {i}')
            if i < a:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise SystemExit(f'Video decode failed at {i}')
            tiny = cv.resize(frame, (64, 36), interpolation=cv.INTER_LINEAR)
            if prev is not None and cv.absdiff(prev, tiny).mean() > 28:
                cut = True
            prev = tiny
            if i == a or i == b:
                continue
            center = p[a] + (p[b]-p[a])*((i-a)/n)
            pts, scores = candidates(frame, center, radius, feet.get(i, []))
            layers.append((np.vstack([center, pts]), np.r_[0., scores]))
        cursor = b+1
        last_tiny = prev
        if cut:
            continue
        layers.append((p[b:b+1], np.zeros(1)))
        path = best_path(layers, w*.006*25/fps)
        support = [a]
        for offset, j in enumerate(path, 1):
            if j and layers[offset][1][j] >= .45:
                support.append(a+offset)
        support.append(b)
        if n > .45*fps and len(support)-2 < .35*(n-1):
            continue
        for i in support[1:-1]:
            p[i] = layers[i-a][0][path[i-a-1]]
            status[i] = 'Local_Visual'
        for l, r in zip(support, support[1:]):
            if r-l <= .28*fps and math.dist(p[l], p[r]) <= w*.018*(r-l)*25/fps:
                for i in range(l+1, r):
                    p[i] = p[l] + (p[r]-p[l])*((i-l)/(r-l))
                    status[i] = 'Interpolated'


def audit(folder, clip, width, methods):
    for file in folder.glob('ball_audit_*.json'):
        obj = json.loads(file.read_text(encoding='utf-8-sig'))
        src = obj.get('source', [])
        if len(src)<4 or src[0]!=clip.name or src[1]!=clip.stat().st_size or src[3]!=len(methods['V3']):
            continue
        report = []
        for name, rows in methods.items():
            counts = Counter()
            for key, (label, x, y) in obj['labels'].items():
                if label == 'skip':
                    continue
                row = rows[int(key)]
                pos = xy(row)
                valid = np.isfinite(pos[0])
                error = ''
                if label == 'absent':
                    result = 'False' if valid else 'Absent'
                elif not valid:
                    result = 'Missing'
                else:
                    error = math.dist(pos, (x, y))
                    result = 'Correct' if error <= .01*width else 'Misplaced'
                counts[result] += 1
                report.append(dict(Frame=key, Method=name, Status=row['Status'], Result=result, Error_px=error))
            print(file.name, name, dict(counts))
        if report:
            save(folder/(file.stem+'_v3_comparison.csv'), report)


def main():
    cv.setNumThreads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True, type=Path)
    args = parser.parse_args()
    clip = Path('input_videos') / args.video.name
    folder = Path('data') / clip.stem
    src = folder/'ball_tracking_v21.csv'
    if not src.exists():
        raise SystemExit(f'Run ball_v21.py first for {clip.name}')
    rows = read(src)
    cap = cv.VideoCapture(str(clip))
    w, h, fps, count = [cap.get(i) for i in (3, 4, 5, 7)]
    if not cap.isOpened() or fps <= 0 or len(rows)!=int(count) or any(int(r['Frame'])!=i for i,r in enumerate(rows)):
        raise SystemExit('Check video and V2.1 data. Need one row per frame starting at 0.')
    feet = {}
    players = folder/'stabilized_player_tracking.csv'
    if players.exists():
        for r in read(players):
            if r['X'] and r['Y']:
                feet.setdefault(int(r['Frame']), []).append([float(r['X']), float(r['Y'])])
    p = np.array([xy(r) for r in rows])
    if np.any((p[:,0]<0)|(p[:,0]>=w)|(p[:,1]<0)|(p[:,1]>=h)):
        print("Ignoring positions outside image bounds")
    status = [r['Status'] for r in rows]
    invalid = np.flatnonzero((p[:,0]<0)|(p[:,0]>=w)|(p[:,1]<0)|(p[:,1]>=h))
    p[invalid] = np.nan
    rejected = list(invalid) + reject_jumps(p, w, fps)
    for i in rejected:
        p[i] = np.nan
        status[i] = 'Missing'
    try:
        repair(cap, p, feet, w, fps, status)
    finally:
        cap.release()
    out = []
    for i, row in enumerate(rows):
        x, y = p[i] if np.isfinite(p[i]).all() else ('', '')
        out.append(dict(row, Ball_X=x, Ball_Y=y, Status=status[i]))
    target = folder/'ball_tracking_v3.csv'
    save(target, out)
    print('Saved', target, 'Rejected positions', len(rejected), dict(Counter(status)))
    audit(folder, clip, w, {'V2.1': rows, 'V3': out})


if __name__ == '__main__':
    main()
