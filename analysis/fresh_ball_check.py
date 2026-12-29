"""Run from the project root. No tracker imports or reruns needed."""
import argparse, csv, json, math, random
from pathlib import Path
import cv2 as cv


def pick(folder, source):
    used = set()
    for file in folder.glob('ball_audit_*.json'):
        old = json.loads(file.read_text(encoding='utf-8-sig'))
        src = old.get('source', [])
        if len(src) >= 5 and src[:2] == source[:2] and src[3] == source[3]:
            used.update(map(int, src[4]))
            used.update(map(int, old['labels']))
    rng = random.Random(8731)
    pool = set(range(source[3])) - used
    chosen = []
    while pool and len(chosen) < 30:
        i = rng.choice(sorted(pool))
        chosen.append(i)
        pool.difference_update(range(i-5, i+6))
    if not chosen:
        raise SystemExit('No new frames available.')
    return sorted(chosen)


def score(rows, labels, tolerance):
    correct = missing = wrong = absent = false = 0
    for key, (kind, x, y) in labels.items():
        if kind == 'skip':
            continue
        r = rows[int(key)]
        pos = [float(r[k] or 'nan') for k in ('Ball_X','Ball_Y')]
        valid = all(map(math.isfinite, pos))
        if kind == 'absent':
            absent += 1
            false += int(valid)
        elif not valid:
            missing += 1
        elif math.dist(pos, [x, y]) <= tolerance:
            correct += 1
        else:
            wrong += 1
    return f'correct {correct}/{correct+wrong+missing}, missing {missing}, misplaced {wrong}, false reports ' + (f'{false}/{absent}' if absent else 'N/A')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True)
    args = parser.parse_args()
    clip = Path('input_videos') / Path(args.video).name
    folder = Path('data') / clip.stem
    path = folder/'ball_audit_fresh_8731.json'
    cap = cv.VideoCapture(str(clip))
    if not cap.isOpened():
        raise SystemExit(f'Cannot open {clip}')
    n = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    source = [clip.name, clip.stat().st_size, clip.stat().st_mtime_ns, n]
    methods = {}
    for name, suffix in [('V2.1','v21'),('V3','v3')]:
        with (folder/f'ball_tracking_{suffix}.csv').open(encoding='utf-8-sig') as f:
            rows = {int(r['Frame']):r for r in csv.DictReader(f)}
        if set(rows) != set(range(n)):
            raise SystemExit(f'{name} needs one row per frame')
        methods[name] = rows
    if path.exists():
        doc = json.loads(path.read_text())
        if doc['source'][:4] != source:
            raise SystemExit('Video changed since this audit. Use a distinct video name.')
    else:
        doc = dict(source=source+[pick(folder,source)], labels={})
    ids, labels = doc['source'][4], doc['labels']
    title = 'Blind ball check'
    w = int(cap.get(3))
    h = int(cap.get(4))
    scale = min(1120/w, 560/h, 1)
    dw, dh = round(w*scale), round(h*scale)
    answer = []
    def click(event,x,y,flags,param):
        if event == cv.EVENT_LBUTTONDOWN and 0 <= y < dh and 0 <= x < dw and not answer:
            answer.append(['visible',(x+.5)*w/dw-.5,(y+.5)*h/dh-.5])
    try:
        cursor = 0
        for index, i in enumerate(ids):
            if str(i) in labels:
                continue
            while cursor < i:
                if not cap.grab():
                    raise SystemExit(f"Cannot read frame {cursor}")
                cursor += 1
            cursor += 1
            ok, img = cap.read()
            if not ok:
                raise SystemExit(f'Cannot decode frame {i}')
            display = cv.copyMakeBorder(cv.resize(img,(dw,dh)),0,36,0,0,cv.BORDER_CONSTANT)
            cv.putText(display,f'{index+1}/{len(ids)}  Click ball | A out of view | S hidden/unsure | Q save and exit',(6,dh+24),0,min(.55,dw/1450),(255,255,255),1,cv.LINE_AA)
            cv.imshow(title,display)
            cv.setMouseCallback(title,click)
            answer.clear()
            while not answer:
                key = cv.waitKey(25) & 255
                if key == ord('q') or cv.getWindowProperty(title,cv.WND_PROP_VISIBLE)<1:
                    print('Rerun the same command to resume.')
                    return
                if key in (ord('a'),ord('s')):
                    answer.append(['absent' if key==ord('a') else 'skip',None,None])
            labels[str(i)] = answer[0]
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(doc,indent=2))
            tmp.replace(path)
    finally:
        cap.release()
        cv.destroyAllWindows()
    for name,rows in methods.items():
        print(name,score(rows,labels,w*.01))


if __name__ == '__main__':
    main()
