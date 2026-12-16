"""
오른쪽 귀(안경) 만지기 실시간 감지 (교실 시계 위치 카메라, 여러 학생 동시)

흐름: 영상 → YOLO-pose 추적(학생별 ID) → 머리 영역 crop → 점수(0~1) → 학생별 횟수 집계
점수 방식 (--mode):
  cls  : 학습한 분류 모델(models/rightear_cls.pt)의 right_ear 확률
  rule : 손목이 오른쪽 귀 근처인지 (학습 전에도 동작, 비교·디버깅용)
  auto : 모델 파일이 있으면 cls, 없으면 rule (기본)

사용 예)
  python predict.py --source tcp://10.239.48.62:8888
  python predict.py --source tcp://10.239.48.62:8888 --mode rule
  python predict.py --source test.mp4 --on 0.7 --dur 0.7

키: q 종료 / s 현재 프레임 저장
저장: outputs/<이름>_YYYYMMDD.csv (같은 날은 이어서 기록) + outputs/snapshots/YYYYMMDD/
"""
import argparse
import time
from collections import deque

import cv2
import numpy as np

from common import (LOG_PREFIX, MODEL_DIR, OUT_DIR, TARGET_CLASS, EventRecorder, FrameSource, TouchCounter,
                    crop, get_people, head_crop_box, imwrite, load_yolo, rule_score)

CLS_MODEL = MODEL_DIR / "rightear_cls.pt"


def draw(show, pid, hb, p, counter, mode_tag):
    alert = counter.state == "ALERT"
    color = (0, 0, 255) if alert else (0, 200, 0)
    x1, y1, x2, y2 = hb
    cv2.rectangle(show, (x1, y1), (x2, y2), color, 3 if alert else 2)
    ptxt = "--" if p is None else f"{p:.2f}"
    label = f"ID{pid} {mode_tag} p={ptxt} n={counter.count}" + ("  !RIGHT EAR" if alert else "")
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(show, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(show, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    # 점수 게이지 (빨간 선 = on 임계값)
    gh, gx = y2 - y1, x2 + 4
    r = 0.0 if p is None else float(np.clip(p, 0, 1))
    cv2.rectangle(show, (gx, y1), (gx + 8, y2), (80, 80, 80), 1)
    cv2.rectangle(show, (gx, y2 - int(gh * r)), (gx + 8, y2), color, -1)
    ty = y2 - int(gh * counter.on_th)
    cv2.line(show, (gx - 2, ty), (gx + 10, ty), (0, 0, 255), 2)


def draw_rule_debug(show, dbg, d):
    """규칙 판단 근거: 노란 원 = 대상(오른쪽) 귀, 하늘색 = 손목, 분홍 = 추정 손끝, 선 = 가장 가까운 손-귀"""
    ear = dbg["ear"]
    if ear is not None:
        cv2.circle(show, tuple(map(int, ear)), 7, (0, 255, 255), 2)
    if dbg.get("mouth") is not None:   # 빨간 x = 추정 입 위치 (손이 여기 더 가까우면 제외)
        mx, my = map(int, dbg["mouth"])
        cv2.drawMarker(show, (mx, my), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 2)
    for wrist, tip in dbg["hands"]:
        cv2.circle(show, tuple(map(int, wrist)), 5, (255, 200, 0), -1)
        if tip is not None:
            cv2.line(show, tuple(map(int, wrist)), tuple(map(int, tip)), (255, 0, 255), 1)
            cv2.circle(show, tuple(map(int, tip)), 5, (255, 0, 255), -1)
    if ear is not None and dbg["best"] is not None:
        cv2.line(show, tuple(map(int, ear)), tuple(map(int, dbg["best"])), (0, 255, 255), 1)
    txt = f"d={d:.2f}" if d is not None else dbg["reason"]
    if ear is not None:
        cv2.putText(show, txt, (int(ear[0]) + 8, int(ear[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--pose", default=str(MODEL_DIR / "yolo11n-pose.pt"))
    ap.add_argument("--cls", default=str(CLS_MODEL))
    ap.add_argument("--mode", choices=("auto", "cls", "rule"), default="auto")
    ap.add_argument("--imgsz", type=int, default=960, help="포즈 입력 크기. 20명 교실 기준 960 권장 (640은 뒷줄 놓침)")
    ap.add_argument("--on", type=float, default=0.6, help="이 점수 이상이면 '만지는 중'")
    ap.add_argument("--off", type=float, default=0.4, help="이 점수 아래로 내려오면 종료")
    ap.add_argument("--dur", type=float, default=0.5, help="몇 초 이상 지속돼야 1회로 셀지")
    ap.add_argument("--forget", type=float, default=10.0, help="이 시간(초) 이상 안 보인 학생 정리")
    ap.add_argument("--no-save", action="store_true", help="스냅샷·이벤트 기록 끄기")
    ap.add_argument("--debug", action="store_true", help="cls 모드에서도 규칙 판단 근거(귀·손 위치, 거리) 표시")
    args = ap.parse_args()

    mode = args.mode
    if mode == "auto":
        mode = "cls" if CLS_MODEL.exists() or args.cls != str(CLS_MODEL) else "rule"
    pose = load_yolo(args.pose)
    cls_model, target_idx = None, None
    if mode == "cls":
        from ultralytics import YOLO
        cls_model = YOLO(args.cls)
        names = {v: k for k, v in cls_model.names.items()}
        if TARGET_CLASS not in names:
            raise SystemExit(f"분류 모델에 '{TARGET_CLASS}' 클래스가 없습니다: {cls_model.names}")
        target_idx = names[TARGET_CLASS]
    print(f"모드: {mode}" + ("  (학습된 모델이 없어 규칙 기반으로 동작. train.py로 학습하면 cls 모드)"
                            if args.mode == "auto" and mode == "rule" else ""))

    src = FrameSource(args.source)
    rec = None if args.no_save else EventRecorder(src.clock, LOG_PREFIX)
    counters, last_seen, recent = {}, {}, deque(maxlen=6)

    def finish(pid, ended):
        for e in ended:
            if rec:
                rec.on_end(pid, e)
            else:
                print(f"  └ ID{pid} {e['label']} 종료 ({e['duration']:.1f}초)")

    win = "right ear  (q: quit, s: save)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    prev = time.time()
    try:
        while True:
            ok, frame, t = src.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            res = pose.track(frame, imgsz=args.imgsz, persist=True, verbose=False, tracker="bytetrack.yaml")[0]

            # 1) 학생별 머리 영역
            items = []   # (pid, head_box, kp, conf)
            for pid, box, kp, conf in get_people(res):
                hb = head_crop_box(kp, conf, w, h)
                if hb is not None:
                    items.append((pid, hb, kp, conf))

            # 2) 점수: 분류 모델은 한 번에 묶어서(batch) 추론. 규칙 결과는 화면 디버그용으로 항상 계산
            rules = [rule_score(kp, conf) for _, _, kp, conf in items]
            if mode == "cls" and items:
                crops = [crop(frame, hb) for _, hb, _, _ in items]
                outs = cls_model.predict(crops, imgsz=224, verbose=False)
                scores = [float(o.probs.data[target_idx]) for o in outs]
            else:
                scores = [r[0] for r in rules]

            # 3) 횟수 집계 + 그리기
            show, started, seen = frame.copy(), [], set()
            if mode == "rule" or args.debug:
                for _, d, dbg in rules:
                    draw_rule_debug(show, dbg, d)
            for (pid, hb, _, _), s in zip(items, scores):
                seen.add(pid)
                last_seen[pid] = t
                c = counters.setdefault(pid, TouchCounter(on_th=args.on, off_th=args.off, min_dur=args.dur))
                out = c.update(s, t)
                for ev in out["events"]:
                    msg = f"{src.clock(ev['start_t'])} ID{pid} {ev['label']}"
                    print(f"[EVENT] {msg} 시작 (확정 {src.clock(ev['t'])}, ID{pid} 누적 {c.count}회)")
                    recent.appendleft(msg)
                    started.append((pid, ev, hb))
                finish(pid, out["ended"])
                draw(show, pid, hb, out["p"], c, mode)

            for pid, c in counters.items():
                if pid not in seen and pid in last_seen:
                    c.update(None, t)
            for pid in [p for p, ts in last_seen.items() if t - ts > args.forget]:
                last_seen.pop(pid)
                finish(pid, counters[pid].close_open())

            now = time.time()
            fps, prev = 1.0 / max(now - prev, 1e-6), now
            lines = [f"{src.clock(t)}  FPS {fps:.1f}  mode {mode}  people {len(items)}  "
                     f"events {sum(c.count for c in counters.values())}"] + [f"  {m}" for m in recent]
            ov = show.copy()
            cv2.rectangle(ov, (8, 8), (560, 16 + 22 * len(lines)), (0, 0, 0), -1)
            cv2.addWeighted(ov, 0.55, show, 0.45, 0, show)
            for i, s in enumerate(lines):
                cv2.putText(show, s, (16, 28 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255) if i == 0 else (120, 180, 255), 1, cv2.LINE_AA)
            if rec:
                for pid, ev, hb in started:
                    rec.on_start(pid, ev, show, hb)
            cv2.imshow(win, show)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                OUT_DIR.mkdir(exist_ok=True)
                name = OUT_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_frame.jpg"
                imwrite(name, show)
                print("saved", name)
    except KeyboardInterrupt:
        print("\n중단됨 (Ctrl+C)")
    finally:
        src.release()
        cv2.destroyAllWindows()
        for pid, c in counters.items():
            finish(pid, c.close_open())
        if rec:
            rec.close()
        print("\n=== 학생별 오른쪽 귀 만지기 횟수 ===")
        for pid, c in sorted(counters.items()):
            if c.count:
                print(f"ID{pid}: {c.count}회")


if __name__ == "__main__":
    main()
