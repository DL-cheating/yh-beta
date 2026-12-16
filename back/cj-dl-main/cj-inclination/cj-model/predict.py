"""
몸 기울기 변화 실시간 감지 실행 스크립트 (교실 시계 위치 카메라, 여러 학생 동시 감시)

사용 예)
  python predict.py --source tcp://10.239.48.62:8888        # 라즈베리파이 (rpicam-vid --listen)
  python predict.py --source tcp://10.239.48.62:8888 --model models/yolo11s-pose.pt  # 먼 학생까지 정확도↑
  python predict.py --source test.mp4     # 녹화 영상
  python predict.py --source 0            # USB 웹캠
  python predict.py --list-cams           # 카메라 번호 확인
  python predict.py ... --no-save         # 스냅샷·이벤트 기록 끄기 (기본은 저장)

저장: outputs/inclination_YYYYMMDD.csv (같은 날은 이어서 기록, 날짜 바뀌면 새 파일)
      + outputs/snapshots/YYYYMMDD/ (행동 시작·확정·종료 시각, 지속 시간)

키: q 종료 / c 전체 기준 자세 재보정 / s 현재 프레임 저장
"""
import os
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")           # 카메라 탐색 시 WARN 로그 숨김
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_OBSENSOR", "0")  # 깊이카메라(Orbbec) 백엔드 끄기
# 네트워크 스트림 버퍼링 최소화 (라즈베리파이 tcp 지연 감소)
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "fflags;nobuffer|flags;low_delay")

import argparse
import csv
import shutil
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from tilt import TiltConfig, TiltDetector, HEAD_KPS, LSH, RSH

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"
OUT_DIR = BASE / "outputs"

STATUS_COLOR = {"alert": (0, 0, 255), "normal": (0, 200, 0),
                "calibrating": (0, 200, 255), "no_person": (128, 128, 128)}
SHORT = {"bow": "bow", "shoulder_roll": "lean", "lateral": "shift"}


def load_pose_model(path: Path):
    """models/ 에 가중치가 없으면 공식 가중치를 받아서 models/ 로 옮김"""
    if not path.exists():
        MODEL_DIR.mkdir(exist_ok=True)
        YOLO(path.name)                       # 현재 작업 폴더로 자동 다운로드
        shutil.move(path.name, path)
    return YOLO(str(path))


def open_camera(index: int):
    """Media Foundation → DirectShow → 기본 순서로 시도"""
    for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            return cap
        cap.release()
    return cap


class LatestFrameReader:
    """별도 스레드에서 계속 읽고 '가장 최신 프레임'만 보관
    → 추론이 카메라보다 느려도 프레임이 밀려 쌓이지 않음 (실시간 지연 방지)"""

    def __init__(self, cap):
        self.cap = cap
        self.frame, self.ok, self.seq = None, True, 0
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.ok:
            ok, frame = self.cap.read()
            with self.lock:
                self.ok = ok
                if ok:
                    self.frame, self.seq = frame, self.seq + 1

    def read(self, last_seq=-1, timeout=5.0):
        """새 프레임이 들어올 때까지 대기 후 (ok, frame, seq) 반환"""
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                if not self.ok:
                    return False, None, last_seq
                if self.frame is not None and self.seq != last_seq:
                    return True, self.frame.copy(), self.seq
            time.sleep(0.002)
        return False, None, last_seq

    def release(self):
        self.ok = False
        self.thread.join(timeout=1)
        self.cap.release()


def list_cameras(max_index: int = 6):
    """연결된 카메라를 번호별로 미리보기"""
    tiles = []
    for i in range(max_index):
        cap = open_camera(i)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        if not ok or frame is None:
            continue
        tile = cv2.resize(frame, (480, 270))
        cv2.putText(tile, f"--source {i}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        tiles.append(tile)
        print(f"camera {i}: OK ({frame.shape[1]}x{frame.shape[0]})")
    if not tiles:
        print("열 수 있는 카메라가 없습니다.")
        return
    cv2.imshow("cameras (press any key to close)", np.hstack(tiles) if len(tiles) <= 3
               else np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6] + [np.zeros_like(tiles[0])] * (6 - len(tiles)))]))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def imwrite(path: Path, img) -> bool:
    """한글 경로에서도 저장되는 imwrite (cv2.imwrite는 Windows 한글 경로에서 조용히 실패함)"""
    ok, buf = cv2.imencode(path.suffix, img)
    if ok:
        buf.tofile(str(path))
    return ok


class DailyCsv:
    """
    날짜별 CSV: outputs/<prefix>_YYYYMMDD.csv
      - 같은 날 다시 실행하면 같은 파일에 이어서 씀, 날짜가 바뀌면 새 파일 (실행 중 자정을 넘겨도 적용)
      - 쓸 때마다 열고 닫음 → 엑셀로 열어 둔 상태에서 잠겨도 프로그램이 멈추지 않고,
        못 쓴 줄은 보관했다가 다음 기록 때(또는 종료 시) 다시 시도
    """

    def __init__(self, out_dir: Path, prefix: str, header):
        self.out_dir, self.prefix, self.header = Path(out_dir), prefix, header
        self.pending = []          # 파일이 잠겨 못 쓴 (날짜, 줄)
        self.warned = False

    def path(self, date=None):
        return self.out_dir / f"{self.prefix}_{date or time.strftime('%Y%m%d')}.csv"

    def write(self, row):
        self.pending.append((time.strftime("%Y%m%d"), row))
        self.flush()

    def flush(self):
        """보관 중인 줄을 날짜별 파일에 기록. 반환: 다 썼으면 True"""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        while self.pending:
            date, row = self.pending[0]
            p = self.path(date)
            try:
                new = not p.exists() or p.stat().st_size == 0
                with open(p, "a", newline="", encoding="utf-8-sig") as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(self.header)
                    w.writerow(row)
            except PermissionError:
                if not self.warned:
                    print(f"[경고] {p.name} 에 쓸 수 없음 (엑셀로 열려 있나요?) → 보관했다가 닫으면 이어서 기록")
                    self.warned = True
                return False
            self.pending.pop(0)
            self.warned = False
        return True


class EventRecorder:
    """
    행동 확정 순간 → 스냅샷(전체 화면 + 확대), 행동 종료 순간 → 날짜별 CSV에 한 줄
    저장:
      outputs/<prefix>_YYYYMMDD.csv            (같은 날은 이어서 기록)
      outputs/snapshots/YYYYMMDD/<세션>_<번호>_ID<n>_<행동>_<시각>.jpg (+ _crop.jpg)
    세션 = 프로그램을 실행한 시각(HHMMSS). 실행할 때마다 학생 ID가 새로 매겨지므로 세션으로 구분
    """
    HEADER = ["date", "session", "no", "person_id", "behavior", "start_time", "detect_time", "end_time",
              "duration_sec", "peak_x_threshold", "snapshot"]

    def __init__(self, clock, prefix):
        self.clock, self.prefix = clock, prefix
        self.session = time.strftime("%H%M%S")
        self.csv = DailyCsv(OUT_DIR, prefix, self.HEADER)
        self.open, self.n = {}, 0
        print(f"이벤트 기록: {self.csv.path()}  (세션 {self.session})")

    def on_start(self, pid, ev, frame, box):
        self.n += 1
        start_s, det_s = self.clock(ev["start_t"]), self.clock(ev["t"])
        date = time.strftime("%Y%m%d")
        snap_dir = OUT_DIR / "snapshots" / date
        snap_dir.mkdir(parents=True, exist_ok=True)
        name = f"{self.session}_{self.n:03d}_ID{pid}_{ev['label']}_{start_s.replace(':', '').replace('.', '')}"
        img = frame.copy()
        h, w = img.shape[:2]
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 255, 255), 3)
        text = (f"#{self.n} ID{pid} {ev['label']} | start {start_s} | "
                f"detected {det_s} (+{ev['t'] - ev['start_t']:.1f}s)")
        cv2.rectangle(img, (0, h - 34), (w, h), (0, 0, 0), -1)
        cv2.putText(img, text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        imwrite(snap_dir / f"{name}.jpg", img)
        # 학생 확대 (박스 + 여백 30%)
        bw, bh = x2 - x1, y2 - y1
        cx1, cy1 = max(0, int(x1 - bw * 0.3)), max(0, int(y1 - bh * 0.3))
        cx2, cy2 = min(w, int(x2 + bw * 0.3)), min(h, int(y2 + bh * 0.3))
        c = frame[cy1:cy2, cx1:cx2]
        if c.size:
            scale = max(1.0, 360 / c.shape[0])
            c = cv2.resize(c, None, fx=scale, fy=scale)
            cv2.putText(c, f"ID{pid} {ev['label']} {start_s}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 2, cv2.LINE_AA)
            imwrite(snap_dir / f"{name}_crop.jpg", c)
        self.open[(pid, ev["feature"])] = {"no": self.n, "label": ev["label"], "start": start_s, "detect": det_s,
                                           "date": date, "snapshot": f"snapshots/{date}/{name}.jpg"}

    def on_end(self, pid, e):
        rec = self.open.pop((pid, e["feature"]), None)
        if rec is None:
            return
        end_s = self.clock(e["end_t"])
        self.csv.write([rec["date"], self.session, rec["no"], pid, rec["label"], rec["start"], rec["detect"],
                        end_s, f"{e['duration']:.1f}", f"{e['peak']:.2f}", rec["snapshot"]])
        print(f"  └ #{rec['no']} ID{pid} {rec['label']} 종료  {rec['start']} ~ {end_s}  ({e['duration']:.1f}초)")

    def close(self):
        if not self.csv.flush():
            print(f"[경고] 파일이 잠겨 {len(self.csv.pending)}줄을 기록하지 못했습니다. 엑셀을 닫고 다시 실행하세요.")
            for _, row in self.csv.pending:
                print("   ", ",".join(map(str, row)))
        print(f"\n이벤트 기록: {self.csv.path()}  (이번 실행 {self.n}건, 세션 {self.session})")


def get_people(result):
    """추적 결과 → [(track_id, box, kp, conf)]. 추적 ID가 아직 없는 사람은 제외"""
    if result.boxes is None or result.keypoints is None or result.boxes.id is None:
        return []
    ids = result.boxes.id.int().cpu().tolist()
    boxes = result.boxes.xyxy.cpu().numpy()
    kps = result.keypoints.xy.cpu().numpy()
    confs = result.keypoints.conf
    confs = confs.cpu().numpy() if confs is not None else np.ones(kps.shape[:2])
    return list(zip(ids, boxes, kps, confs))


# ---------------------------------------------------------------- 그리기
def draw_person(frame, pid, box, kp, conf, out, det):
    color = STATUS_COLOR[out["status"]]
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if out["status"] == "alert" else 2)

    p = lambda i: tuple(int(v) for v in kp[i])
    if conf[LSH] > 0.5 and conf[RSH] > 0.5:
        cv2.line(frame, p(LSH), p(RSH), color, 2)
    for i in HEAD_KPS:
        if conf[i] > 0.5:
            cv2.circle(frame, p(i), 3, color, -1)

    # 라벨: ID, 상태, 횟수
    c = det.counts()
    if out["status"] == "calibrating":
        label = f"ID{pid} calib {out.get('calib_progress', 0) * 100:.0f}%"
    else:
        label = f"ID{pid} " + " ".join(f"{SHORT[k]}:{v}" for k, v in c.items())
    if out["active"]:
        label += "  !" + ",".join(out["active"])
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # 특징별 현재 변화량 / 임계값 (튜닝용) + 게이지 (박스 오른쪽, 빨간 선 = 임계값)
    unit = {"shoulder_roll": "deg", "bow": "", "lateral": ""}
    gx = x2 + 4
    for j, (k, dev) in enumerate(out["deviation"].items()):
        thr = out["threshold"][k]
        st = det.states[k]
        txt = f"{SHORT[k]} {dev:+.1f}{unit[k]} / {thr:.1f}" if k == "shoulder_roll" else f"{SHORT[k]} {dev:+.2f} / {thr:.2f}"
        cv2.putText(frame, txt, (x1 + 3, y2 + 16 + 16 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        ratio = float(np.clip(st.magnitude(dev) / (2 * thr), 0, 1))   # 2×임계값 = 꽉 찬 게이지
        gh = max(40, (y2 - y1) // 2)
        cv2.rectangle(frame, (gx, y1), (gx + 8, y1 + gh), (80, 80, 80), 1)
        cv2.rectangle(frame, (gx, y1 + gh - int(gh * ratio)), (gx + 8, y1 + gh), color, -1)
        cv2.line(frame, (gx - 2, y1 + gh // 2), (gx + 10, y1 + gh // 2), (0, 0, 255), 2)
        gx += 12
    if out["face_hidden"] and "bow" in det.states:
        cv2.putText(frame, "face hidden", (x1 + 3, y2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def draw_panel(frame, fps, n_people, dets, recent, now_s):
    lines = [f"{now_s}   FPS {fps:.1f}   people {n_people}   events {sum(d.total() for d in dets.values())}"]
    lines += [f"  {s}" for s in recent]
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (520, 16 + 22 * len(lines)), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, s in enumerate(lines):
        cv2.putText(frame, s, (16, 28 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255) if i == 0 else (120, 180, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------------- 메인
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="웹캠 번호 / 영상 경로 / tcp·http 스트림 주소")
    ap.add_argument("--model", default=str(MODEL_DIR / "yolo11n-pose.pt"),
                    help="멀리 있는 학생이 잘 안 잡히면 models/yolo11s-pose.pt")
    ap.add_argument("--imgsz", type=int, default=640, help="교실 전체를 볼 땐 640 이상 권장")
    ap.add_argument("--calib", type=float, default=3.0, help="기준 자세(문제 푸는 자세) 보정 시간(초)")
    ap.add_argument("--features", default="shoulder_roll",
                    help="감지 항목 (쉼표 구분): shoulder_roll, bow, lateral. 지금은 몸 기울기만 검증 중")
    ap.add_argument("--lean-dev", type=float, default=10.0, help="몸 기울기: 기준보다 몇 도 이상 기울어야 하는지")
    ap.add_argument("--lean-dur", type=float, default=1.0, help="몸 기울기: 몇 초 이상 유지돼야 1회로 셀지")
    ap.add_argument("--bow-dev", type=float, default=0.25, help="깊은 숙임: 기준보다 얼마나 더 숙여야 하는지 (어깨너비 대비)")
    ap.add_argument("--bow-dur", type=float, default=1.5, help="깊은 숙임: 몇 초 이상 숙여야 1회로 셀지")
    ap.add_argument("--forget", type=float, default=10.0, help="이 시간(초) 이상 안 보인 학생은 화면에서 제외")
    ap.add_argument("--no-save", action="store_true", help="스냅샷·이벤트 기록 끄기")
    ap.add_argument("--list-cams", action="store_true", help="연결된 카메라 번호 미리보기")
    args = ap.parse_args()

    if args.list_cams:
        list_cameras()
        return

    model = load_pose_model(Path(args.model))

    features = tuple(f.strip() for f in args.features.split(",") if f.strip())
    bad = [f for f in features if f not in ("shoulder_roll", "bow", "lateral")]
    if bad:
        raise SystemExit(f"알 수 없는 --features 항목: {bad}")
    print("감지 항목:", ", ".join(features))

    def new_detector():
        cfg = TiltConfig(calib_sec=args.calib, enabled=features)
        cfg.min_dev["shoulder_roll"] = args.lean_dev
        cfg.min_dur["shoulder_roll"] = args.lean_dur
        cfg.min_dev["bow"] = args.bow_dev
        cfg.min_dur["bow"] = args.bow_dur
        return TiltDetector(cfg)

    is_cam = args.source.isdigit()
    is_live = is_cam or args.source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://", "tcp://", "udp://"))
    cap = open_camera(int(args.source)) if is_cam else cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"소스를 열 수 없습니다: {args.source}")
    if is_cam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    reader = LatestFrameReader(cap) if is_live else None   # 실시간 소스는 최신 프레임만 처리
    seq = -1

    OUT_DIR.mkdir(exist_ok=True)
    t0_wall = time.time()

    def clock(t):
        """실시간: 실제 시각(시:분:초.1), 영상 파일: 영상 내 시간(분:초.1)"""
        if is_live:
            return time.strftime("%H:%M:%S", time.localtime(t0_wall + t)) + f".{int((t0_wall + t) % 1 * 10)}"
        return f"{int(t // 60):02d}:{t % 60:04.1f}"

    rec = None if args.no_save else EventRecorder(clock, "inclination")

    def finish(pid, ended):
        for e in ended:
            if rec:
                rec.on_end(pid, e)
            else:
                print(f"  └ ID{pid} {e['label']} 종료 ({e['duration']:.1f}초)")

    dets, last_seen = {}, {}          # 추적 ID → TiltDetector / 마지막으로 보인 시각
    recent = deque(maxlen=6)          # 화면 표시용 최근 이벤트
    win = "tilt  (q: quit, c: recalibrate, s: save)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    frame_idx, prev, t0 = 0, time.time(), time.time()
    try:
        while True:
            if reader:
                ok, frame, seq = reader.read(seq)
            else:
                ok, frame = cap.read()
            if not ok:
                break
            t = (time.time() - t0) if is_live else frame_idx / video_fps

            result = model.track(frame, imgsz=args.imgsz, persist=True, verbose=False,
                                 tracker="bytetrack.yaml")[0]
            people = get_people(result)

            show = frame.copy()
            seen, started = set(), []
            for pid, box, kp, conf in people:
                seen.add(pid)
                last_seen[pid] = t
                det = dets.setdefault(pid, new_detector())
                out = det.update(kp, conf, t)
                for ev in out["events"]:
                    msg = f"{clock(ev['start_t'])} ID{pid} {ev['label']}"
                    print(f"[EVENT] {msg} 시작 (확정 {clock(ev['t'])}, ID{pid} 누적 {det.total()}회)")
                    recent.appendleft(msg)
                    started.append((pid, ev, box))
                finish(pid, out["ended"])
                draw_person(show, pid, box, kp, conf, out, det)

            # 이번 프레임에 안 보인 학생: 진행 중 판정 초기화용으로 None 전달
            for pid, det in dets.items():
                if pid not in seen and pid in last_seen:
                    det.update(None, None, t)
            # 오래 안 보인 학생: 진행 중이던 행동은 마지막으로 보인 시각에 종료 처리
            for pid in [p for p, ts in last_seen.items() if t - ts > args.forget]:
                last_seen.pop(pid)
                finish(pid, dets[pid].close_open())

            now = time.time()
            fps = 1.0 / max(now - prev, 1e-6)
            prev = now
            draw_panel(show, fps, len(people), dets, recent, clock(t))
            if rec:   # 모든 학생을 그린 뒤 스냅샷 저장
                for pid, ev, box in started:
                    rec.on_start(pid, ev, show, box)
            cv2.imshow(win, show)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                for pid, d in dets.items():
                    finish(pid, d.close_open(t))   # 진행 중이던 행동은 지금 시각으로 종료 기록
                    d.reset()
                print("recalibrating all...")
            if key == ord("s"):
                name = OUT_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_frame.jpg"
                imwrite(name, show)
                print("saved", name)
            frame_idx += 1

    except KeyboardInterrupt:
        print("\n중단됨 (Ctrl+C)")
    finally:
        if reader:
            reader.release()
        else:
            cap.release()
        cv2.destroyAllWindows()

        # 종료 시점에 진행 중이던 행동도 기록
        for pid, d in dets.items():
            finish(pid, d.close_open())
        if rec:
            rec.close()

        print("\n=== 학생별 횟수 ===")
        for pid, d in sorted(dets.items()):
            if d.total() > 0:
                print(f"ID{pid}: {d.counts()}  total={d.total()}")


if __name__ == "__main__":
    main()
