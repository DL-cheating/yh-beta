"""
왼쪽 귀(안경) 만지기 감지 - 공통 모듈 (collect.py / predict.py 가 함께 사용)

★ 학습 데이터(collect.py)와 예측(predict.py)에서 머리 영역을 '똑같이' 잘라야 정확도가 나오므로
  자르는 규칙(head_crop_box)은 반드시 이 파일 하나만 사용할 것.

좌/우 기준: 학생 본인 기준. COCO 키포인트의 left = 사람의 왼쪽
           (카메라를 마주 보면 학생의 왼쪽 귀는 화면 오른쪽에 보임)
"""
import os
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_OBSENSOR", "0")
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "fflags;nobuffer|flags;low_delay")

import csv
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"
DATA_DIR = BASE / "cj-data"
IMG_DIR = DATA_DIR / "images"      # 클래스별 하위 폴더 (normal/, left_ear/)
YOLO_DIR = DATA_DIR / "yolo"       # train.py가 만드는 YOLO 분류용 train/val 분할
OUT_DIR = BASE / "outputs"

# COCO 17 keypoints
NOSE, LEYE, REYE, LEAR, REAR, LSH, RSH, LELB, RELB, LWR, RWR = range(11)
HEAD_KPS = (NOSE, LEYE, REYE, LEAR, REAR)

# 감지 대상 (오른쪽 귀 폴더에서는 이 5줄만 rightear / right_ear / REAR, LEAR / REYE, LEYE 로 바꾸면 됨)
LOG_PREFIX = "leftear"            # 날짜별 기록 파일 이름: outputs/leftear_YYYYMMDD.csv
TARGET_CLASS = "left_ear"
TARGET_EAR, OTHER_EAR = LEAR, REAR
TARGET_EYE, OTHER_EYE = LEYE, REYE


# ------------------------------------------------------------------ 모델·영상
def load_yolo(path: Path):
    """models/ 에 가중치가 없으면 공식 가중치를 받아 models/ 로 옮김"""
    from ultralytics import YOLO
    path = Path(path)
    if not path.exists():
        MODEL_DIR.mkdir(exist_ok=True)
        YOLO(path.name)
        shutil.move(path.name, path)
    return YOLO(str(path))


def open_source(source: str):
    """웹캠 번호 / 영상 경로 / tcp·http 스트림 → (cap, is_live)"""
    is_cam = source.isdigit()
    is_live = is_cam or source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://", "tcp://", "udp://"))
    if is_cam:
        for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
            cap = cv2.VideoCapture(int(source), backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                break
            cap.release()
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"소스를 열 수 없습니다: {source}")
    return cap, is_live


class LatestFrameReader:
    """별도 스레드에서 계속 읽고 '가장 최신 프레임'만 보관 (실시간 지연 방지)"""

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


class FrameSource:
    """실시간이면 최신 프레임만, 영상 파일이면 순서대로 읽음. read() → (ok, frame, t초)"""

    def __init__(self, source: str):
        self.cap, self.is_live = open_source(source)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.reader = LatestFrameReader(self.cap) if self.is_live else None
        self.seq, self.idx, self.t0 = -1, 0, time.time()
        self.t0_wall = time.time()

    def read(self):
        if self.reader:
            ok, frame, self.seq = self.reader.read(self.seq)
            t = time.time() - self.t0
        else:
            ok, frame = self.cap.read()
            t = self.idx / self.fps
        self.idx += 1
        return ok, frame, t

    def clock(self, t):
        """실시간: 실제 시각(시:분:초.1) / 영상 파일: 영상 내 시간(분:초.1)"""
        if self.is_live:
            w = self.t0_wall + t
            return time.strftime("%H:%M:%S", time.localtime(w)) + f".{int(w % 1 * 10)}"
        return f"{int(t // 60):02d}:{t % 60:04.1f}"

    def release(self):
        if self.reader:
            self.reader.release()
        else:
            self.cap.release()


def imwrite(path: Path, img) -> bool:
    """한글 경로에서도 저장되는 imwrite (cv2.imwrite는 Windows 한글 경로에서 조용히 실패)"""
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if ok:
        buf.tofile(str(path))
    return ok


def get_people(result):
    """YOLO-pose 추적 결과 → [(track_id, box, kp(17,2), conf(17,))]"""
    if result.boxes is None or result.keypoints is None or result.boxes.id is None:
        return []
    ids = result.boxes.id.int().cpu().tolist()
    boxes = result.boxes.xyxy.cpu().numpy()
    kps = result.keypoints.xy.cpu().numpy()
    confs = result.keypoints.conf
    confs = confs.cpu().numpy() if confs is not None else np.ones(kps.shape[:2])
    return list(zip(ids, boxes, kps, confs))


# ------------------------------------------------------------------ 머리 영역 자르기
def _scale_ref(kp, conf, th):
    """크기 기준(어깨 너비에 해당하는 길이). 어깨 → 두 귀 → 두 눈 순서로 대체"""
    if conf[LSH] >= th and conf[RSH] >= th:
        return float(np.linalg.norm(kp[LSH] - kp[RSH]))
    if conf[LEAR] >= th and conf[REAR] >= th:
        return 2.2 * float(np.linalg.norm(kp[LEAR] - kp[REAR]))
    if conf[LEYE] >= th and conf[REYE] >= th:
        return 4.5 * float(np.linalg.norm(kp[LEYE] - kp[REYE]))
    return None


def head_crop_box(kp, conf, img_w, img_h, th=0.4, scale=1.5):
    """
    머리 + 귀 옆으로 올라온 손까지 들어오는 정사각형 영역 (x1, y1, x2, y2) / 실패 시 None
      한 변 = 어깨 너비 × scale, 중심 = 보이는 머리 키포인트 평균에서 약간 아래(턱·손 포함)
    """
    head = [i for i in HEAD_KPS if conf[i] >= th]
    ref = _scale_ref(kp, conf, th)
    if not head or ref is None or ref < 8:
        return None
    cx, cy = np.mean([kp[i] for i in head], axis=0)
    side = ref * scale
    cy += side * 0.12
    x1, y1 = int(cx - side / 2), int(cy - side / 2)
    x2, y2 = int(cx + side / 2), int(cy + side / 2)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    return x1, y1, x2, y2


def crop(frame, box, size=224):
    """잘라서 정사각형으로 패딩 후 size×size 로 맞춤 (가장자리에서 잘려도 비율 유지)"""
    x1, y1, x2, y2 = box
    c = frame[y1:y2, x1:x2]
    h, w = c.shape[:2]
    s = max(h, w)
    pad = cv2.copyMakeBorder(c, (s - h) // 2, s - h - (s - h) // 2, (s - w) // 2, s - w - (s - w) // 2,
                             cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return cv2.resize(pad, (size, size))


# ------------------------------------------------------------------ 규칙 기반 점수
def ear_point(kp, conf, ear, eye, th=0.4):
    """
    귀 위치. 손에 가려 귀가 안 보이면 같은 쪽 눈에서 추정:
      얼굴 옆 방향(아래 방향에 수직, 코→눈 쪽)으로 얼굴 폭의 30% + 아래로 10% (귀는 눈보다 살짝 아래)
    """
    if conf[ear] >= th:
        return kp[ear]
    if conf[eye] < th or conf[NOSE] < th:
        return None
    face_w, down = face_frame(kp, conf, th)
    if face_w is None:
        return None
    side = np.array([-down[1], down[0]])
    if float((kp[eye] - kp[NOSE]) @ side) < 0:
        side = -side
    return kp[eye] + side * face_w * 0.3 + down * face_w * 0.1


def target_ear_point(kp, conf, th=0.4):
    return ear_point(kp, conf, TARGET_EAR, TARGET_EYE, th)


def other_ear_point(kp, conf, th=0.4):
    return ear_point(kp, conf, OTHER_EAR, OTHER_EYE, th)


HAND_EXT = 0.45   # 손 길이 ≈ 전완(팔꿈치~손목) 길이의 45% → 손끝 추정용


def hand_points(kp, conf, wrist_th=0.25):
    """
    손 위치 후보: [(손목, 손끝 추정)] (손별)
      포즈 모델의 '손목' 점은 귀를 만질 때 귀보다 손 길이만큼 아래에 있으므로
      팔꿈치→손목 방향으로 연장해 손끝 위치를 추정. 손목은 얼굴 근처에서 신뢰도가 낮아져 임계값을 낮춤
    """
    pts = []
    for wr, el in ((LWR, LELB), (RWR, RELB)):
        if conf[wr] < wrist_th:
            continue
        tip = kp[wr] + (kp[wr] - kp[el]) * HAND_EXT if conf[el] >= wrist_th else None
        pts.append((kp[wr], tip))
    return pts


def face_frame(kp, conf, th=0.4):
    """얼굴 폭(px)과 얼굴 아래 방향 단위벡터(눈 중심→코). 판단 불가 시 (None, None)"""
    if conf[LEAR] >= th and conf[REAR] >= th:
        face_w = float(np.linalg.norm(kp[LEAR] - kp[REAR]))
    elif conf[LEYE] >= th and conf[REYE] >= th:
        face_w = 2.5 * float(np.linalg.norm(kp[LEYE] - kp[REYE]))   # 얼굴 폭 ≈ 눈 간격 × 2.5
    else:
        return None, None
    down = np.array([0.0, 1.0])
    if conf[LEYE] >= th and conf[REYE] >= th and conf[NOSE] >= th:
        v = kp[NOSE] - (kp[LEYE] + kp[REYE]) / 2
        n = float(np.linalg.norm(v))
        if n > 1e-3:
            down = v / n
    return face_w, down


def mouth_point(kp, conf, th=0.4):
    """입 위치 추정: 코에서 얼굴 아래 방향으로 얼굴 폭의 40%만큼"""
    face_w, down = face_frame(kp, conf, th)
    if conf[NOSE] < th or face_w is None:
        return None
    return kp[NOSE] + down * face_w * 0.4


def rule_score(kp, conf, th=0.4, near=0.3):
    """
    손(손목 또는 추정 손끝)이 대상 귀 근처에 있으면 1에 가까운 점수 (0~1)
      거리 = min(손 위치 ↔ 대상 귀) / 어깨 너비
      near 이하 → 1, 2×near 이상 → 0, 사이는 선형
      반대쪽 귀에 더 가까운 손은 제외 (오른쪽 귀 만지기를 왼쪽으로 오인 방지)
    반환: (score, 거리, 디버그 dict) / 판단 불가 시 score=None
      디버그: ear(대상 귀 좌표), hands([(손목, 손끝)]), best(가장 가까운 손 위치), reason(판단 불가·0점 이유)
    """
    ear = target_ear_point(kp, conf, th)
    other = other_ear_point(kp, conf, th)
    ref = _scale_ref(kp, conf, th)
    hands = hand_points(kp, conf)
    dbg = {"ear": ear, "hands": hands, "best": None, "reason": "", "mouth": None}
    if ear is None or ref is None:
        dbg["reason"] = "no ear" if ear is None else "no scale"
        return None, None, dbg
    if not hands:
        dbg["reason"] = "no wrist"
        return 0.0, None, dbg
    # 얼굴 중심 → 대상 귀 방향 축. 손이 이 축에서 절반 이상 귀 쪽에 있어야 인정
    # (턱 괴기·코 만지기처럼 얼굴 가운데 손은 제외)
    center = kp[NOSE] if conf[NOSE] >= th else ((ear + other) / 2 if other is not None else None)
    axis = (ear - center) if center is not None else None
    axis_len2 = float(axis @ axis) if axis is not None else 0.0
    mouth = mouth_point(kp, conf, th)
    dbg["mouth"] = mouth
    face_w, down = face_frame(kp, conf, th)

    best_d, best_p = None, None
    for wrist, tip in hands:
        for p in (wrist, tip):
            if p is None:
                continue
            d_t = float(np.linalg.norm(p - ear))
            if other is not None and float(np.linalg.norm(p - other)) < d_t:
                continue
            if axis_len2 > 1.0 and float((p - center) @ axis) / axis_len2 < 0.5:
                continue
            if mouth is not None and float(np.linalg.norm(p - mouth)) < d_t:   # 입에 더 가까우면 제외
                continue
            # 귀 높이보다 얼굴 아래쪽으로 얼굴 폭의 33% 넘게 내려간 손은 볼·입·턱 → 제외
            if face_w and float((p - ear) @ down) / face_w > 0.33:
                continue
            if best_d is None or d_t < best_d:
                best_d, best_p = d_t, p
    if best_d is None:
        dbg["reason"] = "hand not on ear side"
        return 0.0, None, dbg
    d = best_d / ref
    dbg["best"] = best_p
    return float(np.clip((2 * near - d) / near, 0, 1)), d, dbg


# ------------------------------------------------------------------ 횟수 집계 상태머신
class TouchCounter:
    """
    학생 1명의 '만지는 중' 점수(0~1)를 받아 횟수를 셈
      EMA 스무딩 → on_th 이상이 min_dur 초 지속되면 1회 → off_th 아래로 내려와야 종료
    이벤트 형식은 cj-inclination(tilt.py)과 동일 → 병합 시 EventRecorder 그대로 공용
    """

    def __init__(self, label=TARGET_CLASS, on_th=0.6, off_th=0.4, min_dur=0.5, alpha=0.5, lost_sec=1.0):
        self.label, self.on_th, self.off_th = label, on_th, off_th
        self.min_dur, self.alpha, self.lost_sec = min_dur, alpha, lost_sec
        self.p, self.state, self.over_since = None, "NORMAL", None
        self.count, self.alert_start, self.peak, self.last_seen = 0, None, 0.0, None

    def update(self, score, t):
        """score None = 이번 프레임 판단 불가(사람 안 보임 등). 반환 dict: p, events, ended"""
        out = {"p": self.p, "events": [], "ended": []}
        if score is None:
            if self.last_seen is not None and t - self.last_seen > self.lost_sec:
                self.over_since = None
            return out
        self.last_seen = t
        self.p = score if self.p is None else self.alpha * score + (1 - self.alpha) * self.p
        out["p"] = self.p
        if self.state == "NORMAL":
            if self.p >= self.on_th:
                self.over_since = self.over_since if self.over_since is not None else t
                if t - self.over_since >= self.min_dur:
                    self.state, self.count = "ALERT", self.count + 1
                    self.alert_start, self.peak = self.over_since, self.p
                    out["events"].append({"feature": self.label, "label": self.label,
                                          "start_t": self.alert_start, "t": t})
            else:
                self.over_since = None
        else:
            self.peak = max(self.peak, self.p)
            if self.p < self.off_th:
                self.state, self.over_since = "NORMAL", None
                out["ended"].append(self._ended(t))
        return out

    def _ended(self, end_t):
        return {"feature": self.label, "label": self.label, "start_t": self.alert_start,
                "end_t": end_t, "duration": end_t - self.alert_start, "peak": self.peak}

    def close_open(self, end_t=None):
        end_t = end_t if end_t is not None else self.last_seen
        if self.state == "ALERT" and end_t is not None:
            self.state, self.over_since = "NORMAL", None
            return [self._ended(end_t)]
        return []


# ------------------------------------------------------------------ 증거 기록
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
              "duration_sec", "peak", "snapshot"]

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
        c = crop(frame, (x1, y1, x2, y2), size=320)
        cv2.putText(c, f"ID{pid} {ev['label']} {start_s}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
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
