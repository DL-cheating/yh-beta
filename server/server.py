"""front 화면이 보낸 사진 한 장을 model/ 의 모델로 판정하는 서버. front 파일도 함께 내보낸다.

    python3.12 -m venv .venv && .venv/bin/pip install -r server/requirements.txt   # 처음 한 번
    .venv/bin/python server/server.py            # http://localhost:8000
    .venv/bin/python server/server.py --port 9000

POST /frame  본문 = JPEG 한 장 → {"keypoints": [[x, y, 확실도] 17개] | null, "earL", "earR"}
POST /record 본문 = 촬영 한 번의 행동 기록(JSON) → records/날짜_시각.csv 로 저장
사진과 영상은 저장하지 않는다. 남는 것은 닉네임과 행동 기록뿐이다.

- 자세: yolo11s-pose (COCO 17 관절). 화면에서 가장 크게 잡힌 한 사람만 본다.
- 귀: back/cj-dl-main 의 규칙을 가까운 웹캠에 맞게 완화
- 두리번·자리비움·몸 기울기는 관절만 돌려주고 front/detector.js 가 판정한다.
GET /ranking  records/ 의 총점을 높은 순으로 돌려줌
"""
import argparse
import csv
import datetime
import io
import json
import os
import socketserver
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")  # ultralytics 가 밖으로 접속하지 않게

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"
FRONT_DIR = ROOT / "front"
RECORD_DIR = ROOT / "records"
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
MAX_BODY = 5 * 1024 * 1024

NOSE, LEYE, REYE, LEAR, REAR, LSH, RSH, LELB, RELB, LWR, RWR = range(11)


# ------------------------------------------------------------------ 귀 만지기 규칙
def face_frame(kp, conf, th=0.4):
    """얼굴 폭과 얼굴 아래 방향. 판단할 수 없으면 (None, None)"""
    if conf[LEAR] >= th and conf[REAR] >= th:
        face_w = float(np.linalg.norm(kp[LEAR] - kp[REAR]))
    elif conf[LEYE] >= th and conf[REYE] >= th:
        face_w = 2.5 * float(np.linalg.norm(kp[LEYE] - kp[REYE]))
    else:
        return None, None
    down = np.array([0.0, 1.0])
    if conf[LEYE] >= th and conf[REYE] >= th and conf[NOSE] >= th:
        v = kp[NOSE] - (kp[LEYE] + kp[REYE]) / 2
        if np.linalg.norm(v) > 1e-3:
            down = v / np.linalg.norm(v)
    return face_w, down


def ear_point(kp, conf, ear, eye, th=0.4):
    """귀 위치. 손에 가려 안 보이면 같은 쪽 눈에서 추정"""
    if conf[ear] >= th:
        return kp[ear]
    face_w, down = face_frame(kp, conf, th)
    if conf[eye] < th or conf[NOSE] < th or face_w is None:
        return None
    side = np.array([-down[1], down[0]])
    if float((kp[eye] - kp[NOSE]) @ side) < 0:
        side = -side
    return kp[eye] + side * face_w * 0.3 + down * face_w * 0.1


def ear_score(kp, conf, left, th=0.4, near=0.55):
    """손이 대상 귀 근처에 있으면 True. left = 응시자 본인의 왼쪽"""
    ear = ear_point(kp, conf, LEAR if left else REAR, LEYE if left else REYE)
    other = ear_point(kp, conf, REAR if left else LEAR, REYE if left else LEYE)
    if ear is None or conf[LSH] < th or conf[RSH] < th:
        return False
    ref = float(np.linalg.norm(kp[LSH] - kp[RSH]))
    shoulder_y = float(kp[LSH][1] + kp[RSH][1]) / 2
    center = kp[NOSE] if conf[NOSE] >= th else ((ear + other) / 2 if other is not None else None)

    for wr, el in ((LWR, LELB), (RWR, RELB)):
        if conf[wr] < 0.25 or kp[wr][1] > shoulder_y + ref * 0.15:  # 손을 어깨 위로 올렸을 때만
            continue
        # 노트북 카메라에서는 팔꿈치가 화면 밖일 때가 많음 → 그러면 손목에서 바로 위를 손끝으로 봄
        tip = kp[wr] + (kp[wr] - kp[el]) * 0.45 if conf[el] >= 0.25 else kp[wr] - np.array([0.0, ref * 0.25])
        for p in (kp[wr], tip):
            if np.linalg.norm(p - ear) > ref * near:
                continue
            if other is not None and np.linalg.norm(p - other) < np.linalg.norm(p - ear):
                continue  # 반대쪽 귀에 더 가까움
            if center is not None:
                axis = ear - center
                if axis @ axis > 1.0 and float((p - center) @ axis) / float(axis @ axis) < 0.5:
                    continue  # 턱 괴기·코 만지기처럼 얼굴 가운데
            return True
    return False


# ------------------------------------------------------------------ 한 장 판정
class Detector:
    def __init__(self):
        if not (MODEL_DIR / "yolo11s-pose.pt").exists():
            raise SystemExit(f"모델 파일이 없습니다: {MODEL_DIR / 'yolo11s-pose.pt'}")
        self.pose = YOLO(str(MODEL_DIR / "yolo11s-pose.pt"))
        self.lock = threading.Lock()
        self.judge(Image.new("RGB", (640, 480)))  # 첫 요청이 느리지 않게 미리 한 번

    def judge(self, im):
        with self.lock:
            out = dict(keypoints=None, earL=False, earR=False)
            r = self.pose.predict(im, conf=0.5, device=DEVICE, verbose=False)[0]
            if r.boxes is None or len(r.boxes) == 0:
                return out
            boxes = r.boxes.xyxy.cpu().numpy()
            i = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
            kp = r.keypoints.xy[i].cpu().numpy()
            conf = r.keypoints.conf[i].cpu().numpy()
            out.update(
                keypoints=[[float(x) / im.width, float(y) / im.height, float(c)] for (x, y), c in zip(kp, conf)],
                earL=ear_score(kp, conf, left=True),
                earR=ear_score(kp, conf, left=False),
            )
            return out


def save_record(data):
    """행동 기록을 CSV 로 저장하고 파일 이름을 돌려줌. 정해 둔 항목(닉네임·시각·행동·점수)만 씀"""
    def cell(v):  # 엑셀이 수식으로 읽지 않게
        v = str(v)[:40]
        return "'" + v if v[:1] in ("=", "+", "-", "@") else v

    rows = [(cell(a["time"]), cell(a["label"]), int(a["points"])) for a in data["alerts"]]
    nickname = cell(data.get("nickname", ""))
    RECORD_DIR.mkdir(exist_ok=True)
    name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".csv"
    with open(RECORD_DIR / name, "x", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["닉네임", nickname])
        w.writerow(["감지 시간", "행동", "점수"])
        w.writerows(rows)
        w.writerow(["촬영 시간 " + cell(data["length"]), "총점", sum(r[2] for r in rows)])
    return name


def ranking():
    """records/ 의 기록을 총점이 높은 순으로. 같은 점수는 같은 순위"""
    rows = []
    for path in RECORD_DIR.glob("*.csv"):
        try:
            with open(path, newline="", encoding="utf-8-sig") as fp:
                lines = list(csv.reader(fp))
            first, last = lines[0], lines[-1]
            assert last[1] == "총점"
            nickname = first[1] if first[0] == "닉네임" else ""  # 닉네임을 받기 전의 기록은 비어 있음
            rows.append({"file": path.name, "nickname": nickname, "total": int(last[2])})
        except (OSError, ValueError, IndexError, AssertionError):
            continue  # 형식이 다른 파일은 건너뜀
    rows.sort(key=lambda r: r["file"])
    rows.sort(key=lambda r: r["total"], reverse=True)
    for i, row in enumerate(rows):
        row["rank"] = rows[i - 1]["rank"] if i and rows[i - 1]["total"] == row["total"] else i + 1
    return rows


class Handler(SimpleHTTPRequestHandler):
    detector = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONT_DIR), **kwargs)

    def log_message(self, fmt, *args):
        pass

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")  # 고친 화면이 바로 보이게
        super().end_headers()

    def do_GET(self):
        if self.path == "/":  # 첫 화면은 온보딩
            self.send_response(302)
            self.send_header("Location", "onboarding.html")
            return self.end_headers()
        if self.path == "/health":
            return self.reply(200, {"ok": True, "device": DEVICE})
        if self.path == "/ranking":
            return self.reply(200, ranking())
        super().do_GET()

    def do_POST(self):
        if self.path == "/record":
            return self.record()
        if self.path != "/frame":
            return self.reply(404, {"error": "not found"})
        # 다른 사이트의 화면이 이 서버를 쓰지 못하게 (image/jpeg 는 브라우저가 먼저 허락을 물어봄)
        if self.headers.get("Content-Type") != "image/jpeg":
            return self.reply(415, {"error": "image/jpeg only"})
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_BODY:
            return self.reply(413, {"error": "bad size"})
        try:
            im = Image.open(io.BytesIO(self.rfile.read(length))).convert("RGB")
        except Exception:
            return self.reply(400, {"error": "bad image"})
        self.reply(200, self.detector.judge(im))

    def record(self):
        if self.headers.get("Content-Type") != "application/json":
            return self.reply(415, {"error": "json only"})
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_BODY:
            return self.reply(413, {"error": "bad size"})
        try:
            name = save_record(json.loads(self.rfile.read(length)))
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"기록 저장 실패: {e!r}", flush=True)
            return self.reply(400, {"error": "bad record"})
        self.reply(200, {"file": name})


class Server(ThreadingHTTPServer):
    def server_bind(self):  # 기본 구현의 호스트 이름 조회(macOS 에서 30초 넘게 걸리기도 함)를 건너뜀
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    print("모델 불러오는 중…", flush=True)
    Handler.detector = Detector()
    httpd = Server((a.host, a.port), Handler)
    print(f"http://localhost:{a.port} 에서 열어주세요 (장치: {DEVICE})", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
