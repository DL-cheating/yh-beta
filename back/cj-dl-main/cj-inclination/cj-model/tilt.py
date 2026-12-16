"""
몸 기울기 변화 감지 모듈 (YOLO-pose 키포인트 기반, 학습 불필요)

전제: 카메라는 교실 앞 벽 높은 곳(시계 위치)에서 학생들을 내려다봄
      평소 자세 = 고개를 숙이고 문제를 푸는 자세

흐름: 키포인트 → 머리 키포인트별 '어깨 대비 높이'(어깨 너비로 정규화)
      → 처음 N초로 개인 기준값 보정 (문제 푸는 자세가 기준)
      → 기준보다 더 많이 숙였는지 / 몸을 기울였는지 판단
      → 지속시간 + 히스테리시스 상태머신으로 '횟수' 집계

위에서 내려다보는 카메라 특성:
  - 깊게 숙이면 코·눈이 머리에 가려져 안 보임 → '얼굴 가림'도 깊은 숙임 증거로 사용
  - 보이는 키포인트 조합이 프레임마다 바뀌어도 값이 튀지 않도록
    키포인트마다 따로 기준값을 두고, '기준 대비 변화량'의 평균을 사용

cv2/torch 의존성이 없어서 다른 모델(왼쪽·오른쪽 귀 만지기)과 병합할 때 그대로 import 가능.
※ predict.py가 이 파일을 import 하므로 병합 시 반드시 함께 포함할 것.
"""
import math
from dataclasses import dataclass, field

import numpy as np

# COCO 17 keypoints 인덱스 (YOLO-pose 기본)
NOSE, LEYE, REYE, LEAR, REAR, LSH, RSH = 0, 1, 2, 3, 4, 5, 6
HEAD_KPS = (NOSE, LEYE, REYE, LEAR, REAR)
FACE_KPS = (NOSE, LEYE, REYE)

# 특징 → (변화량 음수일 때 이름, 양수일 때 이름). 좌/우는 학생 본인 기준
FEATURE_LABELS = {
    "bow":           ("bow_deep", "head_up"),      # 머리 높이 (어깨 대비)
    "shoulder_roll": ("lean_right", "lean_left"),  # 어깨 기울기 (몸 좌우 기울임)
    "lateral":       ("shift_right", "shift_left"),# 머리가 어깨 중심에서 좌우로 이동
}


@dataclass
class TiltConfig:
    kp_conf: float = 0.5          # 이 신뢰도 이상인 키포인트만 사용
    face_hidden_conf: float = 0.3 # 코·두 눈이 모두 이 값 미만이면 '얼굴 가림'
    ema_alpha: float = 0.4        # 스무딩 (작을수록 부드럽지만 반응 느림)
    calib_sec: float = 3.0        # 기준 자세(문제 푸는 자세) 보정 시간(초)
    z_th: float = 3.0             # 기준 흔들림(std)의 몇 배를 넘으면 이상으로 볼지

    # 기준 대비 최소 변화량 (std가 아주 작을 때 과민 반응 방지)
    min_dev: dict = field(default_factory=lambda: {
        "bow": 0.25,             # 어깨 너비의 25%만큼 머리가 더 내려감
        "shoulder_roll": 10.0,   # 도
        "lateral": 0.25,         # 어깨 너비 대비
    })
    # 이 시간(초) 이상 지속돼야 1회. 필기하며 잠깐 숙이는 건 무시하도록 bow는 길게
    min_dur: dict = field(default_factory=lambda: {
        "bow": 1.5, "shoulder_roll": 1.0, "lateral": 1.0,
    })
    # 어느 방향만 셀지: "neg"(음수만), "pos"(양수만), "both"
    #   bow는 '더 숙임'(음수)만. 고개 드는 건(칠판·시계 보기) 정상이라 안 셈
    sided: dict = field(default_factory=lambda: {
        "bow": "neg", "shoulder_roll": "both", "lateral": "both",
    })
    enabled: tuple = ("bow", "shoulder_roll", "lateral")

    release_ratio: float = 0.7    # 임계값의 이 비율 아래로 돌아와야 정상 복귀
    face_hidden_as_bow: bool = True  # 보정 땐 얼굴이 보였는데 지금 가려지면 깊은 숙임으로 판단
    adapt_rate: float = 0.002     # 정상 상태일 때 기준값을 아주 천천히 갱신 (장시간 자세 변화 대응)
    lost_reset_sec: float = 1.0   # 이 시간 이상 사람을 놓치면 진행 중이던 판정 초기화


def extract_raw(kp: np.ndarray, conf: np.ndarray, cfg: TiltConfig):
    """
    kp: (17,2) 픽셀 좌표, conf: (17,)
    반환: (raw dict, face_hidden) / 어깨가 안 보이면 (None, False)
      raw 키: "v{i}" 머리 키포인트 i의 어깨 위 높이 / 어깨너비
              "h{i}" 머리 키포인트 i의 어깨 중심 대비 좌우 위치 / 어깨너비
              "roll" 어깨선 각도(도)
    """
    if min(conf[LSH], conf[RSH]) < cfg.kp_conf:
        return None, False
    ls, rs = kp[LSH], kp[RSH]
    mid = (ls + rs) / 2
    sw = float(np.linalg.norm(ls - rs))
    if sw < 1e-3:
        return None, False

    # 이미지 y는 아래로 증가. 정면에서 보면 학생의 왼쪽 어깨가 화면 오른쪽
    raw = {"roll": math.degrees(math.atan2(ls[1] - rs[1], ls[0] - rs[0]))}
    for i in HEAD_KPS:
        if conf[i] >= cfg.kp_conf:
            raw[f"v{i}"] = float((mid[1] - kp[i][1]) / sw)
            raw[f"h{i}"] = float((kp[i][0] - mid[0]) / sw)
    face_hidden = all(conf[i] < cfg.face_hidden_conf for i in FACE_KPS)
    return raw, face_hidden


class _FeatureState:
    """특징 하나에 대한 NORMAL/ALERT 상태머신"""

    def __init__(self, sided="both"):
        self.sided = sided
        self.state = "NORMAL"
        self.over_since = None
        self.count = 0
        self.direction = 0
        self.alert_start = None   # 행동이 실제로 시작된 시각 (임계값을 처음 넘은 순간)
        self.peak = 0.0           # 행동 중 최대 강도 (임계값 대비 배수)

    def magnitude(self, dev):
        if self.sided == "neg":
            return -dev
        if self.sided == "pos":
            return dev
        return abs(dev)

    def step(self, dev, th, t, min_dur, release_ratio):
        """반환: 'start'(행동 확정·카운트) / 'end'(정상 복귀) / None"""
        mag = self.magnitude(dev)
        if self.state == "NORMAL":
            if mag > th:
                if self.over_since is None:
                    self.over_since = t
                if t - self.over_since >= min_dur:
                    self.state = "ALERT"
                    self.count += 1
                    self.direction = -1 if dev < 0 else 1
                    self.alert_start = self.over_since
                    self.peak = mag / th
                    return "start"
            else:
                self.over_since = None
        else:
            self.peak = max(self.peak, mag / th)
            if mag < th * release_ratio:
                self.state, self.over_since = "NORMAL", None
                return "end"
        return None


class TiltDetector:
    """학생 1명당 1개 사용 (추적 ID별로 생성)"""

    def __init__(self, cfg: TiltConfig = None):
        self.cfg = cfg or TiltConfig()
        self.reset()

    def reset(self):
        """기준 자세 재보정 (카운트도 초기화)"""
        self.calib_buf, self.calib_start = {}, None
        self.calib_face_visible = 0
        self.calib_frames = 0
        self.base, self.std = None, None
        self.face_in_base = False
        self.ema = {}
        self.states = {k: _FeatureState(self.cfg.sided.get(k, "both")) for k in self.cfg.enabled}
        self.last_seen = None

    @property
    def calibrated(self):
        return self.base is not None

    # ---- 기준 대비 변화량 계산 ---------------------------------------------
    def _avg_dev(self, raw, prefix):
        """보이는 머리 키포인트들의 '기준 대비 변화량' 평균 (+ 사용한 키 목록, 평균 std)"""
        keys = [f"{prefix}{i}" for i in HEAD_KPS if f"{prefix}{i}" in raw and f"{prefix}{i}" in self.base]
        if not keys:
            return None, [], None
        dev = float(np.mean([raw[k] - self.base[k] for k in keys]))
        std = float(np.mean([self.std[k] for k in keys]))
        return dev, keys, std

    def _deviations(self, raw, face_hidden):
        """특징별 (변화량, 임계값, 기여한 raw 키들)"""
        cfg, out = self.cfg, {}
        if "bow" in cfg.enabled:
            dev, keys, std = self._avg_dev(raw, "v")
            th = max(cfg.z_th * std, cfg.min_dev["bow"]) if std is not None else cfg.min_dev["bow"]
            if face_hidden and cfg.face_hidden_as_bow and self.face_in_base:
                # 보정 땐 얼굴이 보였는데 지금은 가려짐 → 깊게 숙인 것으로 간주
                dev = min(dev if dev is not None else 0.0, -2.0 * th)
            if dev is not None:
                out["bow"] = (dev, th, keys)
        if "lateral" in cfg.enabled:
            dev, keys, std = self._avg_dev(raw, "h")
            if dev is not None:
                out["lateral"] = (dev, max(cfg.z_th * std, cfg.min_dev["lateral"]), keys)
        if "shoulder_roll" in cfg.enabled and "roll" in self.base:
            dev = (raw["roll"] - self.base["roll"] + 180.0) % 360.0 - 180.0   # ±180° 경계 넘김 보정
            out["shoulder_roll"] = (dev, max(cfg.z_th * self.std["roll"], cfg.min_dev["shoulder_roll"]), ["roll"])
        return out

    # ---- 메인 --------------------------------------------------------------
    def update(self, kp, conf, t: float):
        """
        한 프레임 처리. t는 초 단위 시간(실시간: time.time() 기반, 영상: frame_idx / fps)
        반환 dict:
          status: 'no_person' | 'calibrating' | 'normal' | 'alert'
          deviation / threshold: 특징별 기준 대비 변화량과 임계값
          events: 이번 프레임에 새로 확정된 행동
                  [{feature, label, start_t(시작 시각), t(확정 시각)}]
          ended:  이번 프레임에 끝난 행동
                  [{feature, label, start_t, end_t, duration(초), peak(최대 강도, 임계값 배수)}]
          counts: 누적 횟수, active: 진행 중인 행동, face_hidden: 얼굴 가림 여부
        """
        cfg = self.cfg
        out = {"status": "no_person", "deviation": {}, "threshold": {}, "events": [], "ended": [],
               "counts": self.counts(), "active": [], "face_hidden": False}

        raw = None
        if kp is not None:
            raw, face_hidden = extract_raw(np.asarray(kp), np.asarray(conf), cfg)
        if raw is None:
            if self.last_seen is not None and t - self.last_seen > cfg.lost_reset_sec:
                for s in self.states.values():
                    s.over_since = None
            return out
        self.last_seen = t
        out["face_hidden"] = face_hidden

        # 1) 기준 자세 보정 (문제 푸는 자세)
        if not self.calibrated:
            if self.calib_start is None:
                self.calib_start = t
            for k, v in raw.items():
                self.calib_buf.setdefault(k, []).append(v)
            self.calib_frames += 1
            self.calib_face_visible += int(not face_hidden)
            out["status"] = "calibrating"
            out["calib_progress"] = min(1.0, (t - self.calib_start) / cfg.calib_sec)
            if t - self.calib_start >= cfg.calib_sec:
                # 보정 시간의 절반 이상 보인 키포인트만 기준으로 채택
                need = max(3, self.calib_frames // 2)
                buf = {k: v for k, v in self.calib_buf.items() if len(v) >= need}
                self.base = {k: float(np.median(v)) for k, v in buf.items()}
                self.std = {k: float(np.std(v)) for k, v in buf.items()}
                self.face_in_base = self.calib_face_visible >= self.calib_frames * 0.7
            return out

        # 2) 기준 대비 변화량 + 스무딩 → 3) 상태머신
        any_alert = False
        for k, (dev, th, keys) in self._deviations(raw, face_hidden).items():
            self.ema[k] = dev if k not in self.ema else cfg.ema_alpha * dev + (1 - cfg.ema_alpha) * self.ema[k]
            d = self.ema[k]
            out["deviation"][k], out["threshold"][k] = d, th
            st = self.states[k]
            ev = st.step(d, th, t, cfg.min_dur[k], cfg.release_ratio)
            if ev == "start":
                out["events"].append({"feature": k, "label": self.label(k, st.direction),
                                      "start_t": st.alert_start, "t": t})
            elif ev == "end":
                out["ended"].append(self._ended(k, st, t))
            any_alert |= st.state == "ALERT"

            # 정상 범위 안에서 조용히 있을 때만 기준값을 천천히 따라가게 함
            if cfg.adapt_rate > 0 and st.state == "NORMAL" and abs(d) < th * 0.5:
                for rk in keys:
                    if rk in raw:
                        diff = raw[rk] - self.base[rk]
                        if rk == "roll":
                            diff = (diff + 180.0) % 360.0 - 180.0
                        self.base[rk] += cfg.adapt_rate * diff

        out["status"] = "alert" if any_alert else "normal"
        out["counts"] = self.counts()
        out["active"] = [self.label(k, s.direction) for k, s in self.states.items() if s.state == "ALERT"]
        return out

    def _ended(self, k, st, end_t):
        return {"feature": k, "label": self.label(k, st.direction), "start_t": st.alert_start,
                "end_t": end_t, "duration": end_t - st.alert_start, "peak": st.peak}

    def close_open(self, end_t=None):
        """진행 중인 행동을 강제로 종료 처리 (프로그램 종료·학생이 화면에서 사라졌을 때)
        end_t를 안 주면 마지막으로 보인 시각으로 종료"""
        end_t = end_t if end_t is not None else self.last_seen
        ended = []
        for k, st in self.states.items():
            if st.state == "ALERT" and end_t is not None:
                ended.append(self._ended(k, st, end_t))
                st.state, st.over_since = "NORMAL", None
        return ended

    @staticmethod
    def label(k, direction):
        neg, pos = FEATURE_LABELS[k]
        return neg if direction < 0 else pos

    def counts(self):
        return {k: s.count for k, s in self.states.items()}

    def total(self):
        return sum(s.count for s in self.states.values())
