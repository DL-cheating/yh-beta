/* 행동 판정 (화면·카메라와 분리된 순수 로직)
 * 입력: MediaPipe Pose 의 랜드마크 33개(0~1 좌표) + 영상 크기 + 시각(ms)
 * 기준: 촬영 시작 직후의 바른 자세(calibrate)와 비교
 * 왼쪽/오른쪽은 응시자 본인 기준 (랜드마크 7·15 = 왼쪽, 8·16 = 오른쪽) */
(function (root) {
  const NOSE = 0, EAR_L = 7, EAR_R = 8, SH_L = 11, SH_R = 12, WR_L = 15, WR_R = 16;
  const HAND_L = [15, 17, 19, 21]; // 손목·새끼·검지·엄지
  const HAND_R = [16, 18, 20, 22];

  // hold: 이 시간 이상 계속되면 경고 1건
  const BEHAVIORS = {
    look: { label: "두리번거리기", hold: 700, card: true }, // card: 경고 카드를 띄우는 행동
    phone: { label: "휴대폰 사용", hold: 500, card: true },
    pass: { label: "물건 건네기", hold: 600, card: true },
    away: { label: "자리비움", hold: 1500 },
    tilt: { label: "몸 기울기 변화", hold: 900 },
    earL: { label: "왼쪽 귀", hold: 700 },
    earR: { label: "오른쪽 귀", hold: 700 },
    wrist: { label: "손목 책상 위 X", hold: 1500 },
  };
  const RELEASE = 600; // 이 시간 이상 정상으로 돌아와야 같은 행동을 다시 1건으로 셈

  const visible = (p) => !!p && (p.visibility ?? 1) > 0.5;
  const inFrame = (p) => visible(p) && p.x > 0 && p.x < 1 && p.y > 0 && p.y < 1;

  /** 한 프레임의 자세 값. 사람(코·어깨)이 안 보이면 null */
  function measure(lm, w, h) {
    if (!lm || !visible(lm[NOSE]) || !visible(lm[SH_L]) || !visible(lm[SH_R])) return null;
    const at = (i) => ({ x: lm[i].x * w, y: lm[i].y * h });
    const l = at(SH_L), r = at(SH_R), nose = at(NOSE), earL = at(EAR_L), earR = at(EAR_R);
    const width = Math.hypot(l.x - r.x, l.y - r.y) || 1;
    const touches = (hand, ear) =>
      hand.some((i) => visible(lm[i]) && Math.hypot(at(i).x - ear.x, at(i).y - ear.y) < width * 0.3);
    return {
      yaw: (nose.x - (earL.x + earR.x) / 2) / width, // 고개를 돌리면 코가 두 귀의 가운데에서 벗어남
      angle: (Math.atan((l.y - r.y) / (l.x - r.x || 1e-6)) * 180) / Math.PI, // 어깨선 기울기
      center: (l.x + r.x) / 2,
      width,
      earL: touches(HAND_L, earL),
      earR: touches(HAND_R, earR),
      wrists: inFrame(lm[WR_L]) && inFrame(lm[WR_R]),
      // 팔을 옆으로 뻗음: 손목이 몸 가운데에서 어깨너비보다 훨씬 멀리
      reach: [WR_L, WR_R].some((i) => visible(lm[i]) && Math.abs(at(i).x - (l.x + r.x) / 2) > width * 1.15),
    };
  }

  /** 여러 프레임의 가운데 값으로 기준 자세를 만듦. 사람이 거의 안 잡혔으면 null */
  function calibrate(samples) {
    const ok = samples.filter(Boolean);
    if (ok.length < 5) return null;
    const median = (key) => ok.map((s) => s[key]).sort((a, b) => a - b)[Math.floor(ok.length / 2)];
    return {
      yaw: median("yaw"),
      angle: median("angle"),
      center: median("center"),
      width: median("width"),
      // 처음부터 두 손목이 보였을 때만 '손목 책상 위 X' 를 판정
      wrists: ok.filter((s) => s.wrists).length > ok.length * 0.7,
    };
  }

  /** 지금 프레임에서 벗어난 행동들 */
  function conditions(m, base) {
    if (!m) return { away: true };
    return {
      look: Math.abs(m.yaw - base.yaw) > 0.12,
      tilt: Math.abs(m.angle - base.angle) > 10 || Math.abs(m.center - base.center) > base.width * 0.35,
      pass: m.reach,
      earL: m.earL,
      earR: m.earR,
      wrist: base.wrists && !m.wrists,
    };
  }

  /** 행동이 hold 이상 이어지면 한 번만 알림. update() → { started: [새 경고], active: [지금 경고 중] } */
  function createTracker(base) {
    const state = {};
    let last = null;
    return {
      // extra: 자세 밖에서 알아낸 것 { phone }
      update(m, now, extra = {}) {
        // 화면이 꺼졌다 켜지는 등 1초 넘게 끊기면 시간 재기를 처음부터
        if (last !== null && now - last > 1000) for (const k in state) delete state[k];
        last = now;
        const cond = { ...conditions(m, base), phone: !!extra.phone };
        const started = [];
        const active = [];
        for (const key in BEHAVIORS) {
          const s = (state[key] ||= { since: null, clear: null, on: false });
          // 자리를 비운 동안에는 다른 행동을 판정하지 않음
          if (cond[key]) {
            s.clear = null;
            s.since ??= now;
            if (!s.on && now - s.since >= BEHAVIORS[key].hold) {
              s.on = true;
              started.push(key);
            }
          } else {
            s.since = null;
            if (s.on) {
              s.clear ??= now;
              if (now - s.clear >= RELEASE) s.on = false;
            }
          }
          if (s.on && cond[key]) active.push(key);
        }
        return { started, active };
      },
    };
  }

  const api = { BEHAVIORS, measure, calibrate, createTracker };
  if (typeof module !== "undefined") module.exports = api;
  else root.Detector = api;
})(this);
