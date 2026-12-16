/* 행동 판정 (화면·카메라와 분리된 순수 로직)
 * 입력: 서버가 준 COCO 관절 17개([x, y, 확실도], x·y 는 0~1) + 영상 크기 + 시각(ms)
 * 두리번·자리비움·몸 기울기는 여기서 촬영 시작 직후의 바른 자세(calibrate)와 비교해 판정하고,
 * 귀는 서버의 판정을 그대로 받음
 * 왼쪽/오른쪽은 응시자 본인 기준 */
(function (root) {
  const NOSE = 0, EAR_L = 3, EAR_R = 4, SH_L = 5, SH_R = 6;

  // hold: 이 시간 이상 계속되면 경고 1건
  // weight: 점수 가중치 (1회 = 1점 × weight, 없으면 1)
  const BEHAVIORS = {
    look: { label: "두리번거리기", hold: 700, card: true }, // card: 경고 카드를 띄우는 행동
    away: { label: "자리비움", card: true, hold: 1500, weight: 10 },
    tilt: { label: "몸 기울기 변화", card: true, hold: 900 },
    earL: { label: "왼쪽 귀", card: true, hold: 700 },
    earR: { label: "오른쪽 귀", card: true, hold: 700 },
  };
  const GAP = 300; // 이보다 짧게 끊긴 건 이어진 것으로 봄 (관절을 한두 장면 놓쳐도 다시 세지 않게)
  const RELEASE = 600; // 이 시간 이상 정상으로 돌아와야 같은 행동을 다시 1건으로 셈

  const visible = (p) => !!p && p[2] > 0.5;

  /** 한 프레임의 자세 값. 사람(코·어깨)이 안 보이면 null */
  function measure(kp, w, h) {
    if (!kp || !visible(kp[NOSE]) || !visible(kp[SH_L]) || !visible(kp[SH_R])) return null;
    const at = (i) => ({ x: kp[i][0] * w, y: kp[i][1] * h });
    const l = at(SH_L), r = at(SH_R), nose = at(NOSE), earL = at(EAR_L), earR = at(EAR_R);
    const width = Math.hypot(l.x - r.x, l.y - r.y) || 1;
    const center = (l.x + r.x) / 2;
    return {
      yaw: (nose.x - (earL.x + earR.x) / 2) / width, // 고개를 돌리면 코가 두 귀의 가운데에서 벗어남
      ears: visible(kp[EAR_L]) + visible(kp[EAR_R]), // 많이 돌리면 한쪽 귀가 안 보임
      angle: (Math.atan((l.y - r.y) / (l.x - r.x || 1e-6)) * 180) / Math.PI, // 어깨선 기울기
      center,
      width,
    };
  }

  /** 여러 프레임의 가운데 값으로 기준 자세를 만듦. 사람이 거의 안 잡혔으면 null */
  function calibrate(samples) {
    const ok = samples.filter(Boolean);
    if (ok.length < 5) return null;
    const median = (key) => ok.map((s) => s[key]).sort((a, b) => a - b)[Math.floor(ok.length / 2)];
    return {
      yaw: median("yaw"),
      ears: median("ears"),
      angle: median("angle"),
      center: median("center"),
      width: median("width"),
    };
  }

  /** 지금 프레임에서 벗어난 행동들 */
  function conditions(m, base) {
    // 뒤에 있는 다른 사람만 작게 잡힌 것도 자리를 비운 것
    if (!m || m.width < base.width * 0.5) return { away: true };
    return {
      look: Math.abs(m.yaw - base.yaw) > 0.12 || (base.ears === 2 && m.ears === 1),
      tilt: Math.abs(m.angle - base.angle) > 8 || Math.abs(m.center - base.center) > base.width * 0.25,
    };
  }

  /** 행동이 hold 이상 이어지면 한 번만 알림. update() → { started: [새 경고], active: [지금 경고 중] } */
  function createTracker(base) {
    const state = {};
    let last = null;
    return {
      // extra: 서버가 판정한 것 { earL, earR }
      update(m, now, extra = {}) {
        // 화면이 꺼졌다 켜지는 등 1초 넘게 끊기면 시간 재기를 처음부터
        if (last !== null && now - last > 1000) for (const k in state) delete state[k];
        last = now;
        const cond = { ...conditions(m, base), ...extra };
        const started = [];
        const active = [];
        for (const key in BEHAVIORS) {
          const s = (state[key] ||= { since: null, miss: null, clear: null, on: false });
          // 자리를 비운 동안에는 다른 행동을 판정하지 않음
          if (cond[key]) {
            s.miss = s.clear = null;
            s.since ??= now;
            if (!s.on && now - s.since >= BEHAVIORS[key].hold) {
              s.on = true;
              started.push(key);
            }
          } else {
            s.miss ??= now;
            if (now - s.miss >= GAP) s.since = null;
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

  /** 행동 key 가 count 번 일어났을 때의 점수 */
  const points = (key, count) => count * (BEHAVIORS[key].weight ?? 1);

  const api = { BEHAVIORS, points, measure, calibrate, createTracker };
  if (typeof module !== "undefined") module.exports = api;
  else root.Detector = api;
})(this);
