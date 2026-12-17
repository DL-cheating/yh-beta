/* 행동 판정 (화면·카메라와 분리된 순수 로직)
 * 입력: COCO 순서의 관절 17개([x, y, 확실도], x·y 는 0~1) + 영상 크기 + 시각(ms)
 * MediaPipe Pose 의 33개 랜드마크는 toKeypoints() 로 바꾸고, 귀 만지기는 ears() 가 33개에서 바로 판정
 * 두리번·자리비움·몸 기울기는 촬영 시작 직후의 바른 자세(calibrate)와 비교
 * 왼쪽/오른쪽은 응시자 본인 기준 */
(function (root) {
  const NOSE = 0, EAR_L = 3, EAR_R = 4, SH_L = 5, SH_R = 6;

  // 둔감 정도. 1 = 기준, 크면 더 크게·더 오래 해야 인정, 작으면 쉽게 인정 (숫자 하나로 모든 자세 행동에 적용)
  const DULL = 0.8;
  const DULL_MOVE = 1.05; // 몸 기울기의 각도 기준만 따로 (조금만 움직여도 잡혀서 더 둔하게)
  const DULL_EAR = 1.2 / 1.1 / 1.2 / 1.05 / 1.05; // 손이 귀에서 이 거리(어깨 너비의 약 67%) 안일 때 (귀 범위 확대) // 귀 만지기: 손이 귀에 얼마나 가까워야 하는지 (클수록 가까워야 함)
  const PITCH_LIMIT = 0.5; // 고개 위아래: 화면 아래 "위아래" 값(처음 자세와의 차이)의 절댓값이 이를 넘으면 두리번거리기
  const YAW_LIMIT = 0.12; // 고개 좌우: 이 값(절댓값)을 넘으면 두리번거리기. 시험지를 보려고 돌리는 정도는 넘기고 옆을 보는 것만 잡도록
  const DULL_LOOK = DULL_MOVE * 0.95 * 0.95 * 0.9 * 0.8 * 0.8 * 0.9; // 두리번(고개) 각도: 직전보다 10% 더 민감하게

  const FRONT_MIN = 0.3; // 코에서 귀 쪽으로 이만큼 이상 간 손만 귀·안경으로 봄 (귀 = 1, 코 = 0, 안경테 = 0.3~0.6)
  const BIG = 1.5; // 몸 기울기: 큰 기울기만 잡도록 좌우 기울기·이동 기준에 곱함 (앞으로 숙임에는 안 곱함)
  const LEAN_IN = 1.5; // 어깨 너비가 처음의 이 배수를 넘으면 앞으로 크게 숙인 것

  // hold: 이 시간 이상 계속되면 경고 1건
  // gap: 이보다 짧게 끊긴 건 이어진 것으로 봄 (없으면 아래 GAP)
  // weight: 점수 가중치 (1회 = 1점 × weight, 없으면 1)
  const BEHAVIORS = {
    look: { label: "두리번거리기", hold: 500, gap: 600, release: 700, card: false }, // card: 경고 카드를 띄우는 행동 · release: 아래 RELEASE 대신
    away: { label: "자리비움", card: true, hold: 3750, weight: 10 },
    tilt: { label: "몸 기울기 변화", card: false, hold: 1350 },
    earL: { label: "왼쪽 귀", card: false, hold: 2475 },
    earR: { label: "오른쪽 귀", card: false, hold: 2475 },
    glassesOff: { label: "안경 벗기", card: true }, // 안경은 glasses.js 가 확정하므로 hold 없음
    glassesOn: { label: "안경 쓰기", card: true },
  };
  const GAP = 300; // 이보다 짧게 끊긴 건 이어진 것으로 봄 (관절을 한두 장면 놓쳐도 다시 세지 않게)
  const RELEASE = 600; // 이 시간 이상 정상으로 돌아와야 같은 행동을 다시 1건으로 셈

  const visible = (p) => !!p && p[2] > 0.5;

  // COCO 17개에 해당하는 MediaPipe 번호
  const FROM_MEDIAPIPE = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
  const toKeypoints = (lm) => (lm ? FROM_MEDIAPIPE.map((i) => [lm[i].x, lm[i].y, lm[i].visibility ?? 1]) : null);

  /** 손을 귀에 댔는지. { earL, earR } (응시자 본인 기준) */
  function ears(lm, w, h) {
    const out = { earL: false, earR: false };
    const seen = (i, min = 0.5) => (lm[i].visibility ?? 1) > min;
    if (!lm || !seen(11, 0.4) || !seen(12, 0.4)) return out;
    const at = (i) => [lm[i].x * w, lm[i].y * h];
    const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
    const ref = dist(at(11), at(12));
    const shoulderY = (at(11)[1] + at(12)[1]) / 2;
    const nose = at(0);
    // 손을 이 높이 위로 올렸을 때만. 고개를 숙이면 귀가 내려오므로 귀 바로 아래까지는 인정
    const lowest = Math.max(shoulderY + ref * 0.15, Math.max(at(7)[1], at(8)[1]) + ref * 0.4);

    // [손목, 팔꿈치, 검지]  → 손끝 위치
    const hands = [[15, 13, 19], [16, 14, 20]].flatMap(([wr, el, tip]) => {
      if (!seen(wr, 0.25) || at(wr)[1] > lowest) return [];
      // 손목은 턱 괴기·머리 넘기기에서도 귀 근처라 쓰지 않고, 손끝만 봄
      if (seen(tip)) return [at(tip)];
      if (seen(el, 0.25)) return [at(wr).map((v, i) => v + (v - at(el)[i]) * 0.45)];
      return [[at(wr)[0], at(wr)[1] - ref * 0.25]];
    });

    // 고개를 숙이면 귀 위치가 흔들리고 손이 얼굴 앞에서 가려져, 숙인 만큼 거리 기준을 넓힘
    const bow = (nose[1] - (at(7)[1] + at(8)[1]) / 2) / ref;
    const reach = (ref * 0.55) / DULL_EAR * (bow > 0.12 ? 1.4 : 1);

    for (const [key, ear, other] of [["earL", at(7), at(8)], ["earR", at(8), at(7)]]) {
      const axis = [ear[0] - nose[0], ear[1] - nose[1]];
      const length2 = axis[0] ** 2 + axis[1] ** 2;
      out[key] = hands.some(
        (p) =>
          dist(p, ear) <= reach &&
          // 귀 높이의 손만: 머리를 넘기는 손(귀 위)과 턱을 괸 손(귀 아래)은 제외
          p[1] >= ear[1] - ref * 0.22 &&
          p[1] <= ear[1] + ref * (bow > 0.12 ? 0.33 : 0.22) &&
          dist(p, ear) <= dist(p, other) && // 반대쪽 귀에 더 가까우면 제외
          // 코 만지기처럼 얼굴 가운데 손은 제외. 안경(귀보다 조금 앞, 눈 옆)은 귀에 포함
          (length2 <= 1 || ((p[0] - nose[0]) * axis[0] + (p[1] - nose[1]) * axis[1]) / length2 >= FRONT_MIN)
      );
    }
    return out;
  }

  /** 한 프레임의 자세 값. 사람이 아예 인식되지 않으면 null.
   *  사람은 있는데 어깨가 안 보이면 { partial: true } */
  function measure(kp, w, h) {
    if (!kp) return null;
    if (!visible(kp[SH_L]) || !visible(kp[SH_R])) return { partial: true };
    const at = (i) => ({ x: kp[i][0] * w, y: kp[i][1] * h });
    const l = at(SH_L), r = at(SH_R), nose = at(NOSE), earL = at(EAR_L), earR = at(EAR_R);
    const width = Math.hypot(l.x - r.x, l.y - r.y) || 1;
    const slope = (a, b) => (Math.atan((a.y - b.y) / (a.x - b.x || 1e-6)) * 180) / Math.PI;
    const shoulderY = (l.y + r.y) / 2;
    const handUp = [9, 10].some((i) => visible(kp[i]) && kp[i][1] * h < shoulderY - width * 0.05); // 턱 괴기 등 손이 어깨 위
    const face = kp[NOSE][2] > 0.3; // 코가 안 보이면 완전히 돌렸거나 숙인 것
    return {
      yaw: face ? (nose.x - (earL.x + earR.x) / 2) / width : null, // 좌우로 돌리면 코가 두 귀의 가운데에서 벗어남
      // 어깨 가운데 대비 코의 위치: 몸이 통째로 옮겨 가도 같이 움직이니 변하지 않고, 고개만 돌리면 변함 (귀 위치 추정이 코를 따라 움직여도 잡힘)
      noseX: face ? (nose.x - (l.x + r.x) / 2) / width : null,
      pitch: face ? (nose.y - (earL.y + earR.y) / 2) / width : null, // 위아래: 숙이면 코가 귀보다 내려감
      roll: visible(kp[EAR_L]) && visible(kp[EAR_R]) ? slope(earL, earR) : null, // 고개 갸웃 (몸 기울기 오인 방지용)
      handUp,
      ears: visible(kp[EAR_L]) + visible(kp[EAR_R]), // 많이 돌리면 한쪽 귀가 안 보임
      angle: slope(l, r), // 어깨선 기울기
      center: (l.x + r.x) / 2,
      width,
      frame: width / w, // 어깨 너비가 화면 너비의 몇 배인지 (멀수록 작음)
    };
  }

  /** 여러 프레임의 가운데 값으로 기준 자세를 만듦. 사람이 거의 안 잡혔으면 null */
  function calibrate(samples) {
    const ok = samples.filter((s) => s && !s.partial);
    if (ok.length < 5) return null;
    const median = (key) => {
      const values = ok.map((s) => s[key]).filter((v) => v !== null).sort((a, b) => a - b);
      return values.length ? values[Math.floor(values.length / 2)] : null;
    };
    return {
      yaw: median("yaw"),
      noseX: median("noseX"),
      roll: median("roll"),
      pitch: median("pitch"),
      ears: median("ears"),
      angle: median("angle"),
      center: median("center"),
      width: median("width"),
      frame: median("frame"),
    };
  }

  /** 지금 프레임에서 벗어난 행동들 */
  function conditions(m, base, looking) {
    if (!m) return { away: true }; // 사람 자체가 인식되지 않을 때만
    if (m.partial) return {};
    // 얼굴 각도가 처음 자세에서 벗어났는지. 이미 두리번 중이면 더 돌아와야 끝남 (경계에서 흔들려 여러 번 세지 않게)
    const k = (looking ? 0.65 : 1) * DULL_LOOK;
    // 카메라에서 멀면 같은 각도도 화면에서는 조금만 움직이므로 좌우 기준을 낮춤 (어깨가 화면의 40% 이하일 때부터, 최대 40%까지)
    const far = Math.min(1, Math.max(0.6, base.frame / 0.4));
    const moved = (key, limit) => m[key] !== null && base[key] !== null && Math.abs(m[key] - base[key]) > limit * k;
    // 턱을 괴거나 고개를 갸웃하면 어깨도 같이 움직이므로 몸 기울기 기준을 넓힘
    const headRolled = m.roll !== null && base.roll !== null && Math.abs(m.roll - base.roll) > 8;
    // 몸 기울기는 거리에 따라: 멀면 같은 움직임도 화면에서 작아 기준을 낮추고(최대 40%), 가까우면 높임(최대 30%). 어깨가 화면의 40%일 때가 기준
    const range = Math.min(1.3, Math.max(0.6, base.frame / 0.4));
    const farExtra = 1 - 0.15 * Math.min(1, Math.max(0, (0.4 - base.frame) / 0.15)); // 멀수록 15%까지 더 민감 (화면의 25% 이하에서 최대)
    const relax = (m.handUp || headRolled ? 1.6 : 1) * range * farExtra * 1.1 * 1.2 * 1.1; // 직전보다 10% 더 둔하게
    return {
      look:
        (m.yaw === null && base.yaw !== null) ||
        // 좌우: 화면 아래에 보이는 "고개 좌우" 값(처음 자세와의 차이)의 절댓값이 YAW_LIMIT 을 넘으면. 이미 두리번 중이면 더 돌아와야 끝남
        (m.yaw !== null && base.yaw !== null && Math.abs(m.yaw - base.yaw) > YAW_LIMIT * (looking ? 0.65 : 1)) ||
        (m.pitch !== null && base.pitch !== null && Math.abs(m.pitch - base.pitch) > PITCH_LIMIT * (looking ? 0.65 : 1)) || // 위아래
        false,
      tilt:
        Math.abs(m.angle - base.angle) > 8 * DULL_MOVE * relax * BIG ||
        Math.abs(m.center - base.center) > base.width * 0.25 * DULL_MOVE * relax * BIG ||
        m.width > base.width * (1 + (LEAN_IN - 1) * relax), // 앞으로 크게 숙이면 카메라에 가까워져 어깨가 넓어 보임
    };
  }

  /** 행동이 hold 이상 이어지면 한 번만 알림. update() → { started: [새 경고], active: [지금 경고 중] } */
  function createTracker(base) {
    const state = {};
    let last = null;
    return {
      // extra: ears() 의 결과 { earL, earR }
      update(m, now, extra = {}) {
        // 화면이 꺼졌다 켜지는 등 1초 넘게 끊기면 시간 재기를 처음부터
        if (last !== null && now - last > 1000) for (const k in state) delete state[k];
        last = now;
        const cond = { ...conditions(m, base, state.look?.on || state.look?.since != null), ...extra }; // 이미 세는 중이면 기준을 조금 느슨하게
        const started = [];
        const active = [];
        for (const key in BEHAVIORS) {
          const s = (state[key] ||= { since: null, miss: null, clear: null, on: false });
          // 자리를 비운 동안에는 다른 행동을 판정하지 않음
          if (cond[key]) {
            s.miss = s.clear = null;
            s.since ??= now;
            if (!s.on && now - s.since >= BEHAVIORS[key].hold * DULL) {
              s.on = true;
              started.push(key);
            }
          } else {
            s.miss ??= now;
            if (now - s.miss >= (BEHAVIORS[key].gap ?? GAP)) s.since = null;
            if (s.on) {
              s.clear ??= now;
              if (now - s.clear >= (BEHAVIORS[key].release ?? RELEASE)) s.on = false;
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

  const api = { BEHAVIORS, points, toKeypoints, ears, measure, calibrate, createTracker };
  if (typeof module !== "undefined") module.exports = api;
  else root.Detector = api;
})(this);
