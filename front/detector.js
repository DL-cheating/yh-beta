/* 행동 판정 (화면·카메라와 분리된 순수 로직)
 * 입력: COCO 순서의 관절 17개([x, y, 확실도], x·y 는 0~1) + 영상 크기 + 시각(ms)
 * MediaPipe Pose 의 33개 랜드마크는 toKeypoints() 로 바꾸고, 귀 만지기는 ears() 가 33개에서 바로 판정
 * 두리번·자리비움·몸 기울기는 촬영 시작 직후의 바른 자세(calibrate)와 비교
 * 왼쪽/오른쪽은 응시자 본인 기준 */
(function (root) {
  const NOSE = 0, EAR_L = 3, EAR_R = 4, SH_L = 5, SH_R = 6;

  // 둔감 정도. 1 = 기준, 크면 더 크게·더 오래 해야 인정, 작으면 쉽게 인정 (숫자 하나로 모든 자세 행동에 적용)
  const DULL = 0.8;

  // hold: 이 시간 이상 계속되면 경고 1건
  // weight: 점수 가중치 (1회 = 1점 × weight, 없으면 1)
  const BEHAVIORS = {
    look: { label: "두리번거리기", hold: 1650, release: 1500, card: true }, // card: 경고 카드를 띄우는 행동 · release: 아래 RELEASE 대신
    away: { label: "자리비움", card: true, hold: 2475, weight: 10 },
    tilt: { label: "몸 기울기 변화", card: true, hold: 1485 },
    earL: { label: "왼쪽 귀", card: true, hold: 1155 },
    earR: { label: "오른쪽 귀", card: true, hold: 1155 },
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

    // [손목, 팔꿈치, 검지]
    const hands = [[15, 13, 19], [16, 14, 20]].flatMap(([wr, el, tip]) => {
      if (!seen(wr, 0.25) || at(wr)[1] > shoulderY + ref * 0.15) return []; // 손을 어깨 위로 올렸을 때만
      const points = [at(wr)];
      if (seen(tip)) points.push(at(tip));
      else if (seen(el, 0.25)) points.push(at(wr).map((v, i) => v + (v - at(el)[i]) * 0.45));
      else points.push([at(wr)[0], at(wr)[1] - ref * 0.25]);
      return points;
    });

    for (const [key, ear, other] of [["earL", at(7), at(8)], ["earR", at(8), at(7)]]) {
      const axis = [ear[0] - nose[0], ear[1] - nose[1]];
      const length2 = axis[0] ** 2 + axis[1] ** 2;
      out[key] = hands.some(
        (p) =>
          dist(p, ear) <= (ref * 0.55) / DULL &&
          dist(p, ear) <= dist(p, other) && // 반대쪽 귀에 더 가까우면 제외
          // 턱 괴기·코 만지기처럼 얼굴 가운데 손은 제외
          (length2 <= 1 || ((p[0] - nose[0]) * axis[0] + (p[1] - nose[1]) * axis[1]) / length2 >= 0.5)
      );
    }
    return out;
  }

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
  function conditions(m, base, looking) {
    // 뒤에 있는 다른 사람만 작게 잡힌 것도 자리를 비운 것
    if (!m || m.width < (base.width * 0.5) / DULL) return { away: true };
    return {
      // 이미 두리번 중이면 더 많이 돌아와야 끝남 (경계에서 흔들려 여러 번 세지 않게)
      // 귀는 머리카락·안경·손에도 잠깐 가려지므로, 고개도 어느 정도 돌아갔을 때만 인정
      look: Math.abs(m.yaw - base.yaw) > (looking ? 0.11 : 0.17) * DULL || (base.ears === 2 && m.ears === 1 && Math.abs(m.yaw - base.yaw) > 0.1 * DULL),
      tilt: Math.abs(m.angle - base.angle) > 8 * DULL || Math.abs(m.center - base.center) > base.width * 0.25 * DULL,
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
        const cond = { ...conditions(m, base, state.look?.on), ...extra };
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
            if (now - s.miss >= GAP) s.since = null;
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
