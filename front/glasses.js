/* 안경 착용 판정과 벗기·쓰기 확정. back/sy-DL-main 의 test_glasses.py · glasses_transitions.py 를 옮김
 * 얼굴 찾기 YuNet → FaceAttribNet 특징 → 팀이 학습한 분류층(glasses_head). 모두 브라우저 안에서 계산 */
(function (root) {
  const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
  const SIZE = 640; // YuNet 입력 크기
  const FACE = 128; // FaceAttribNet 입력 크기
  // 쓰고 있다가 '벗음'으로 보려면 점수가 이 이하. 원본은 0.2 인데, 맨얼굴도 0.3 안팎이 나오는 경우가 있어 올림
  const REMOVAL_MAX = 0.4; // 벗음: 이 미만. 점수만으로는 흔들려서 손이 얼굴에 올라간 뒤에만 인정함 (update 의 handNear)
  const ON_MIN = 0.55; // 착용: 이 이상
  const BASE_WORN = 0.45; // 처음 상태: 가운데 점수가 이 이상이면 쓴 상태
  const FLAT_REMOVAL_MAX = 0.3; // 고개를 많이 숙였을 때

  let ort, detector, classifier, head;

  async function load() {
    if (classifier) return;
    ort = await import(`${ORT}ort.webgpu.min.mjs`);
    ort.env.wasm.wasmPaths = ORT;
    // GPU 가 되면 GPU(몇 배 빠름), 안 되면 CPU
    const open = (file) =>
      ort.InferenceSession.create(`models/${file}`, { executionProviders: navigator.gpu ? ["webgpu", "wasm"] : ["wasm"] });
    const [d, c, h] = await Promise.all([
      open("face_detection_yunet_2023mar.onnx"),
      open("face_attrib_net.onnx"),
      fetch("models/glasses_head.json").then((r) => r.json()),
    ]);
    detector = d;
    head = h;
    classifier = c;
  }

  const canvas = (w, h) => Object.assign(document.createElement("canvas"), { width: w, height: h });
  let detectCanvas, faceCanvas;

  /** 캔버스 → [1, 3, size, size]. bgr 이면 파랑·초록·빨강 순 */
  function tensor(ctx, size, bgr) {
    const { data } = ctx.getImageData(0, 0, size, size);
    const out = new Float32Array(3 * size * size);
    for (let i = 0; i < size * size; i++)
      for (let c = 0; c < 3; c++) out[c * size * size + i] = data[i * 4 + (bgr ? 2 - c : c)];
    return new ort.Tensor("float32", out, [1, 3, size, size]);
  }

  /** 가장 크게 보이는 얼굴 [left, top, right, bottom]. 없으면 null */
  async function findFace(source, w, h, side = SIZE) {
    detectCanvas ||= canvas(SIZE, SIZE);
    const ctx = detectCanvas.getContext("2d", { willReadFrequently: true });
    const s = side / Math.max(w, h);
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, SIZE, SIZE);
    ctx.drawImage(source, 0, 0, Math.round(w * s), Math.round(h * s));
    const out = await detector.run({ input: tensor(ctx, SIZE, true) });

    let best = null;
    for (const stride of [8, 16, 32]) {
      const cls = out[`cls_${stride}`].data, obj = out[`obj_${stride}`].data, box = out[`bbox_${stride}`].data, kps = out[`kps_${stride}`].data;
      const cols = SIZE / stride;
      for (let i = 0; i < cls.length; i++) {
        const score = Math.sqrt(Math.min(1, Math.max(0, cls[i])) * Math.min(1, Math.max(0, obj[i])));
        if (score < 0.7) continue; // 고개를 숙인 얼굴은 확실도가 낮아짐
        const bw = Math.exp(box[i * 4 + 2]) * stride, bh = Math.exp(box[i * 4 + 3]) * stride;
        const x = ((i % cols) + box[i * 4]) * stride - bw / 2, y = (Math.floor(i / cols) + box[i * 4 + 1]) * stride - bh / 2;
        const area = bw * bh;
        if (!best || area > best.area) {
          // 눈·눈·코·입·입 위치
          const points = [0, 1, 2, 3, 4].map((k) => [
            ((i % cols) + kps[i * 10 + 2 * k]) * stride,
            (Math.floor(i / cols) + kps[i * 10 + 2 * k + 1]) * stride,
          ]);
          best = { area, x, y, bw, bh, points };
        }
      }
    }
    // 화면을 거의 채운 얼굴은 더 작게 줄여야 잡히기도 함
    if (!best) return side > SIZE / 2 ? findFace(source, w, h, SIZE / 2) : null;
    const left = Math.max(0, Math.round(best.x / s)), top = Math.max(0, Math.round(best.y / s));
    const right = Math.min(w, Math.round((best.x + best.bw) / s)), bottom = Math.min(h, Math.round((best.y + best.bh) / s));
    if (left >= right || top >= bottom) return null;
    const found = [left, top, right, bottom];
    const mx = w * 0.04, my = h * 0.04; // 가장자리에 살짝 걸친 것은 허용
    const inside = best.x / s >= -mx && best.y / s >= -my && (best.x + best.bw) / s <= w + mx && (best.y + best.bh) / s <= h + my;
    found.clear = inside && frontal(best.points, best.bw);
    return found;
  }

  /** 정면 얼굴인지. 옆을 보면 두 눈이 가까워지고 코가 한쪽 눈으로 치우침 */
  function frontal([eyeA, eyeB, nose], width) {
    const dx = eyeB[0] - eyeA[0], dy = eyeB[1] - eyeA[1];
    const length2 = dx * dx + dy * dy;
    if (Math.sqrt(length2) < width * 0.2) return false;
    if (Math.abs((Math.atan2(dy, dx) * 180) / Math.PI) > 12 && Math.abs(Math.abs((Math.atan2(dy, dx) * 180) / Math.PI) - 180) > 12) return false; // 얼굴이 많이 갸웃하면 안경이 달라 보임
    const along = ((nose[0] - eyeA[0]) * dx + (nose[1] - eyeA[1]) * dy) / length2; // 두 눈 사이에서 코의 위치 (가운데 0.5)
    return along > 0.08 && along < 0.92; // 고개를 숙이면 코가 눈 쪽으로 몰리므로 넉넉히
  }

  /** 얼굴 영역을 FACE×FACE 검은 바탕 가운데에 맞춰 줄인 [1,3,FACE,FACE] (RGB 0~1).
   *  점수가 축소 방식에 민감해서 파이썬(cv2 선형 보간)과 같게 직접 계산 */
  function faceTensor(source, [left, top, right, bottom]) {
    const w = right - left, h = bottom - top, s = FACE / Math.max(w, h);
    const dw = Math.floor(w * s + 1e-9), dh = Math.floor(h * s + 1e-9); // cv2 처럼 버림
    faceCanvas ||= canvas(1, 1);
    faceCanvas.width = w;
    faceCanvas.height = h;
    const ctx = faceCanvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(source, left, top, w, h, 0, 0, w, h);
    const { data } = ctx.getImageData(0, 0, w, h);
    const out = new Float32Array(3 * FACE * FACE);
    const x0 = Math.floor((FACE - dw) / 2), y0 = Math.floor((FACE - dh) / 2);
    for (let y = 0; y < dh; y++) {
      const sy = Math.min(h - 1, Math.max(0, ((y + 0.5) * h) / dh - 0.5));
      const ya = Math.floor(sy), yb = Math.min(h - 1, ya + 1), fy = sy - ya;
      for (let x = 0; x < dw; x++) {
        const sx = Math.min(w - 1, Math.max(0, ((x + 0.5) * w) / dw - 0.5));
        const xa = Math.floor(sx), xb = Math.min(w - 1, xa + 1), fx = sx - xa;
        for (let c = 0; c < 3; c++) {
          const px = (xx, yy) => data[(yy * w + xx) * 4 + c];
          const v = (px(xa, ya) * (1 - fx) + px(xb, ya) * fx) * (1 - fy) + (px(xa, yb) * (1 - fx) + px(xb, yb) * fx) * fy;
          out[c * FACE * FACE + (y + y0) * FACE + x + x0] = Math.round(v) / 255;
        }
      }
    }
    return new ort.Tensor("float32", out, [1, 3, FACE, FACE]);
  }

  /** 얼굴 영역의 안경 착용 점수 0~1 */
  async function wearing(source, box) {
    const out = await classifier.run({ image: faceTensor(source, box) });

    const attrs = out.probability.data;
    const base = Math.max(attrs[2], attrs[4]);
    const p = Math.min(1 - 1e-6, Math.max(1e-6, base));
    const embedding = [...out["/Flatten_2_output_0"].data, ...out["/Flatten_4_output_0"].data];
    const features = [...embedding, Math.log(p / (1 - p))];
    let logit = features.reduce((sum, v, i) => sum + v * head.weights[i], head.bias);
    if (logit >= 0) {
      // 눈을 가린 것을 안경으로 보는 경우를 줄이는 보정
      const norm = Math.max(Math.hypot(...embedding), 1e-8);
      head.eye_cover_centers.forEach((center, k) => {
        const distance = Math.max(2 - 2 * center.reduce((sum, v, i) => sum + (v * embedding[i]) / norm, 0), 0);
        const nearby = Math.max(1 - distance / head.eye_cover_radius ** 2, 0) ** 2;
        logit -= nearby * (1 - 0.8 * base) * head.eye_cover_strengths[k];
      });
    }
    return 1 / (1 + Math.exp(-Math.min(60, Math.max(-60, logit))));
  }

  /** 지금 화면의 { score, box, clear }. 얼굴이 없으면 null. clear: 정면 얼굴이 온전히 보임 */
  async function read(source, w, h) {
    const box = await findFace(source, w, h);
    return box && { box, clear: box.clear, score: await wearing(source, box) };
  }

  /** 안경을 쓴 상태 ↔ 벗은 상태를 따라가며, 바뀐 것을 확정한다. update() → "glassesOff" | "glassesOn" | null
   *  - 처음 상태: 정면 얼굴 3번의 가운데 점수로 정함 (한 번의 오차로 뒤바뀌지 않게)
   *  - 벗기: 쓰고 있다가 점수가 분명히 낮아짐 / 쓰기: 벗고 있다가 점수가 분명히 높아짐
   *    → 두 가지는 번갈아서만 나오고, 애매한 점수(OFF_MAX~ON_MIN)는 세지 않음
   *  - 얼굴이 없거나 옆·가장자리면 판정하지 않고, 세던 것도 처음부터 */
  function createState() {
    let state = null, pending = null, times = [], first = [], handSeen = false;
    return {
      get wearing() {
        return state;
      },
      // handNear: 최근에 손이 얼굴 쪽으로 올라갔는지. 안경을 벗거나 쓸 때는 반드시 손이 올라가므로, 손 없이 점수만 바뀐 것은 오류로 보고 무시
      // handOn: 지금 손이 얼굴 쪽에 올라가 있는지. 손이 얼굴 앞에 있는 동안은 안경이 가려져 점수가 떨어지므로 판정하지 않고, 손을 내린 뒤의 점수로만 판정
      update(now, sample, handNear = true, handOn = false) {
        const reset = () => ((pending = null), (times = []), (handSeen = false), null);
        // 느린 기기에서는 확인 간격이 벌어지므로 넉넉히 잡음
        if (times.length && now - times[0] > 12000) reset();
        if (!sample || sample.clear === false) return reset();
        if (handOn) return null; // 손이 올라가 있는 동안은 세던 것을 멈추고(처음부터 다시 하지는 않음) 판단을 미룸
        const { score, box } = sample;
        if (state === null) {
          first.push(score);
          if (first.length >= 3) state = [...first].sort((a, b) => a - b)[1] >= BASE_WORN ? 1 : 0; // 알림 없음
          return null;
        }
        // 분명히 낮을 때만 '벗음', 분명히 높을 때만 '착용'
        const flat = box[3] - box[1] < 0.75 * (box[2] - box[0]); // 고개를 숙여 얼굴이 납작함
        const observed = score >= (flat ? ON_MIN - 0.07 : ON_MIN) ? 1 : score < REMOVAL_MAX ? 0 : null;
        if (observed === null) return reset();
        // 고개를 많이 숙여 얼굴이 납작하면 안경이 잘 안 보이므로 점수가 더 낮아야 '벗음'
        if (state === 1 && !observed && flat && score > FLAT_REMOVAL_MAX) return reset();
        if (observed === state) return reset();
        if (observed !== pending) (pending = observed), (times = [now]), (handSeen = false);
        else times.push(now);
        handSeen ||= handNear; // 바뀌기 시작한 때부터 확정될 때까지 한 번이라도 손이 올라가 있었으면 됨 (확인이 느려도 놓치지 않게)
        if (times.length < 2) return null; // 점수가 한 번 튄 것에 속지 않게 연속 2번
        if (!handSeen) return null; // 손이 올라간 적이 없으면 확정하지 않음 (손이 올라오면 그때 확정)
        state = observed;
        reset();
        return observed ? "glassesOn" : "glassesOff";
      },
    };
  }

  const api = { load, read, findFace, wearing, createState };
  if (typeof module !== "undefined") module.exports = api;
  else root.Glasses = api;
})(this);
