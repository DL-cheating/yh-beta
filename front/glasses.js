/* 안경 착용 판정과 벗기·쓰기 확정. back/sy-DL-main 의 test_glasses.py · glasses_transitions.py 를 옮김
 * 얼굴 찾기 YuNet → FaceAttribNet 특징 → 팀이 학습한 분류층(glasses_head). 모두 브라우저 안에서 계산 */
(function (root) {
  const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
  const SIZE = 640; // YuNet 입력 크기
  const FACE = 128; // FaceAttribNet 입력 크기
  // 쓰고 있다가 '벗음'으로 보려면 점수가 이 이하. 원본은 0.2 인데, 맨얼굴도 0.3 안팎이 나오는 경우가 있어 올림
  const REMOVAL_MAX = 0.35;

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
      const cls = out[`cls_${stride}`].data, obj = out[`obj_${stride}`].data, box = out[`bbox_${stride}`].data;
      const cols = SIZE / stride;
      for (let i = 0; i < cls.length; i++) {
        const score = Math.sqrt(Math.min(1, Math.max(0, cls[i])) * Math.min(1, Math.max(0, obj[i])));
        if (score < 0.85) continue;
        const bw = Math.exp(box[i * 4 + 2]) * stride, bh = Math.exp(box[i * 4 + 3]) * stride;
        const x = ((i % cols) + box[i * 4]) * stride - bw / 2, y = (Math.floor(i / cols) + box[i * 4 + 1]) * stride - bh / 2;
        const area = bw * bh;
        if (!best || area > best.area) best = { area, x, y, bw, bh };
      }
    }
    // 화면을 거의 채운 얼굴은 더 작게 줄여야 잡히기도 함
    if (!best) return side > SIZE / 2 ? findFace(source, w, h, SIZE / 2) : null;
    const left = Math.max(0, Math.round(best.x / s)), top = Math.max(0, Math.round(best.y / s));
    const right = Math.min(w, Math.round((best.x + best.bw) / s)), bottom = Math.min(h, Math.round((best.y + best.bh) / s));
    return left < right && top < bottom ? [left, top, right, bottom] : null;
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

  /** 지금 화면의 { score, box }. 얼굴이 없으면 null */
  async function read(source, w, h) {
    const box = await findFace(source, w, h);
    return box && { box, score: await wearing(source, box) };
  }

  /** 같은 상태가 세 번(sampleMs 간격) 관찰돼야 벗기·쓰기로 확정. update() → "glassesOff" | "glassesOn" | null */
  function createState(sampleMs = 500) {
    let state = null, pending = null, times = [];
    return {
      get wearing() {
        return state;
      },
      update(now, sample) {
        // 느린 기기에서는 확인 간격이 벌어지므로 넉넉히 잡음
        if (times.length && now - times[0] > 12000) (pending = null), (times = []);
        if (!sample) return null;
        const { score, box } = sample;
        if (state === null) {
          // 처음에 분명하게 보인 상태가 기준 (알림 없음)
          if (score <= REMOVAL_MAX || score >= 0.6) state = score >= 0.5 ? 1 : 0;
          return null;
        }
        const observed = score >= 0.5 ? 1 : 0;
        // 약한 '미착용'은 안경테나 눈이 가려졌을 때가 많음
        if (state === 1 && !observed && score > REMOVAL_MAX) return null;
        // 고개를 많이 숙여 얼굴이 납작해지면 벗었다고 보지 않음
        if (state === 1 && !observed && box[3] - box[1] < 0.75 * (box[2] - box[0])) return null;
        if (observed === state) return (pending = null), (times = []), null;
        if (observed !== pending) (pending = observed), (times = [now]);
        else times.push(now);
        if (times.length < 4) return null;
        state = observed;
        pending = null;
        times = [];
        return observed ? "glassesOn" : "glassesOff";
      },
    };
  }

  const api = { load, read, findFace, wearing, createState };
  if (typeof module !== "undefined") module.exports = api;
  else root.Glasses = api;
})(this);
