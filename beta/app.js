/* 체험판 화면: 카메라 점검 → 촬영(경고) → 알림 목록
 * 영상은 녹화·저장·전송하지 않음. 알림도 이 화면의 메모리에만 있음 */
(function () {
  const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
  const MODEL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";
  const OBJECT_MODEL = "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite";
  const CALIBRATE_MS = 3000;
  const PHONE_EVERY = 250; // 휴대폰 찾기는 이 간격으로만 (자세 인식보다 무거움)

  const $ = (id) => document.getElementById(id);
  const video = $("video");
  const { BEHAVIORS, measure, calibrate, createTracker } = Detector;

  let detector = null;
  let objects = null;
  let phone = false;
  let phoneAt = 0;
  let stream = null;
  // idle(카메라 꺼짐) → check(점검) → ready(감지 화면 대기) → calibrating → recording → result
  let phase = "idle";
  let samples = [];
  let base = null;
  let tracker = null;
  let startedAt = 0;
  let alerts = [];
  let goodFrames = 0;
  let lastVideoTime = -1;
  let wakeLock = null;

  function show(name) {
    for (const p of ["check", "live", "result"]) $("page-" + p).hidden = p !== name;
    window.scrollTo(0, 0);
  }

  function setCheck(key, state, text) {
    const el = document.querySelector(`[data-check="${key}"]`);
    el.className = `pill pill--${state}`;
    el.textContent = text;
  }

  function fail(text) {
    $("message").textContent = text;
    $("message").hidden = false;
    $("camera-btn").disabled = false;
    $("camera-btn").textContent = "다시 시도";
  }

  function clock(ms) {
    const t = Math.floor(ms / 1000);
    return [Math.floor(t / 3600), Math.floor((t % 3600) / 60), t % 60].map((n) => String(n).padStart(2, "0")).join(":");
  }

  async function loadDetector() {
    const { PoseLandmarker, ObjectDetector, FilesetResolver } = await import(`${MP}/vision_bundle.mjs`);
    const files = await FilesetResolver.forVisionTasks(`${MP}/wasm`);
    objects = await ObjectDetector.createFromOptions(files, {
      baseOptions: { modelAssetPath: OBJECT_MODEL },
      runningMode: "VIDEO",
      categoryAllowlist: ["cell phone"],
      scoreThreshold: 0.35,
    });
    return PoseLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: MODEL },
      runningMode: "VIDEO",
      numPoses: 1,
    });
  }

  async function startCamera() {
    $("message").hidden = true;
    $("camera-btn").disabled = true;
    $("camera-btn").textContent = "연결 중…";

    if (!navigator.mediaDevices?.getUserMedia) {
      setCheck("camera", "miss", "연결 실패");
      return fail("이 브라우저에서는 카메라를 쓸 수 없어요. 카카오톡 등 앱 안에서 열었다면 Safari 나 Chrome 에서 열어주세요.");
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
      video.srcObject = stream;
      await video.play();
    } catch (e) {
      stopCamera();
      setCheck("camera", "miss", "연결 실패");
      return fail("카메라를 켤 수 없어요. 브라우저 설정에서 카메라 권한을 허용해주세요.");
    }
    setCheck("camera", "done", "점검 완료");
    $("view-empty").hidden = true;

    setCheck("face", "wait", "불러오는 중");
    try {
      detector ||= await loadDetector();
    } catch (e) {
      console.warn(e);
      setCheck("face", "miss", "불러오기 실패");
      return fail("인식 모델을 불러오지 못했어요. 인터넷 연결을 확인해주세요.");
    }
    setCheck("face", "wait", "점검 중");
    $("camera-btn").textContent = "얼굴과 어깨가 보이게 앉아주세요";
    phase = "check";
    goodFrames = 0;
    requestAnimationFrame(loop);
  }

  function stopCamera() {
    stream?.getTracks().forEach((t) => t.stop());
    stream = null;
  }

  /* 사람 박스 (영상이 좌우 반전이라 x 도 반전) */
  function drawBox(lm, label) {
    const box = $("box");
    const pts = (lm || []).filter((p) => (p.visibility ?? 1) > 0.5);
    box.hidden = pts.length < 3;
    if (box.hidden) return;
    const clamp = (v) => Math.min(1, Math.max(0, v));
    const xs = pts.map((p) => clamp(1 - p.x));
    const ys = pts.map((p) => clamp(p.y));
    const left = Math.min(...xs), top = clamp(Math.min(...ys) - 0.08); // 머리 위 여유
    box.style.left = `${left * 100}%`;
    box.style.top = `${top * 100}%`;
    box.style.width = `${(Math.max(...xs) - left) * 100}%`;
    box.style.height = `${(Math.max(...ys) - top) * 100}%`;
    box.classList.toggle("box--warn", !!label);
    $("box-label").textContent = label;
  }

  function loop() {
    if (!stream) return;
    requestAnimationFrame(loop);
    if (video.readyState < 2 || video.currentTime === lastVideoTime) return;
    lastVideoTime = video.currentTime;

    const now = performance.now();
    const lm = detector.detectForVideo(video, now).landmarks[0];
    const m = measure(lm, video.videoWidth, video.videoHeight);
    let label = "";

    if (phase === "check") {
      goodFrames = m ? goodFrames + 1 : 0;
      if (goodFrames === 10) {
        setCheck("face", "done", "점검 완료");
        $("camera-btn").disabled = false;
        $("camera-btn").textContent = "다음";
      }
    } else if (phase === "calibrating") {
      samples.push(m);
      const left = CALIBRATE_MS - (now - startedAt);
      $("countdown").textContent = `정면을 보고 두 손을 책상 위에 올려주세요 ${Math.max(1, Math.ceil(left / 1000))}`;
      if (left <= 0) finishCalibration(now);
    } else if (phase === "recording") {
      if (now - phoneAt >= PHONE_EVERY) {
        phoneAt = now;
        phone = objects.detectForVideo(video, now).detections.length > 0;
      }
      const { started, active } = tracker.update(m, now, { phone });
      const time = clock(now - startedAt);
      $("clock").textContent = time;
      started.forEach((key) => alerts.push({ time, key }));
      if (started.length) navigator.vibrate?.(200);
      label = active.map((k) => BEHAVIORS[k].label).join(" · ");
      const card = active.filter((k) => BEHAVIORS[k].card).map((k) => BEHAVIORS[k].label).join(" · ");
      $("warning").hidden = !card;
      if (card && $("warning-action").textContent !== card) $("warning-action").textContent = card; // 같은 문구는 다시 읽어주지 않게
    }
    drawBox(lm, label);
  }

  function goLive() {
    $("live-view").prepend($("stage"));
    phase = "ready";
    $("record-btn").textContent = "촬영 시작";
    $("record-btn").className = "btn btn--primary";
    $("clock").textContent = "00:00:00";
    $("status").textContent = "대기 중";
    $("hint").textContent = "촬영을 시작하면 3초 동안 바른 자세를 기억해요.";
    show("live");
    video.play().catch(() => {}); // 영상 요소를 옮기면 일부 브라우저에서 멈춤
  }

  function startRecording() {
    phase = "calibrating";
    samples = [];
    alerts = [];
    phone = false;
    startedAt = performance.now();
    $("countdown").hidden = false;
    $("record-btn").disabled = true;
    $("status").textContent = "자세 확인 중";
    navigator.wakeLock?.request("screen").then((l) => (wakeLock = l)).catch(() => {});
  }

  function finishCalibration(now) {
    $("countdown").hidden = true;
    $("record-btn").disabled = false;
    base = calibrate(samples);
    if (!base) {
      phase = "ready";
      $("status").textContent = "대기 중";
      $("hint").textContent = "얼굴과 어깨가 보이지 않았어요. 자리를 맞추고 다시 시작해주세요.";
      return;
    }
    phase = "recording";
    startedAt = now;
    tracker = createTracker(base);
    $("clock-wrap").classList.add("is-recording");
    $("status").textContent = "감지 중";
    $("record-btn").textContent = "촬영 종료";
    $("record-btn").className = "btn btn--primary btn--stop";
    $("hint").textContent = base.wrists
      ? "고개 돌리기, 휴대폰 보여주기, 옆으로 팔 뻗기, 손을 귀에 대기, 몸 기울이기 등을 해보세요."
      : "손목이 보이지 않아 '손목 책상 위 X'는 감지하지 않아요. 나머지 행동을 해보세요.";
  }

  function finish() {
    const length = clock(performance.now() - startedAt);
    phase = "result";
    stopCamera();
    wakeLock?.release().catch(() => {});
    $("clock-wrap").classList.remove("is-recording");
    $("warning").hidden = true;

    $("summary").textContent = `촬영 시간 ${length} · 감지 ${alerts.length}건`;
    $("counts").innerHTML = Object.entries(BEHAVIORS)
      .map(([key, b]) => {
        const off = key === "wrist" && !base.wrists;
        const n = alerts.filter((a) => a.key === key).length;
        return `<li class="${off ? "is-off" : n ? "" : "is-zero"}"><span>${b.label}</span><b>${off ? "감지 안 함" : `${n}회`}</b></li>`;
      })
      .join("");
    $("alerts").innerHTML = alerts.length
      ? alerts.map((a) => `<li><time>${a.time}</time><span>${BEHAVIORS[a.key].label}</span></li>`).join("")
      : `<li class="empty">감지된 행동이 없어요</li>`;
    show("result");
  }

  video.addEventListener("loadedmetadata", setRatio);
  video.addEventListener("resize", setRatio); // 휴대폰을 돌리면 영상 비율이 바뀜
  function setRatio() {
    if (video.videoWidth) $("stage").style.setProperty("--ratio", video.videoWidth / video.videoHeight);
  }

  $("camera-btn").addEventListener("click", () => (phase === "check" ? goLive() : startCamera()));
  $("record-btn").addEventListener("click", () => (phase === "recording" ? finish() : startRecording()));
  $("again-btn").addEventListener("click", () => location.reload());
})();
