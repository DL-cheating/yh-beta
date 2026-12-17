/* 체험판 화면: 카메라 점검 → 촬영(경고) → 알림 목록
 * 영상은 녹화·저장·전송하지 않고 브라우저 안에서만 분석함.
 * 촬영이 끝나면 닉네임과 행동 기록(시각·행동·점수)만 저장함 (store.js) */
(function () {
  const CALIBRATE_MS = 3000;
  const MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
  const MODEL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";
  const GLASSES_EVERY = 300; // 안경은 이 간격으로 확인 (자세보다 무거움)
  const EAR_KEYS = ["earL", "earR"];
  const EAR_AROUND_GLASSES = 5000; // 안경 벗기·쓰기 전후 이 시간 안의 귀 판정은 안경을 만진 것으로 보고 제외
  const WARN_MS = 2000; // 경고는 행동 한 번에 이 시간만 보임 (행동이 이어져도 다시 띄우지 않음)

  const $ = (id) => document.getElementById(id);
  const video = $("video");
  const { BEHAVIORS, points, toKeypoints, ears, measure, calibrate, createTracker } = Detector;

  let detector = null;
  let glasses = null; // 벗기·쓰기 상태 (촬영할 때마다 새로)
  let glassesAt = 0;
  let glassesBusy = false;
  let glassesScore = null;
  let glassesEventAt = -Infinity; // 안경 벗기·쓰기가 확정된 시각. 손이 귀 옆을 지나가므로 이 전후의 귀 판정은 버림
  let handOn = false; // 지금 손이 얼굴 쪽에 올라가 있는지
  let handAt = -Infinity; // 손이 얼굴 쪽으로 올라가 있던 마지막 시각
  const HAND_WINDOW = 4000; // 안경 벗기·쓰기는 이 시간 안에 손이 올라갔어야 인정
  let leaning = false; // 몸을 기울이거나 고개를 갸웃·앞으로 숙이는 중이면 안경 판정을 쉼 (안경이 달라 보여 벗은 것으로 오인)
  let glassesClear = null; // 정면 얼굴이 온전히 보이는지 (아니면 안경 판정을 건너뜀)
  let lastVideoTime = -1;
  let stream = null;
  // idle(카메라 꺼짐) → check(점검) → ready(감지 화면 대기) → calibrating → recording → result
  let phase = "idle";
  let samples = [];
  let base = null;
  let tracker = null;
  let startedAt = 0;
  let alerts = [];
  let goodFrames = 0;
  let wakeLock = null;
  let warnUntil = {}; // 행동 → 경고를 보이는 마지막 시각
  let saving = null; // 이번 기록 저장 → 기록 id
  const SUSPECT_SHARE = 0.1; // 전체에서 상위 10%(올림)를 빨간색 의심으로 표시 (0점은 제외)

  function show(name) {
    for (const p of ["nick", "check", "live", "result", "rank"]) $("page-" + p).hidden = p !== name;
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
    const { PoseLandmarker, FilesetResolver } = await import(`${MP}/vision_bundle.mjs`);
    const files = await FilesetResolver.forVisionTasks(`${MP}/wasm`);
    return PoseLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: MODEL, delegate: "GPU" }, // CPU 로 두면 안경 계산이 밀림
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
      // 다른 앱으로 가거나 권한이 꺼져 카메라가 멈추면 검은 화면으로
      stream.getVideoTracks().forEach((t) => {
        t.addEventListener("ended", () => setCameraOn(false));
        t.addEventListener("mute", () => setCameraOn(false));
        t.addEventListener("unmute", () => setCameraOn(true));
      });
      await video.play();
    } catch (e) {
      stopCamera();
      setCheck("camera", "miss", "연결 실패");
      return fail("카메라를 켤 수 없어요. 브라우저 설정에서 카메라 권한을 허용해주세요.");
    }
    setCheck("camera", "done", "점검 완료");

    setCheck("face", "wait", "불러오는 중");
    try {
      detector ||= await loadDetector();
      await Glasses.load();
    } catch (e) {
      console.warn(e);
      setCheck("face", "miss", "불러오기 실패");
      return fail("인식 모델을 불러오지 못했어요. 인터넷 연결을 확인해주세요.");
    }
    setCheck("face", "wait", "점검 중");
    $("camera-btn").textContent = "얼굴과 어깨가 보이게 앉아주세요";
    phase = "check";
    goodFrames = 0;
    loop(stream);
  }

  function stopCamera() {
    stream?.getTracks().forEach((t) => t.stop());
    stream = null;
    video.srcObject = null;
    setCameraOn(false);
  }

  function setCameraOn(on) {
    $("stage").classList.toggle("is-on", on);
    $("view-empty").hidden = on;
    if (!on) $("box").hidden = true;
  }

  /* 사람 박스 (영상이 좌우 반전이라 x 도 반전) */
  function drawBox(lm, label) {
    const box = $("box");
    const pts = (lm || []).filter((p) => p[2] > 0.5);
    box.hidden = pts.length < 3;
    if (box.hidden) return;
    const clamp = (v) => Math.min(1, Math.max(0, v));
    const xs = pts.map((p) => clamp(1 - p[0]));
    const ys = pts.map((p) => clamp(p[1]));
    const left = Math.min(...xs), top = clamp(Math.min(...ys) - 0.08); // 머리 위 여유
    box.style.left = `${left * 100}%`;
    box.style.top = `${top * 100}%`;
    box.style.width = `${(Math.max(...xs) - left) * 100}%`;
    box.style.height = `${(Math.max(...ys) - top) * 100}%`;
    box.classList.toggle("box--warn", !!label);
    $("box-label").textContent = label;
  }

  /* 새 화면이 올 때마다 판정. 카메라를 끄거나 다시 켜면 이 반복은 끝남 */
  function loop(mine) {
    if (stream !== mine) return;
    requestAnimationFrame(() => loop(mine));
    if (video.readyState < 2 || video.currentTime === lastVideoTime) return;
    lastVideoTime = video.currentTime;
    const now = performance.now();
    const found = detector.detectForVideo(video, now).landmarks[0];
    const { videoWidth: w, videoHeight: h } = video;
    checkGlasses(now);
    handle({ keypoints: toKeypoints(found), ...(found ? ears(found, w, h) : { earL: false, earR: false }) }, now);
  }

  /* 안경은 따로 확인. 촬영 시작 직후에 처음 상태를 기억하고, 바뀌면 1건 */
  async function checkGlasses(now) {
    const state = glasses;
    if (!state || glassesBusy || now - glassesAt < GLASSES_EVERY) return;
    if (phase !== "calibrating" && phase !== "recording") return;
    glassesBusy = true;
    glassesAt = now;
    try {
      let sample = await Glasses.read(video, video.videoWidth, video.videoHeight);
      if (sample && leaning) sample = { ...sample, clear: false };
      if (state !== glasses) return;
      glassesScore = sample?.score ?? null;
      glassesClear = sample ? sample.clear : null;
      const key = state.update(now, sample, now - handAt <= HAND_WINDOW, handOn);
      if (key && phase === "recording") {
        glassesEventAt = now;
        alerts = alerts.filter((a) => !(EAR_KEYS.includes(a.key) && now - a.at <= EAR_AROUND_GLASSES)); // 직전 귀 판정 취소
        EAR_KEYS.forEach((k) => (warnUntil[k] = 0));
        alerts.push({ time: clock(now - startedAt), key, at: now });
        warnUntil[key] = performance.now() + WARN_MS;
        navigator.vibrate?.(200);
      }
    } catch (e) {
      console.warn(e);
    } finally {
      glassesBusy = false;
    }
  }

  function handle(result, now) {
    const lm = result.keypoints;
    const m = measure(lm, video.videoWidth, video.videoHeight);
    leaning =
      !!(base && m && !m.partial) &&
      (Math.abs(m.angle - base.angle) > 5 ||
        (m.roll !== null && base.roll !== null && Math.abs(m.roll - base.roll) > 8) ||
        m.width > base.width * 1.35 ||
        Math.abs(m.center - base.center) > base.width * 0.3);
    handOn = !!((m && !m.partial && m.handUp) || result.earL || result.earR);
    if (handOn) handAt = now;
    let label = "";

    if (phase === "check") {
      goodFrames = m && !m.partial ? goodFrames + 1 : 0;
      if (goodFrames === 10) {
        setCheck("face", "done", "점검 완료");
        $("camera-btn").disabled = false;
        $("camera-btn").textContent = "다음";
      }
    } else if (phase === "calibrating") {
      samples.push(m);
      const left = CALIBRATE_MS - (now - startedAt);
      $("countdown").textContent = `정면을 보고 바른 자세로 앉아주세요 ${Math.max(1, Math.ceil(left / 1000))}`;
      if (left <= 0) finishCalibration(now);
    } else if (phase === "recording") {
      const { earL, earR } = result;
      const { started } = tracker.update(m, now, { earL, earR });
      const time = clock(now - startedAt);
      $("clock").textContent = time;
      // 안경을 벗고 쓰는 중에 손이 귀 옆을 지나가며 잡힌 귀는 제외
      const fresh = started.filter((k) => !(EAR_KEYS.includes(k) && now - glassesEventAt < EAR_AROUND_GLASSES));
      fresh.forEach((key) => alerts.push({ time, key, at: now }));
      if (fresh.length) navigator.vibrate?.(200);
      fresh.forEach((key) => (warnUntil[key] = now + WARN_MS));
      const shown = Object.keys(BEHAVIORS).filter((k) => now < warnUntil[k]); // 행동 한 번에 2초
      const labels = (keys) => keys.map((k) => BEHAVIORS[k].label).join("\n"); // 여러 행동은 위에서 아래로
      const card = labels(shown.filter((k) => BEHAVIORS[k].card)); // 경고 팝업은 card 행동만
      label = labels(shown); // 얼굴의 빨간 상자는 모든 행동 (두리번거리기 포함)
      $("warning").hidden = !card;
      if (card) $("warning-nick").textContent = nickname() || "이름 없음";
      if (card && $("warning-action").textContent !== card) $("warning-action").textContent = card; // 같은 문구는 다시 읽어주지 않게
    }
    drawBox(lm, label);
    if (DEBUG) showDebug(result, m);
  }

  /* 주소 끝에 ?debug=1 을 붙이면 지금 무엇이 보이는지 화면 아래에 표시 */
  const DEBUG = new URLSearchParams(location.search).has("debug");
  function showDebug(result, m) {
    const seen = (i) => (result.keypoints?.[i]?.[2] > 0.5 ? "O" : "X");
    const yes = (v) => (v ? "O" : "X");
    $("hint").textContent =
      `손 ${seen(9)}${seen(10)} · 팔꿈치 ${seen(7)}${seen(8)} · 어깨 ${seen(5)}${seen(6)} · ` +
      `귀 ${yes(result.earL)}${yes(result.earR)} · 안경 ${glassesScore === null ? "얼굴 없음" : glassesScore.toFixed(2) + (glassesClear ? "" : leaning ? "(기울어서 쉼)" : "(정면 아님)")} ${["벗은 상태", "쓴 상태"][glasses?.wearing] ?? "처음 상태 확인 중"} · 손 ${performance.now() - handAt <= HAND_WINDOW ? "O" : "X"}` +
      (base && m && !m.partial ? ` · 기울기 ${Math.round(m.angle - base.angle)}°` : "") +
      (base && m && m.yaw !== null && base.yaw !== null ? ` · 고개 좌우 ${(m.yaw - base.yaw).toFixed(2)} 위아래 ${(m.pitch - base.pitch).toFixed(2)}` : "");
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
    warnUntil = {};
    glasses = Glasses.createState(GLASSES_EVERY);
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
    $("hint").textContent = "고개 돌리기, 손을 귀에 대기, 몸 기울이기, 안경 벗기·쓰기, 자리 비우기를 해보세요.";
  }

  function finish() {
    const length = clock(performance.now() - startedAt);
    phase = "result";
    stopCamera();
    wakeLock?.release().catch(() => {});
    $("clock-wrap").classList.remove("is-recording");
    $("warning").hidden = true;

    $("summary").textContent = `촬영 시간 ${length} · 감지 ${alerts.length}건`;
    $("total").textContent = `총 ${alerts.reduce((sum, a) => sum + points(a.key, 1), 0)}점`;
    $("counts").innerHTML = Object.entries(BEHAVIORS)
      .map(([key, b]) => {
        const n = alerts.filter((a) => a.key === key).length;
        return `<li class="${n ? "" : "is-zero"}"><span>${b.label}</span><b>${n}회 · ${points(key, n)}점</b></li>`;
      })
      .join("");
    $("alerts").innerHTML = alerts.length
      ? alerts.map((a) => `<li><time>${a.time}</time><span>${BEHAVIORS[a.key].label}</span></li>`).join("")
      : `<li class="empty">감지된 행동이 없어요</li>`;
    show("result");
    saving = saveRecord(length);
  }

  const NICK_MAX = 15;
  const nickname = () => Array.from($("nickname").value.trim()).slice(0, NICK_MAX).join(""); // 15자까지 (붙여넣기도 잘라냄)

  async function saveRecord(length) {
    const note = $("saved");
    note.textContent = "행동 기록 저장 중…";
    const record = {
      nickname: nickname() || "이름 없음",
      total: alerts.reduce((sum, a) => sum + points(a.key, 1), 0),
      length,
      alerts: alerts.map((a) => ({ time: a.time, label: BEHAVIORS[a.key].label, points: points(a.key, 1) })),
    };
    try {
      const id = await Store.save(record);
      note.textContent = "영상은 저장하지 않고 행동 기록만 저장해요.";
      return id;
    } catch (e) {
      console.warn(e);
      note.textContent = `행동 기록을 저장하지 못했어요 (${e.status ? `오류 ${e.status}` : "인터넷 연결 확인"}).`;
    }
  }

  const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

  async function showRanking() {
    const list = $("ranking");
    list.innerHTML = `<li class="empty">불러오는 중…</li>`;
    show("rank");
    try {
      const mine = await saving;
      const rows = await Store.ranking();
      const me = rows.find((r) => r.id === mine);
      $("rank-summary").textContent = `${me ? `내 순위 ${rows.length}명 중 ${me.rank}위 · ` : ""}점수가 높을수록 부정 행위 의심이 커요`;
      list.innerHTML = rows.length
        ? rows.map((r) => {
            const suspect = r.rank <= Math.ceil(rows.length * SUSPECT_SHARE) && r.total > 0;
            const d = new Date(r.createdAt);
            const two = (n) => String(n).padStart(2, "0");
            const when = `${two(d.getMonth() + 1)}/${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}:${two(d.getSeconds())}`;
            const tags = suspect ? " · 의심" : "";
            const name = escapeHtml(r.nickname || "이름 없음");
            return `<li class="${suspect ? "is-suspect" : ""} ${r === me ? "is-me" : ""}"><b>${Number(r.rank)}위</b><span>${name}${tags}<small>${when}</small></span><b>${Number(r.total)}점</b></li>`;
          }).join("")
        : `<li class="empty">기록이 없어요</li>`;
      list.querySelector(".is-me")?.scrollIntoView({ block: "nearest" });
    } catch (e) {
      console.warn(e);
      list.innerHTML = `<li class="empty">랭킹을 불러오지 못했어요</li>`;
    }
  }

  video.addEventListener("playing", () => setCameraOn(true));
  video.addEventListener("pause", () => setCameraOn(false));
  video.addEventListener("emptied", () => setCameraOn(false));
  // 화면으로 돌아왔을 때 멈춘 영상을 다시 재생
  document.addEventListener("visibilitychange", () => !document.hidden && stream && video.play().catch(() => {}));
  video.addEventListener("loadedmetadata", setRatio);
  video.addEventListener("resize", setRatio); // 휴대폰을 돌리면 영상 비율이 바뀜
  function setRatio() {
    if (video.videoWidth) $("stage").style.setProperty("--ratio", video.videoWidth / video.videoHeight);
  }

  /* 닉네임이 비어 있으면 다음 화면으로 가지 않음 */
  function enterNickname() {
    if (nickname()) return show("check");
    $("nick-message").textContent = "닉네임을 입력해주세요.";
    $("nick-message").hidden = false;
    $("nickname").focus();
  }

  /* 다시 체험하기: 처음부터 새로 불러오되 같은 닉네임으로 카메라 연결 화면에서 시작 */
  function again() {
    sessionStorage.setItem("again", nickname());
    location.reload();
  }

  $("nick-btn").addEventListener("click", enterNickname);
  $("nickname").addEventListener("input", () => ($("nick-message").hidden = true));
  $("nickname").addEventListener("keydown", (e) => e.key === "Enter" && !e.isComposing && enterNickname());
  $("camera-btn").addEventListener("click", () => (phase === "check" ? goLive() : startCamera()));

  const kept = sessionStorage.getItem("again");
  sessionStorage.removeItem("again"); // 한 번만 사용: 처음부터 열면 닉네임을 다시 받음
  if (kept) {
    $("nickname").value = kept;
    show("check");
  }
  $("record-btn").addEventListener("click", () => (phase === "recording" ? finish() : startRecording()));
  $("again-btn").addEventListener("click", again);
  $("rank-again-btn").addEventListener("click", again);
  $("rank-btn").addEventListener("click", showRanking);
  $("back-btn").addEventListener("click", () => show("result"));
})();
