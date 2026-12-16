/* 체험판 화면: 카메라 점검 → 촬영(경고) → 알림 목록
 * 영상은 녹화·저장하지 않음. 사진을 한 장씩 분석 서버(server/server.py)로 보내 판정만 받음.
 * 촬영이 끝나면 닉네임과 행동 기록(시각·행동·점수)만 서버에 저장함 */
(function () {
  const CALIBRATE_MS = 3000;
  const SEND_SIDE = 1280; // 서버로 보내는 사진의 긴 변 (px)
  const WARN_MIN_MS = 2000; // 경고 카드는 행동을 금방 멈춰도 최소 이만큼 보임

  const $ = (id) => document.getElementById(id);
  const video = $("video");
  const { BEHAVIORS, points, measure, calibrate, createTracker } = Detector;

  const canvas = document.createElement("canvas");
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
  let warnUntil = {}; // 행동 → 경고 카드를 이때까지는 보임
  let saving = null; // 이번 기록 저장 → 파일 이름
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

  async function checkServer() {
    const res = await fetch("health", { cache: "no-store" });
    if (!res.ok) throw new Error(`health ${res.status}`);
  }

  /* 지금 화면 한 장을 서버로 보내 판정을 받음 */
  async function analyze() {
    const s = Math.min(1, SEND_SIDE / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.round(video.videoWidth * s);
    canvas.height = Math.round(video.videoHeight * s);
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((done) => canvas.toBlob(done, "image/jpeg", 0.85));
    const res = await fetch("frame", { method: "POST", headers: { "Content-Type": "image/jpeg" }, body: blob });
    if (!res.ok) throw new Error(`frame ${res.status}`);
    return res.json();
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
      await checkServer();
    } catch (e) {
      console.warn(e);
      setCheck("face", "miss", "불러오기 실패");
      return fail("분석 서버에 연결할 수 없어요. server/server.py 를 실행한 뒤 그 주소로 열어주세요.");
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

  /* 한 장 보내고 답이 오면 다음 장. 카메라를 끄거나 다시 켜면 이 반복은 끝남 */
  async function loop(mine) {
    while (stream === mine) {
      await new Promise(requestAnimationFrame);
      if (stream !== mine || video.readyState < 2) continue;
      const now = performance.now();
      let result;
      try {
        result = await analyze();
      } catch (e) {
        console.warn(e);
        if (stream !== mine) return;
        $("status").textContent = "서버 연결 끊김";
        $("warning").hidden = true;
        await new Promise((done) => setTimeout(done, 1000));
        continue;
      }
      if (stream !== mine) return;
      if ($("status").textContent === "서버 연결 끊김") $("status").textContent = phase === "recording" ? "감지 중" : "대기 중";
      handle(result, now);
    }
  }

  function handle(result, now) {
    const lm = result.keypoints;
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
      $("countdown").textContent = `정면을 보고 바른 자세로 앉아주세요 ${Math.max(1, Math.ceil(left / 1000))}`;
      if (left <= 0) finishCalibration(now);
    } else if (phase === "recording") {
      const { earL, earR } = result;
      const { started, active } = tracker.update(m, now, { earL, earR });
      const time = clock(now - startedAt);
      $("clock").textContent = time;
      started.forEach((key) => alerts.push({ time, key }));
      if (started.length) navigator.vibrate?.(200);
      label = active.map((k) => BEHAVIORS[k].label).join("\n"); // 여러 행동은 위에서 아래로
      started.forEach((key) => (warnUntil[key] = now + WARN_MIN_MS));
      const card = Object.keys(BEHAVIORS)
        .filter((k) => BEHAVIORS[k].card && (active.includes(k) || now < warnUntil[k]))
        .map((k) => BEHAVIORS[k].label)
        .join("\n");
      $("warning").hidden = !card;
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
      `귀 ${yes(result.earL)}${yes(result.earR)}` +
      (base && m ? ` · 기울기 ${Math.round(m.angle - base.angle)}°` : "");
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
    $("hint").textContent = "고개 돌리기, 손을 귀에 대기, 몸 기울이기, 자리 비우기를 해보세요.";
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

  const nickname = () => $("nickname").value.trim();

  async function saveRecord(length) {
    const note = $("saved");
    note.textContent = "행동 기록 저장 중…";
    const body = { nickname: nickname(), length, alerts: alerts.map((a) => ({ time: a.time, label: BEHAVIORS[a.key].label, points: points(a.key, 1) })) };
    let reason = "";
    for (let i = 0; i < 3; i++) {
      if (i) await new Promise((done) => setTimeout(done, 3000));
      try {
        const res = await fetch("record", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
        if (!res.ok) {
          reason = `서버 오류 ${res.status}`;
          break; // 다시 보내도 같은 결과
        }
        const { file } = await res.json();
        note.textContent = "영상은 저장하지 않고 행동 기록만 저장해요.";
        return file;
      } catch (e) {
        console.warn(e);
        reason = "서버에 연결할 수 없음";
      }
    }
    note.textContent = `행동 기록을 저장하지 못했어요 (${reason}). 서버가 켜져 있는지 확인해주세요.`;
  }

  const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

  async function showRanking() {
    const list = $("ranking");
    list.innerHTML = `<li class="empty">불러오는 중…</li>`;
    show("rank");
    try {
      const mine = await saving;
      const res = await fetch("ranking", { cache: "no-store" });
      if (!res.ok) throw new Error(`ranking ${res.status}`);
      const rows = await res.json();
      const me = rows.find((r) => r.file === mine);
      $("rank-summary").textContent = `${me ? `내 순위 ${rows.length}명 중 ${me.rank}위 · ` : ""}점수가 높을수록 부정 행위 의심이 커요`;
      list.innerHTML = rows.length
        ? rows.map((r) => {
            const suspect = r.rank <= Math.ceil(rows.length * SUSPECT_SHARE) && r.total > 0;
            // 파일 이름(년월일_시분초)에서 촬영한 때를 읽음
            const f = r.file;
            const when = `${f.slice(4, 6)}/${f.slice(6, 8)} ${f.slice(9, 11)}:${f.slice(11, 13)}:${f.slice(13, 15)}`;
            const tags = suspect ? " · 의심" : "";
            const name = escapeHtml(r.nickname || "이름 없음");
            return `<li class="${suspect ? "is-suspect" : ""} ${r === me ? "is-me" : ""}"><b>${Number(r.rank)}위</b><span>${name}${tags}<small>${/^\d{8}_\d{6}/.test(f) ? when : ""}</small></span><b>${Number(r.total)}점</b></li>`;
          }).join("")
        : `<li class="empty">기록이 없어요</li>`;
      list.querySelector(".is-me")?.scrollIntoView({ block: "nearest" });
    } catch (e) {
      console.warn(e);
      list.innerHTML = `<li class="empty">랭킹을 불러오지 못했어요</li>`;
    }
  }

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
