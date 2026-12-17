/* 행동 기록 저장과 랭킹. firebase-config.js 에 값이 있으면 Firestore, 없으면 이 브라우저(localStorage)
 * 영상은 다루지 않음. 닉네임·점수·행동 기록만 저장 */
(function () {
  const LOCAL_KEY = "records";
  const config = window.FIREBASE_CONFIG || {};
  const shared = !!(config.projectId && config.apiKey);
  const base = `https://firestore.googleapis.com/v1/projects/${config.projectId}/databases/(default)/documents`;

  async function call(url, body) {
    const res = await fetch(`${url}?key=${config.apiKey}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw Object.assign(new Error(`firestore ${res.status}`), { status: res.status });
    return res.json();
  }

  const readLocal = () => JSON.parse(localStorage.getItem(LOCAL_KEY) || "[]");

  /** record = { nickname, total, length, alerts } → 저장한 기록의 id */
  async function save(record) {
    const createdAt = new Date().toISOString();
    if (!shared) {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2)}`;
      localStorage.setItem(LOCAL_KEY, JSON.stringify([...readLocal(), { ...record, id, createdAt }]));
      return id;
    }
    const doc = await call(`${base}/records`, {
      fields: {
        nickname: { stringValue: record.nickname },
        total: { integerValue: String(record.total) },
        length: { stringValue: record.length },
        alerts: { stringValue: JSON.stringify(record.alerts) },
        createdAt: { timestampValue: createdAt },
      },
    });
    return doc.name.split("/").pop();
  }

  async function load() {
    if (!shared) return readLocal();
    const result = await call(`${base}:runQuery`, {
      structuredQuery: {
        from: [{ collectionId: "records" }],
        select: { fields: ["nickname", "total", "createdAt"].map((fieldPath) => ({ fieldPath })) },
        orderBy: [{ field: { fieldPath: "total" }, direction: "DESCENDING" }],
        limit: 1000, // 랭킹은 상위 1000건까지
      },
    });
    return result
      .filter((r) => r.document)
      .map(({ document: { name, fields } }) => ({
        id: name.split("/").pop(),
        nickname: fields.nickname?.stringValue ?? "",
        total: Number(fields.total?.integerValue ?? 0),
        createdAt: fields.createdAt?.timestampValue ?? "",
      }));
  }

  /** 총점이 높은 순. 같은 점수는 같은 순위 */
  async function ranking() {
    const rows = (await load()).sort((a, b) => b.total - a.total || a.createdAt.localeCompare(b.createdAt));
    rows.forEach((row, i) => (row.rank = i && rows[i - 1].total === row.total ? rows[i - 1].rank : i + 1));
    return rows;
  }

  window.Store = { shared, save, ranking };
})();
