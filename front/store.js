/* 행동 기록 저장과 랭킹. supabase-config.js 에 값이 있으면 Supabase, 없으면 이 브라우저(localStorage)
 * 영상은 다루지 않음. 닉네임·점수·행동 기록만 저장 */
(function () {
  const LOCAL_KEY = "records";
  const config = window.SUPABASE_CONFIG || {};
  const shared = !!(config.url && config.key);
  const table = `${(config.url || "").replace(/\/+$/, "")}/rest/v1/records`;

  async function call(url, options = {}) {
    const res = await fetch(url, { ...options, headers: { apikey: config.key, ...options.headers } });
    if (!res.ok) throw Object.assign(new Error(`supabase ${res.status}`), { status: res.status });
    return res.json();
  }

  const readLocal = () => JSON.parse(localStorage.getItem(LOCAL_KEY) || "[]");

  /** record = { nickname, total, length, alerts } → 저장한 기록의 id */
  async function save(record) {
    if (!shared) {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2)}`;
      const createdAt = new Date().toISOString();
      localStorage.setItem(LOCAL_KEY, JSON.stringify([...readLocal(), { ...record, id, createdAt }]));
      return id;
    }
    const { nickname, total, length, alerts } = record;
    const [row] = await call(`${table}?select=id`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Prefer: "return=representation" },
      body: JSON.stringify({ nickname, total, length, alerts }),
    });
    return row.id;
  }

  async function load() {
    if (!shared) return readLocal();
    // 랭킹은 상위 1000건까지
    const rows = await call(`${table}?select=id,nickname,total,created_at&order=total.desc,created_at.asc&limit=1000`);
    return rows.map(({ created_at, ...row }) => ({ ...row, createdAt: created_at }));
  }

  /** 총점이 높은 순. 같은 점수는 같은 순위 */
  async function ranking() {
    const rows = (await load()).sort((a, b) => b.total - a.total || a.createdAt.localeCompare(b.createdAt));
    rows.forEach((row, i) => (row.rank = i && rows[i - 1].total === row.total ? rows[i - 1].rank : i + 1));
    return rows;
  }

  window.Store = { shared, save, ranking };
})();
