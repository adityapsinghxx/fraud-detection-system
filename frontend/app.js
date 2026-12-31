const state = {
  token: sessionStorage.getItem("fg_token") || "",
  username: sessionStorage.getItem("fg_user") || "",
  policy: null,
  activeTab: "checkout",
  lastResult: null,
};

const PRESETS = {
  normal: {
    TransactionAmt: 52.4,
    ProductCD: "W",
    card1: 13926,
    card2: 321,
    card3: 150,
    card4: "visa",
    card5: 226,
    card6: "debit",
    addr1: 315,
    addr2: 87,
    P_emaildomain: "gmail.com",
    R_emaildomain: "",
    DeviceType: "desktop",
    DeviceInfo: "Windows",
  },
  new_device: {
    TransactionAmt: 1850.0,
    ProductCD: "W",
    card1: 13926,
    card2: 321,
    card3: 150,
    card4: "visa",
    card5: 226,
    card6: "debit",
    addr1: 315,
    addr2: 87,
    P_emaildomain: "gmail.com",
    R_emaildomain: "protonmail.com",
    DeviceType: "mobile",
    DeviceInfo: "iOS Device",
  },
  burst: {
    TransactionAmt: 640.0,
    ProductCD: "C",
    card1: 9500,
    card2: 555,
    card3: 150,
    card4: "mastercard",
    card5: 199,
    card6: "credit",
    addr1: 204,
    addr2: 87,
    P_emaildomain: "yahoo.com",
    R_emaildomain: "mail.ru",
    DeviceType: "desktop",
    DeviceInfo: "Linux",
  },
};

const $ = (id) => document.getElementById(id);

function fmtUsd(val) {
  return `$${Number(val || 0).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function fmtPct(val) {
  return `${(Number(val || 0) * 100).toFixed(2)}%`;
}

function authHeaders() {
  return state.token ? { Authorization: `Bearer ${state.token}` } : {};
}

function setAuth(token, username) {
  state.token = token || "";
  state.username = username || "";
  if (state.token) {
    sessionStorage.setItem("fg_token", state.token);
    sessionStorage.setItem("fg_user", state.username);
    $("auth-user-pill").textContent = state.username;
    $("auth-user-pill").classList.remove("hidden");
    $("auth-btn").textContent = "Sign Out";
  } else {
    sessionStorage.removeItem("fg_token");
    sessionStorage.removeItem("fg_user");
    $("auth-user-pill").classList.add("hidden");
    $("auth-btn").textContent = "Sign In";
  }
}

function openLoginModal() {
  $("login-error").textContent = "";
  $("login-modal").classList.remove("hidden");
  $("login-username").focus();
}

function closeLoginModal() {
  $("login-modal").classList.add("hidden");
}

function setTab(tab) {
  state.activeTab = tab;
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.tab === tab;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tab}`);
  });
  if (tab === "review") loadReviewQueue();
  if (tab === "summary") loadSummaryAndAudit();
}

function applyPreset(name) {
  const p = PRESETS[name];
  if (!p) return;
  for (const [k, v] of Object.entries(p)) {
    const el = $(k);
    if (el) el.value = v;
  }
}

function collectPayload() {
  const numOrNull = (id) => {
    const raw = $(id).value.trim();
    if (raw === "") return null;
    const n = Number(raw);
    return Number.isFinite(n) ? n : null;
  };
  const strOrNull = (id) => {
    const raw = $(id).value.trim();
    return raw === "" ? null : raw;
  };
  return {
    TransactionAmt: Number($("TransactionAmt").value),
    ProductCD: $("ProductCD").value,
    card1: numOrNull("card1"),
    card2: numOrNull("card2"),
    card3: numOrNull("card3"),
    card4: strOrNull("card4"),
    card5: numOrNull("card5"),
    card6: strOrNull("card6"),
    addr1: numOrNull("addr1"),
    addr2: numOrNull("addr2"),
    P_emaildomain: strOrNull("P_emaildomain"),
    R_emaildomain: strOrNull("R_emaildomain"),
    DeviceType: strOrNull("DeviceType"),
    DeviceInfo: strOrNull("DeviceInfo"),
  };
}

function renderPrediction(data) {
  state.lastResult = data;
  $("result-empty").classList.add("hidden");
  $("result-content").classList.remove("hidden");

  const decision = data.decision || "Approve";
  const badge = $("decision-badge");
  badge.textContent = decision;
  badge.className = `decision-badge badge-${decision.toLowerCase()}`;
  $("decision-reason").textContent = data.decision_reason || "";
  $("risk-pct").textContent = fmtPct(data.risk_score);
  $("result-meta").textContent = `Log #${data.log_id} · ${data.policy_mode || "policy"}`;

  const pct = Math.max(0, Math.min(100, Number(data.risk_score || 0) * 100));
  const fill = $("gauge-fill");
  fill.style.width = `${pct}%`;
  fill.style.background =
    decision === "Block" ? "var(--block)" : decision === "Verify" ? "var(--verify)" : "var(--approve)";

  const bt = state.policy?.baseline_thresholds || {};
  const tv = Number(bt.t_verify ?? 0.03);
  const tb = Number(bt.t_block ?? 0.55);
  $("marker-verify").style.left = `${Math.min(100, tv * 100)}%`;
  $("marker-block").style.left = `${Math.min(100, tb * 100)}%`;
  $("gauge-thresholds-label").textContent = `Verify ${(tv * 100).toFixed(1)}% · Block ${(tb * 100).toFixed(1)}%`;

  const costs = data.expected_costs || {};
  $("cost-grid").innerHTML = ["Approve", "Verify", "Block"]
    .map(
      (k) => `<div class="mini-stat"><div class="label">${k}</div><div class="val">${fmtUsd(costs[k])}</div></div>`
    )
    .join("");

  const feats = data.computed_features || {};
  $("history-card").classList.remove("hidden");
  $("card-group-pill").textContent = `${data.card_group || "isolated"} (${data.history_matches_used ?? 0} prior)`;
  $("computed-features-grid").innerHTML = Object.entries(feats)
    .map(
      ([k, v]) => `<div class="mini-stat"><div class="label">${k}</div><div class="val">${v}</div></div>`
    )
    .join("");

  const reasons = data.top_reasons || [];
  if (reasons.length) {
    $("shap-card").classList.remove("hidden");
    const maxAbs = Math.max(...reasons.map((r) => Math.abs(Number(r.contribution || 0))), 0.01);
    $("shap-chart").innerHTML = reasons
      .map((r) => {
        const val = Number(r.contribution || 0);
        const width = Math.min(50, (Math.abs(val) / maxAbs) * 50);
        const cls = val >= 0 ? "pos" : "neg";
        return `
          <div class="shap-row">
            <span title="${r.feature}">${r.feature}</span>
            <div class="shap-track">
              <div class="shap-center"></div>
              <div class="shap-bar ${cls}" style="width:${width}%"></div>
            </div>
            <span>${val >= 0 ? "+" : ""}${val.toFixed(3)}</span>
          </div>`;
      })
      .join("");
  } else {
    $("shap-card").classList.add("hidden");
  }
}

async function submitPrediction(ev) {
  ev.preventDefault();
  $("form-error").textContent = "";
  $("submit-btn").disabled = true;
  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(collectPayload()),
    });
    const data = await res.json();
    if (!res.ok) {
      $("form-error").textContent = data.detail || `Request failed (${res.status})`;
      return;
    }
    renderPrediction(data);
  } catch (err) {
    $("form-error").textContent = err.message || "Network error";
  } finally {
    $("submit-btn").disabled = false;
  }
}

async function loadHealth() {
  try {
    const res = await fetch("/health");
    if (!res.ok) return;
    const data = await res.json();
    state.policy = data.policy || null;
    $("system-subtitle").textContent = `v${data.version || "2.0.0"} · Platt · ${state.policy?.active_policy || "policy"}`;
  } catch {
    $("system-subtitle").textContent = "Offline";
  }
}

async function loadReviewQueue() {
  const container = $("review-list");
  if (!state.token) {
    container.innerHTML = `<div class="empty-state">Sign in as an analyst to inspect and resolve cases.</div>`;
    return;
  }
  const status = $("review-status-filter").value;
  const sortBy = $("review-sort-filter").value;
  const res = await fetch(`/review?status=${encodeURIComponent(status)}&sort_by=${encodeURIComponent(sortBy)}`, {
    headers: authHeaders(),
  });
  if (res.status === 401) {
    setAuth("", "");
    container.innerHTML = `<div class="empty-state">Session expired. Sign in again.</div>`;
    return;
  }
  const data = await res.json();
  const items = data.items || [];
  const pendingCount = items.filter((i) => i.review_status === "pending").length;
  const badge = $("pending-badge");
  badge.textContent = String(pendingCount);
  badge.classList.toggle("hidden", pendingCount === 0);

  if (!items.length) {
    container.innerHTML = `<div class="empty-state">No cases match this filter.</div>`;
    return;
  }
  container.innerHTML = items
    .map(
      (item) => `
      <div class="review-item" data-id="${item.id}">
        <div class="review-top">
          <div>
            <strong>#${item.id}</strong> · <span class="decision-badge badge-${String(item.decision).toLowerCase()}">${item.decision}</span>
            <span class="muted small">${item.card_group || "isolated"}</span>
          </div>
          <div><strong>${fmtUsd(item.transaction_amt)}</strong> · Exposure ${fmtUsd(item.expected_dollar_exposure)}</div>
        </div>
        <div class="review-meta muted small" style="margin-top:0.35rem;">
          <span>Risk ${fmtPct(item.risk_score)}</span>
          <span>Status: ${item.review_status}</span>
          <span>${item.decision_reason || ""}</span>
        </div>
        <div class="review-actions">
          <input type="text" class="review-note-input" placeholder="Optional analyst note" value="${item.review_notes || ""}" />
          <button type="button" class="btn-approve" data-action="approved">Approve Genuine</button>
          <button type="button" class="btn-fraud" data-action="confirmed_fraud">Confirm Fraud</button>
        </div>
      </div>`
    )
    .join("");

  container.querySelectorAll(".review-item").forEach((el) => {
    const id = Number(el.dataset.id);
    const noteInput = el.querySelector(".review-note-input");
    el.querySelectorAll("[data-action]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch(`/review/${id}`, {
          method: "POST",
          headers: { "Content-Type": "application/json", ...authHeaders() },
          body: JSON.stringify({ review_status: btn.dataset.action, review_notes: noteInput.value.trim() || null }),
        });
        loadReviewQueue();
        if (state.activeTab === "summary") loadSummaryAndAudit();
      });
    });
  });
}

async function loadSummaryAndAudit() {
  if (!state.token) {
    $("summary-kpis").innerHTML = `<div class="empty-state">Sign in as an analyst to view ledger metrics and audit logs.</div>`;
    $("history-tbody").innerHTML = "";
    $("login-events-tbody").innerHTML = "";
    return;
  }

  const decisionFilter = $("history-decision-filter").value;
  const [sumRes, histRes, evRes] = await Promise.all([
    fetch("/summary", { headers: authHeaders() }),
    fetch(`/history?limit=50${decisionFilter ? `&decision=${encodeURIComponent(decisionFilter)}` : ""}`, {
      headers: authHeaders(),
    }),
    fetch("/auth/events?limit=25", { headers: authHeaders() }),
  ]);

  if ([sumRes.status, histRes.status, evRes.status].includes(401)) {
    setAuth("", "");
    return;
  }

  const sum = await sumRes.json();
  $("summary-kpis").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Transactions</div><div class="kpi-value">${sum.total_transactions}</div></div>
    <div class="kpi-card"><div class="kpi-label">Volume</div><div class="kpi-value">${fmtUsd(sum.total_volume_usd)}</div></div>
    <div class="kpi-card"><div class="kpi-label">Expected Exposure</div><div class="kpi-value">${fmtUsd(sum.total_expected_exposure_usd)}</div></div>
    <div class="kpi-card"><div class="kpi-label">Avg Risk</div><div class="kpi-value">${fmtPct(sum.avg_risk_score)}</div></div>`;

  const dc = sum.decision_counts || {};
  const total = Math.max(1, sum.total_transactions || 1);
  const pApp = ((dc.Approve || 0) / total) * 100;
  const pVer = ((dc.Verify || 0) / total) * 100;
  const pBlk = ((dc.Block || 0) / total) * 100;
  $("decision-mix-bar").innerHTML = `
    <div class="mix-bar">
      <div style="width:${pApp}%;background:var(--approve)"></div>
      <div style="width:${pVer}%;background:var(--verify)"></div>
      <div style="width:${pBlk}%;background:var(--block)"></div>
    </div>
    <div class="mix-legend">
      <span>Approve: ${dc.Approve || 0}</span>
      <span>Verify: ${dc.Verify || 0}</span>
      <span>Block: ${dc.Block || 0}</span>
    </div>`;

  const policy = state.policy || {};
  $("policy-mode-pill").textContent = policy.active_policy || "amount_aware";
  $("policy-details").innerHTML = ["F", "s", "d", "m", "K"]
    .map((k) => `<div class="mini-stat"><div class="label">${k}</div><div class="val">${policy[k] ?? "—"}</div></div>`)
    .join("");

  const hist = (await histRes.json()).items || [];
  $("history-tbody").innerHTML = hist
    .map(
      (r) => `
      <tr data-row-id="${r.id}">
        <td>${r.id}</td>
        <td>${r.card_group || "—"}</td>
        <td>${fmtUsd(r.transaction_amt)}</td>
        <td>${fmtPct(r.risk_score)}</td>
        <td>${fmtUsd(r.expected_dollar_exposure)}</td>
        <td><span class="decision-badge badge-${String(r.decision).toLowerCase()}">${r.decision}</span></td>
        <td>${r.review_status}</td>
        <td>${String(r.created_at || "").slice(0, 19).replace("T", " ")}</td>
      </tr>`
    )
    .join("");

  $("history-tbody").querySelectorAll("tr[data-row-id]").forEach((tr) => {
    tr.addEventListener("click", () => inspectTx(Number(tr.dataset.rowId)));
  });

  const events = (await evRes.json()).items || [];
  $("login-events-tbody").innerHTML = events
    .map(
      (e) => `
      <tr>
        <td>${e.id}</td>
        <td>${e.username}</td>
        <td>${e.success ? "Success" : "Failed"}</td>
        <td>${e.client_ip || "—"}</td>
        <td>${(e.user_agent || "—").slice(0, 36)}</td>
        <td>${String(e.created_at || "").slice(0, 19).replace("T", " ")}</td>
      </tr>`
    )
    .join("");
}

async function inspectTx(txId) {
  const res = await fetch(`/transactions/${txId}`, { headers: authHeaders() });
  if (!res.ok) return;
  const item = await res.json();
  $("modal-title").textContent = `Transaction #${item.id} — ${item.decision}`;
  $("modal-body").innerHTML = `<pre style="white-space:pre-wrap;font-size:0.8rem;margin:0;">${JSON.stringify(item, null, 2)}</pre>`;
  $("inspect-modal").classList.remove("hidden");
}

function initEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => btn.addEventListener("click", () => setTab(btn.dataset.tab)));
  document.querySelectorAll("[data-preset]").forEach((btn) => btn.addEventListener("click", () => applyPreset(btn.dataset.preset)));
  $("predict-form").addEventListener("submit", submitPrediction);

  $("auth-btn").addEventListener("click", () => {
    if (state.token) {
      setAuth("", "");
      if (state.activeTab === "review") loadReviewQueue();
      if (state.activeTab === "summary") loadSummaryAndAudit();
    } else {
      openLoginModal();
    }
  });

  $("login-close").addEventListener("click", closeLoginModal);
  $("login-backdrop").addEventListener("click", closeLoginModal);
  $("modal-close").addEventListener("click", () => $("inspect-modal").classList.add("hidden"));
  $("modal-backdrop").addEventListener("click", () => $("inspect-modal").classList.add("hidden"));

  $("login-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    $("login-error").textContent = "";
    const res = await fetch("/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username: $("login-username").value.trim(),
        password: $("login-password").value,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      $("login-error").textContent = data.detail || "Sign-in failed.";
      return;
    }
    setAuth(data.access_token, data.username);
    closeLoginModal();
    if (state.activeTab === "review") loadReviewQueue();
    if (state.activeTab === "summary") loadSummaryAndAudit();
  });

  $("refresh-review-btn").addEventListener("click", loadReviewQueue);
  $("review-status-filter").addEventListener("change", loadReviewQueue);
  $("review-sort-filter").addEventListener("change", loadReviewQueue);
  $("refresh-summary-btn").addEventListener("click", loadSummaryAndAudit);
  $("history-decision-filter").addEventListener("change", loadSummaryAndAudit);
}

document.addEventListener("DOMContentLoaded", async () => {
  if (state.token) setAuth(state.token, state.username);
  initEvents();
  await loadHealth();
});