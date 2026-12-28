(() => {
  "use strict";

  const TOKEN_KEY = "fg_analyst_token";
  const USER_KEY = "fg_analyst_user";
  let activeTab = "checkout";
  let pendingTabAfterLogin = null;

  const PRESETS = {
    normal: {
      TransactionAmt: 52.40,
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
      TransactionAmt: 1850.00,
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
      DeviceType: "mobile",
      DeviceInfo: "iOS Device",
    },
    burst: {
      TransactionAmt: 1400.00,
      ProductCD: "C",
      card1: 9500,
      card2: 555,
      card3: 185,
      card4: "mastercard",
      card5: 137,
      card6: "credit",
      addr1: 204,
      addr2: 87,
      P_emaildomain: "hotmail.com",
      R_emaildomain: "hotmail.com",
      DeviceType: "desktop",
      DeviceInfo: "Linux",
    },
  };

  function getToken() {
    return sessionStorage.getItem(TOKEN_KEY);
  }

  function getUsername() {
    return sessionStorage.getItem(USER_KEY);
  }

  function setSession(token, username) {
    sessionStorage.setItem(TOKEN_KEY, token);
    sessionStorage.setItem(USER_KEY, username);
    updateAuthUI();
  }

  function clearSession() {
    sessionStorage.removeItem(TOKEN_KEY);
    sessionStorage.removeItem(USER_KEY);
    updateAuthUI();
  }

  function updateAuthUI() {
    const token = getToken();
    const user = getUsername();
    const pill = document.getElementById("auth-user-pill");
    const btn = document.getElementById("auth-btn");
    const badge = document.getElementById("pending-badge");

    if (token && user) {
      pill.textContent = `analyst: ${user}`;
      pill.classList.remove("hidden");
      btn.textContent = "Sign Out";
      badge.classList.remove("hidden");
    } else {
      pill.classList.add("hidden");
      btn.textContent = "Analyst Sign In";
      badge.classList.add("hidden");
    }
  }

  function openLoginModal(nextTab = null) {
    pendingTabAfterLogin = nextTab;
    document.getElementById("login-error").textContent = "";
    document.getElementById("login-modal").classList.remove("hidden");
  }

  function closeLoginModal() {
    document.getElementById("login-modal").classList.add("hidden");
    pendingTabAfterLogin = null;
  }

  function escapeHtml(val) {
    if (val === null || val === undefined) return "—";
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtUsd(num) {
    const n = Number(num || 0);
    return "$" + n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }

  function fmtPct(prob) {
    return (Number(prob || 0) * 100).toFixed(2) + "%";
  }

  function badgeClass(decision) {
    if (decision === "Block") return "badge-block";
    if (decision === "Verify") return "badge-verify";
    return "badge-approve";
  }

  async function apiFetch(url, options = {}, requireAuth = false) {
    const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
    const token = getToken();
    if (requireAuth && token) {
      headers["Authorization"] = `Bearer ${token}`;
    }
    const res = await fetch(url, { ...options, headers });
    const data = await res.json().catch(() => ({}));
    if (res.status === 401 && requireAuth) {
      clearSession();
      throw new Error("Analyst login required.");
    }
    if (!res.ok) {
      const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || res.statusText);
      throw new Error(detail || `HTTP ${res.status}`);
    }
    return data;
  }

  function renderShapBars(container, reasons) {
    if (!reasons || reasons.length === 0) {
      container.innerHTML = `<div class="muted small">No SHAP drivers available.</div>`;
      return;
    }
    const maxAbs = Math.max(...reasons.map((r) => Math.abs(Number(r.shap_value || 0))), 0.01);
    container.innerHTML = reasons
      .map((r) => {
        const sv = Number(r.shap_value || 0);
        const widthPct = Math.min((Math.abs(sv) / maxAbs) * 48, 48);
        const cls = sv >= 0 ? "pos" : "neg";
        const valStr = r.value === null || r.value === undefined ? "missing" : String(r.value);
        return `
          <div class="shap-row">
            <div class="shap-label" title="${escapeHtml(r.feature)} = ${escapeHtml(valStr)}">
              <strong>${escapeHtml(r.feature)}</strong> <span>(${escapeHtml(valStr)})</span>
            </div>
            <div class="shap-track">
              <div class="shap-center"></div>
              <div class="shap-bar ${cls}" style="width: ${widthPct.toFixed(1)}%"></div>
            </div>
            <div class="shap-val" style="color: ${sv >= 0 ? "var(--block)" : "var(--approve)"}">
              ${sv >= 0 ? "+" : ""}${sv.toFixed(3)}
            </div>
          </div>
        `;
      })
      .join("");
  }

  function renderPredictionResult(data) {
    document.getElementById("result-empty").classList.add("hidden");
    document.getElementById("result-content").classList.remove("hidden");
    document.getElementById("history-card").classList.remove("hidden");
    document.getElementById("shap-card").classList.remove("hidden");

    document.getElementById("result-meta").textContent =
      `Log #${data.log_id} · Raw ${(data.raw_score * 100).toFixed(2)}% · Calibrator: ${data.calibrator_method}`;

    const badge = document.getElementById("decision-badge");
    badge.textContent = data.decision;
    badge.className = `decision-badge ${badgeClass(data.decision)}`;

    document.getElementById("decision-reason").textContent = data.decision_reason;
    document.getElementById("risk-pct").textContent = fmtPct(data.risk_score);

    const fill = document.getElementById("gauge-fill");
    const pctVal = Math.max(1.5, Math.min(data.risk_score * 100, 100));
    fill.style.width = `${pctVal}%`;
    fill.style.background =
      data.decision === "Block"
        ? "var(--block)"
        : data.decision === "Verify"
        ? "var(--verify)"
        : "var(--approve)";

    const tv = Number(data.thresholds?.verify ?? 0.03) * 100;
    const tb = Number(data.thresholds?.block ?? 0.55) * 100;
    document.getElementById("marker-verify").style.left = `${Math.min(tv, 99)}%`;
    document.getElementById("marker-block").style.left = `${Math.min(tb, 99)}%`;
    document.getElementById("gauge-thresholds-label").textContent =
      `Verify ≥ ${tv.toFixed(1)}% · Block ≥ ${tb.toFixed(1)}%`;

    const costs = data.expected_costs || {};
    document.getElementById("cost-grid").innerHTML = `
      <div class="mini-stat"><div class="label">Approve Cost</div><div class="val">${fmtUsd(costs.Approve)}</div></div>
      <div class="mini-stat"><div class="label">Verify Cost</div><div class="val">${fmtUsd(costs.Verify)}</div></div>
      <div class="mini-stat"><div class="label">Block Cost</div><div class="val">${fmtUsd(costs.Block)}</div></div>
      <div class="mini-stat"><div class="label">Expected Exposure</div><div class="val">${fmtUsd(data.expected_dollar_exposure)}</div></div>
    `;

    document.getElementById("card-group-pill").textContent = data.card_group || "unmatched (missing key)";
    const cf = data.computed_features || {};
    const timeSince =
      cf.time_since_last_tx < 0
        ? "First tx"
        : cf.time_since_last_tx < 3600
        ? `${Math.round(cf.time_since_last_tx / 60)} min ago`
        : `${(cf.time_since_last_tx / 3600).toFixed(1)} hr ago`;

    const featureItems = [
      ["Prior Card Txs", cf.card_tx_count],
      ["Txs (Last 1h)", cf.tx_count_1h],
      ["Txs (Last 24h)", cf.tx_count_24h],
      ["Spend (Last 24h)", fmtUsd(cf.amt_sum_24h)],
      ["Amt / Card Mean", `${Number(cf.amt_to_card_mean || 1).toFixed(2)}x`],
      ["Time Since Last", timeSince],
      ["Prior Devices", cf.card_distinct_devices],
      ["New Device Flag", cf.is_new_device_for_card ? "YES (New)" : "No (Known)"],
      ["Round Dollar Flag", cf.is_round_amt ? "Yes" : "No"],
    ];

    document.getElementById("computed-features-grid").innerHTML = featureItems
      .map(
        ([label, val]) => `
        <div class="mini-stat">
          <div class="label">${escapeHtml(label)}</div>
          <div class="val">${escapeHtml(val)}</div>
        </div>`
      )
      .join("");

    renderShapBars(document.getElementById("shap-chart"), data.top_reasons);
  }

  function readFormPayload() {
    const numOrNull = (id) => {
      const raw = document.getElementById(id).value.trim();
      return raw === "" ? null : Number(raw);
    };
    const strOrNull = (id) => {
      const raw = document.getElementById(id).value.trim();
      return raw === "" ? null : raw;
    };
    return {
      TransactionAmt: Number(document.getElementById("TransactionAmt").value),
      ProductCD: strOrNull("ProductCD"),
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

  function applyPreset(name) {
    const preset = PRESETS[name];
    if (!preset) return;
    Object.entries(preset).forEach(([k, v]) => {
      const el = document.getElementById(k);
      if (el) el.value = v === null || v === undefined ? "" : String(v);
    });
  }

  function renderLockedPrompt(container, message) {
    container.innerHTML = `
      <div class="empty-state" style="display:flex; justify-content:space-between; align-items:center; gap:1rem; flex-wrap:wrap;">
        <span>${escapeHtml(message)}</span>
        <button type="button" class="btn-primary inline-signin-btn">Analyst Sign In</button>
      </div>
    `;
    container.querySelector(".inline-signin-btn")?.addEventListener("click", () => openLoginModal(activeTab));
  }

  async function loadHealth() {
    try {
      const h = await apiFetch("/health");
      document.getElementById("system-subtitle").textContent =
        `Model v${h.model_version} · Calibrator: ${h.calibrator_method} · Policy: ${h.policy_mode}`;
    } catch (err) {
      document.getElementById("system-subtitle").textContent = `Backend offline: ${err.message}`;
    }
  }

  async function loadReviewQueue() {
    const container = document.getElementById("review-list");
    if (!getToken()) {
      renderLockedPrompt(container, "Sign in as an analyst to access and action the Review Queue.");
      return;
    }

    const status = document.getElementById("review-status-filter").value;
    const sortBy = document.getElementById("review-sort-filter").value;
    container.innerHTML = `<div class="muted small">Loading queue...</div>`;

    try {
      const data = await apiFetch(
        `/review?status=${encodeURIComponent(status)}&sort_by=${encodeURIComponent(sortBy)}&limit=50`,
        {},
        true
      );
      if (status === "pending") {
        document.getElementById("pending-badge").textContent = String(data.count);
      }

      if (!data.items || data.items.length === 0) {
        container.innerHTML = `<div class="empty-state">No transactions in the <strong>${escapeHtml(status)}</strong> queue.</div>`;
        return;
      }

      container.innerHTML = data.items
        .map((tx) => {
          const topDriver = tx.top_reasons?.[0]
            ? `${tx.top_reasons[0].feature} (${tx.top_reasons[0].shap_value >= 0 ? "+" : ""}${tx.top_reasons[0].shap_value})`
            : "—";
          return `
            <div class="review-item" data-tx-id="${tx.id}">
              <div class="review-top">
                <div class="review-meta">
                  <strong>#${tx.id}</strong>
                  <span class="decision-badge ${badgeClass(tx.decision)}">${escapeHtml(tx.decision)}</span>
                  <span class="pill">${escapeHtml(tx.card_group || "no-group")}</span>
                  <span><strong>${fmtUsd(tx.transaction_amt)}</strong></span>
                  <span class="muted">Risk: <strong>${fmtPct(tx.risk_score)}</strong></span>
                  <span class="muted">Exposure: <strong>${fmtUsd(tx.expected_dollar_exposure)}</strong></span>
                </div>
                <div class="muted small">Status: <strong>${escapeHtml(tx.review_status)}</strong> · Top driver: ${escapeHtml(topDriver)}</div>
              </div>
              <p class="small muted" style="margin: 0.45rem 0 0">${escapeHtml(tx.decision_reason)}</p>
              ${
                tx.review_notes
                  ? `<p class="small" style="margin: 0.35rem 0 0">Note (${escapeHtml(tx.reviewed_by)}): ${escapeHtml(tx.review_notes)}</p>`
                  : ""
              }
              <div class="review-actions">
                <input type="text" class="review-note-input" placeholder="Analyst note (optional)" value="${escapeHtml(tx.review_notes || "")}" />
                <button type="button" class="btn-approve" data-action="approved" data-id="${tx.id}">Approve Genuine</button>
                <button type="button" class="btn-fraud" data-action="confirmed_fraud" data-id="${tx.id}">Confirm Fraud</button>
                <button type="button" class="btn-chip" data-inspect-id="${tx.id}">Inspect SHAP</button>
              </div>
            </div>
          `;
        })
        .join("");

      container.querySelectorAll("[data-action]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const txId = Number(btn.dataset.id);
          const newStatus = btn.dataset.action;
          const card = btn.closest(".review-item");
          const notes = card.querySelector(".review-note-input")?.value.trim() || null;
          btn.disabled = true;
          try {
            await apiFetch(
              `/review/${txId}`,
              {
                method: "POST",
                body: JSON.stringify({
                  review_status: newStatus,
                  review_notes: notes,
                }),
              },
              true
            );
            await Promise.all([loadReviewQueue(), loadSummary()]);
          } catch (err) {
            alert(`Review update failed: ${err.message}`);
            btn.disabled = false;
          }
        });
      });

      container.querySelectorAll("[data-inspect-id]").forEach((btn) => {
        btn.addEventListener("click", () => openInspectModal(Number(btn.dataset.inspectId)));
      });
    } catch (err) {
      renderLockedPrompt(container, err.message);
    }
  }

  async function loadSummary() {
    const kpiBox = document.getElementById("summary-kpis");
    if (!getToken()) {
      renderLockedPrompt(kpiBox, "Sign in as an analyst to view Summary KPIs and History.");
      document.getElementById("decision-mix-bar").innerHTML = "";
      document.getElementById("top-drivers-chart").innerHTML = "";
      document.getElementById("policy-details").innerHTML = "";
      return;
    }

    try {
      const s = await apiFetch("/summary", {}, true);
      document.getElementById("pending-badge").textContent = String(s.review_counts?.pending ?? 0);

      const kpis = [
        ["Total Scored", s.total_transactions],
        ["Total Volume", fmtUsd(s.total_volume_usd)],
        ["Flagged Volume", fmtUsd(s.flagged_volume_usd)],
        ["Est. Cost Saved", fmtUsd(s.estimated_cost_saved_usd)],
        ["Avg Fraud Risk", fmtPct(s.avg_risk_score)],
        ["Pending Reviews", s.review_counts?.pending ?? 0],
      ];

      kpiBox.innerHTML = kpis
        .map(
          ([label, val]) => `
          <div class="kpi-card">
            <div class="kpi-label">${escapeHtml(label)}</div>
            <div class="kpi-value">${escapeHtml(val)}</div>
          </div>`
        )
        .join("");

      const rates = s.decision_rates_pct || {};
      const counts = s.decision_counts || {};
      document.getElementById("decision-mix-bar").innerHTML = `
        <div class="mix-bar">
          <div style="width:${rates.Approve || 0}%; background:var(--approve)" title="Approve"></div>
          <div style="width:${rates.Verify || 0}%; background:var(--verify)" title="Verify"></div>
          <div style="width:${rates.Block || 0}%; background:var(--block)" title="Block"></div>
        </div>
        <div class="mix-legend">
          <span>Approve: <strong>${counts.Approve || 0}</strong> (${rates.Approve || 0}%)</span>
          <span>Verify: <strong>${counts.Verify || 0}</strong> (${rates.Verify || 0}%)</span>
          <span>Block: <strong>${counts.Block || 0}</strong> (${rates.Block || 0}%)</span>
        </div>
      `;

      const drivers = s.top_risk_drivers || [];
      const maxHits = Math.max(...drivers.map((d) => d.flagged_hits), 1);
      document.getElementById("top-drivers-chart").innerHTML =
        drivers.length === 0
          ? `<div class="muted small">No flagged transactions yet.</div>`
          : drivers
              .map(
                (d) => `
              <div class="driver-row">
                <div>${escapeHtml(d.feature)}</div>
                <div class="driver-track"><div class="driver-fill" style="width:${(d.flagged_hits / maxHits) * 100}%"></div></div>
                <div style="text-align:right">${d.flagged_hits}</div>
              </div>`
              )
              .join("");

      document.getElementById("policy-mode-pill").textContent = s.policy_mode;
      const ca = s.cost_assumptions || {};
      const bt = s.baseline_thresholds || {};
      const policyItems = [
        ["Model Version", `v${s.model_version}`],
        ["Calibrator", s.calibrator_method],
        ["Verify Cutoff", bt.t_verify != null ? fmtPct(bt.t_verify) : "—"],
        ["Block Cutoff", bt.t_block != null ? fmtPct(bt.t_block) : "—"],
        ["Verify Fee (F)", fmtUsd(ca.F)],
        ["2FA Slip-Through (s)", fmtPct(ca.s)],
        ["2FA Drop-Off (d)", fmtPct(ca.d)],
        ["Profit Margin (m)", fmtPct(ca.m)],
        ["Annoyance Cost (K)", fmtUsd(ca.K)],
        ["Confirmed Frauds", s.review_counts?.confirmed_fraud ?? 0],
      ];
      document.getElementById("policy-details").innerHTML = policyItems
        .map(
          ([k, v]) => `
          <div class="mini-stat">
            <div class="label">${escapeHtml(k)}</div>
            <div class="val">${escapeHtml(v)}</div>
          </div>`
        )
        .join("");
    } catch (err) {
      renderLockedPrompt(kpiBox, err.message);
    }
  }

  async function loadHistoryTable() {
    const tbody = document.getElementById("history-tbody");
    if (!getToken()) {
      tbody.innerHTML = `<tr><td colspan="8" class="muted">Analyst sign-in required to view transaction history.</td></tr>`;
      return;
    }

    const dec = document.getElementById("history-decision-filter").value;
    const qs = dec ? `?limit=25&decision=${encodeURIComponent(dec)}` : "?limit=25";
    try {
      const data = await apiFetch(`/history${qs}`, {}, true);
      if (!data.items || data.items.length === 0) {
        tbody.innerHTML = `<tr><td colspan="8" class="muted">No transactions logged yet.</td></tr>`;
        return;
      }
      tbody.innerHTML = data.items
        .map(
          (tx) => `
          <tr data-row-id="${tx.id}">
            <td>#${tx.id}</td>
            <td><span class="pill">${escapeHtml(tx.card_group || "—")}</span></td>
            <td>${fmtUsd(tx.transaction_amt)}</td>
            <td>${fmtPct(tx.risk_score)}</td>
            <td>${fmtUsd(tx.expected_dollar_exposure)}</td>
            <td><span class="decision-badge ${badgeClass(tx.decision)}">${escapeHtml(tx.decision)}</span></td>
            <td>${escapeHtml(tx.review_status)}</td>
            <td class="muted small">${escapeHtml(tx.created_at.replace("T", " ").slice(0, 19))}</td>
          </tr>`
        )
        .join("");

      tbody.querySelectorAll("tr[data-row-id]").forEach((tr) => {
        tr.addEventListener("click", () => openInspectModal(Number(tr.dataset.rowId)));
      });
    } catch (err) {
      tbody.innerHTML = `<tr><td colspan="8" class="error-text">${escapeHtml(err.message)}</td></tr>`;
    }
  }

  async function openInspectModal(txId) {
    const modal = document.getElementById("inspect-modal");
    const title = document.getElementById("modal-title");
    const body = document.getElementById("modal-body");
    title.textContent = `Transaction #${txId}`;
    body.innerHTML = `<div class="muted small">Loading...</div>`;
    modal.classList.remove("hidden");

    try {
      const tx = await apiFetch(`/transactions/${txId}`, {}, true);
      body.innerHTML = `
        <p><span class="decision-badge ${badgeClass(tx.decision)}">${escapeHtml(tx.decision)}</span>
           &nbsp;<strong>${fmtUsd(tx.transaction_amt)}</strong> · Risk <strong>${fmtPct(tx.risk_score)}</strong> · Exposure <strong>${fmtUsd(tx.expected_dollar_exposure)}</strong></p>
        <p class="small">${escapeHtml(tx.decision_reason)}</p>
        <h3 class="subheading">Top SHAP Drivers</h3>
        <div id="modal-shap" class="shap-chart"></div>
        <h3 class="subheading">Computed History Features</h3>
        <pre class="mini-stat small" style="overflow:auto">${escapeHtml(JSON.stringify(tx.computed_features, null, 2))}</pre>
      `;
      renderShapBars(document.getElementById("modal-shap"), tx.top_reasons);
    } catch (err) {
      body.innerHTML = `<div class="error-text">${escapeHtml(err.message)}</div>`;
    }
  }

  function closeModal() {
    document.getElementById("inspect-modal").classList.add("hidden");
  }

  function switchTab(tabName) {
    activeTab = tabName;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const active = b.dataset.tab === tabName;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tabName}`);
    });
    if (tabName === "review") loadReviewQueue();
    if (tabName === "summary") {
      loadSummary();
      loadHistoryTable();
    }
  }

  async function verifyStoredSession() {
    if (!getToken()) {
      updateAuthUI();
      return;
    }
    try {
      const me = await apiFetch("/auth/me", {}, true);
      sessionStorage.setItem(USER_KEY, me.username);
      updateAuthUI();
      loadSummary();
    } catch {
      clearSession();
    }
  }

  function init() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
    });

    document.getElementById("auth-btn").addEventListener("click", () => {
      if (getToken()) {
        clearSession();
        if (activeTab === "review") loadReviewQueue();
        if (activeTab === "summary") {
          loadSummary();
          loadHistoryTable();
        }
      } else {
        openLoginModal(activeTab);
      }
    });

    document.getElementById("login-close").addEventListener("click", closeLoginModal);
    document.getElementById("login-backdrop").addEventListener("click", closeLoginModal);

    document.getElementById("login-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const errEl = document.getElementById("login-error");
      const btn = document.getElementById("login-submit");
      errEl.textContent = "";
      btn.disabled = true;
      try {
        const res = await apiFetch("/auth/login", {
          method: "POST",
          body: JSON.stringify({
            username: document.getElementById("login-username").value.trim(),
            password: document.getElementById("login-password").value,
          }),
        });
        setSession(res.access_token, res.username);
        const nextTab = pendingTabAfterLogin;
        closeLoginModal();
        await loadSummary();
        if (nextTab === "review" || activeTab === "review") await loadReviewQueue();
        if (nextTab === "summary" || activeTab === "summary") await loadHistoryTable();
      } catch (err) {
        errEl.textContent = err.message;
      } finally {
        btn.disabled = false;
      }
    });

    document.getElementById("predict-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const errEl = document.getElementById("form-error");
      const btn = document.getElementById("submit-btn");
      errEl.textContent = "";
      btn.disabled = true;
      btn.textContent = "Scoring...";
      try {
        const payload = readFormPayload();
        const result = await apiFetch("/predict", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        renderPredictionResult(result);
        if (getToken()) loadSummary();
      } catch (err) {
        errEl.textContent = err.message;
      } finally {
        btn.disabled = false;
        btn.textContent = "Score Payment";
      }
    });

    document.getElementById("review-status-filter").addEventListener("change", loadReviewQueue);
    document.getElementById("review-sort-filter").addEventListener("change", loadReviewQueue);
    document.getElementById("refresh-review-btn").addEventListener("click", loadReviewQueue);
    document.getElementById("refresh-summary-btn").addEventListener("click", () => {
      loadSummary();
      loadHistoryTable();
    });
    document.getElementById("history-decision-filter").addEventListener("change", loadHistoryTable);
    document.getElementById("modal-close").addEventListener("click", closeModal);
    document.getElementById("modal-backdrop").addEventListener("click", closeModal);

    loadHealth();
    verifyStoredSession();
  }

  document.addEventListener("DOMContentLoaded", init);
})();