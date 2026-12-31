const $ = (s) => document.querySelector(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const money = (v) => "$" + Number(v || 0).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
let token = sessionStorage.getItem("token");
let currentUser = sessionStorage.getItem("username") || "";

const base = {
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
};

const PRODUCT_OPTIONS = [
  ["W", "W — Web"],
  ["H", "H — Home"],
  ["C", "C — Card"],
  ["S", "S — Service"],
  ["R", "R — Recurring"],
];

const DATALISTS = {
  card4: "card4-list",
  card6: "card6-list",
  DeviceType: "device-type-list",
};

const presets = [
  ["Everyday grocery", "$52 from the usual computer", {}],
  [
    "Big spend on a new phone",
    "$1,850 to a protonmail address",
    { TransactionAmt: 1850, R_emaildomain: "protonmail.com", DeviceType: "mobile", DeviceInfo: "iOS Device" },
  ],
  [
    "Unfamiliar card",
    "$640 by credit card from Linux",
    {
      TransactionAmt: 640,
      ProductCD: "C",
      card1: 9500,
      card2: 555,
      card4: "mastercard",
      card5: 199,
      card6: "credit",
      addr1: 204,
      P_emaildomain: "yahoo.com",
      R_emaildomain: "mail.ru",
      DeviceInfo: "Linux",
    },
  ],
];

const names = {
  TransactionAmt: "Amount (USD)",
  ProductCD: "Product code",
  P_emaildomain: "Buyer’s email domain",
  R_emaildomain: "Recipient’s email domain",
  DeviceType: "Device type",
  DeviceInfo: "Device",
  card1: "Card ID",
  card2: "Card code 2",
  card3: "Card code 3",
  card4: "Card network",
  card5: "Card code 5",
  card6: "Debit or credit",
  addr1: "Billing region",
  addr2: "Billing country code",
  is_round_amt: "Round-number amount",
  card_tx_count: "Past payments on card",
  tx_count_1h: "Payments in last hour",
  tx_count_24h: "Payments in last day",
  amt_sum_24h: "Spend in last day",
  amt_to_card_mean: "Amount vs card’s usual",
  time_since_last_tx: "Time since last payment",
  card_distinct_devices: "Devices used",
  is_new_device_for_card: "New device",
};

const mainFields = ["TransactionAmt", "ProductCD", "P_emaildomain", "R_emaildomain", "DeviceType", "DeviceInfo"];

for (const k of Object.keys(base)) {
  const fieldId = `field-${k}`;
  let input;
  if (k === "ProductCD") {
    input = `<select id="${fieldId}" name="${k}">${PRODUCT_OPTIONS.map(([val, text]) => `<option value="${val}">${text}</option>`).join("")}</select>`;
  } else {
    const isNum = typeof base[k] === "number";
    const listAttr = DATALISTS[k] ? `list="${DATALISTS[k]}"` : "";
    const reqAttr = k === "TransactionAmt" ? 'required min="0.01"' : "";
    input = `<input id="${fieldId}" name="${k}" ${isNum ? 'type="number" step="any"' : ""} ${listAttr} ${reqAttr}>`;
  }
  $(mainFields.includes(k) ? "#main-fields" : "#more-fields").insertAdjacentHTML(
    "beforeend",
    `<label for="${fieldId}">${esc(names[k])}${input}</label>`
  );
}

const form = $("#form");
const fill = (v) => Object.entries({ ...base, ...v }).forEach(([k, x]) => (form.elements[k].value = x));
fill({});

presets.forEach(([title, text, values]) => {
  const b = document.createElement("button");
  b.type = "button";
  b.innerHTML = `<b>${esc(title)}</b><br><span class="muted">${esc(text)}</span>`;
  b.onclick = () => {
    fill(values);
    form.requestSubmit();
  };
  $("#presets").append(b);
});

async function api(url, body) {
  const headers = {
    "Content-Type": "application/json",
    ...(token && { Authorization: `Bearer ${token}` }),
  };
  const res = await fetch(url, body ? { method: "POST", headers, body: JSON.stringify(body) } : { headers });
  const data = await res.json().catch(() => ({}));
  if (res.status === 401 && token && url !== "/auth/login") setToken(null, "");
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Request failed (${res.status}).`);
  return data;
}

const bars = (rows) => {
  const max = Math.max(...rows.map((r) => Number(r[1]) || 0), 0.001);
  return rows
    .map(
      ([lbl, v, text, color]) =>
        `<div class="bar"><span>${esc(lbl)}</span><span><i style="width:${((Number(v) || 0) / max) * 100}%;background:${esc(color || "")}"></i></span><span>${esc(text ?? v)}</span></div>`
    )
    .join("");
};

const label = (f) => names[f] || f;

function renderDriversHtml(reasons) {
  if (!reasons || !reasons.length) return '<p class="muted small">No feature drivers available.</p>';
  const max = Math.max(...reasons.map((r) => Math.abs(Number(r.shap_value) || 0)), 0.001);
  return reasons
    .map((r) => {
      const val = Number(r.shap_value) || 0;
      const up = val > 0;
      return `<div class="bar"><span>${esc(label(r.feature))}</span><span><i style="width:${(Math.abs(val) / max) * 100}%;background:${up ? "#dc2626" : "#16a34a"}"></i></span><span>${up ? "Risk ↑" : "Risk ↓"}</span></div>`;
    })
    .join("");
}

function renderHistoryKv(feats) {
  const entries = Object.entries(feats || {});
  if (!entries.length) return "";
  return `<details><summary>Card history signals</summary><div class="kv-grid">${entries
    .map(([k, v]) => `<div class="kv-box"><div class="k">${esc(label(k))}</div><div class="v">${esc(v)}</div></div>`)
    .join("")}</div></details>`;
}

form.onsubmit = async (e) => {
  e.preventDefault();
  $("#error").textContent = "";
  const btn = $("#submit-btn");
  btn.disabled = true;
  const body = Object.fromEntries(
    Object.keys(base).map((k) => {
      const v = form.elements[k].value.trim();
      return [k, v === "" ? null : typeof base[k] === "number" ? Number(v) : v];
    })
  );
  try {
    const d = await api("/predict", body);
    const title =
      { Approve: "✓ Payment approved", Verify: "! Verify with customer", Block: "✕ Payment blocked" }[d.decision] ||
      d.decision;
    $("#result").innerHTML = `<div class="verdict ${esc(d.decision)}">${esc(title)}</div>
      <p><span class="big">${(Number(d.risk_score || 0) * 100).toFixed(1)}%</span> fraud risk</p>
      <p class="muted small">${esc(d.decision_reason || "")}</p>
      <h2>Expected cost of each choice</h2>
      ${bars(Object.entries(d.expected_costs || {}).map(([k, v]) => [k, v, money(v)]))}
      <p class="muted small">The cheapest choice wins, so larger payments are treated more strictly.</p>
      <h2>Main reasons</h2>
      ${renderDriversHtml(d.top_reasons)}
      <p class="muted small">${Number(d.history_matches_used ?? 0)} earlier payments found for card <code>${esc(d.card_group || "isolated")}</code>.</p>
      ${renderHistoryKv(d.computed_features)}`;
    if (token) refreshPendingBadge();
  } catch (err) {
    $("#error").textContent = err.message;
  } finally {
    btn.disabled = false;
  }
};

function renderTable(items, review) {
  if (!items.length) return '<p class="muted">Nothing here yet.</p>';
  return `<div class="scroll"><table>
    <thead><tr>
      <th>ID</th>
      <th>Card</th>
      <th>Amount</th>
      <th>Risk</th>
      <th>Decision</th>
      <th>${review ? "Signal &amp; Action" : "Status &amp; Time"}</th>
    </tr></thead>
    <tbody>${items
      .map((t) => {
        const ctx = review
          ? `<div class="small muted" style="margin-bottom:.35rem">${esc(t.decision_reason || t.review_status)}</div>
             <div class="action-group">
               <input type="text" class="note-input" placeholder="Note (optional)" value="${esc(t.review_notes || "")}">
               <button type="button" class="btn-sm" data-id="${Number(t.id)}" data-s="approved">Genuine</button>
               <button type="button" class="btn-sm" data-id="${Number(t.id)}" data-s="confirmed_fraud">Fraud</button>
             </div>`
          : `<div>${esc(t.review_status)}</div><div class="small muted">${esc(new Date(t.created_at).toLocaleString())}</div>`;
        return `<tr class="clickable" data-inspect-id="${Number(t.id)}">
          <td>#${Number(t.id)}</td>
          <td>${esc(t.card_group || "isolated")}</td>
          <td>${money(t.transaction_amt)}</td>
          <td>${(Number(t.risk_score || 0) * 100).toFixed(1)}%</td>
          <td><span class="tag ${esc(t.decision)}">${esc(t.decision)}</span></td>
          <td>${ctx}</td>
        </tr>`;
      })
      .join("")}</tbody>
  </table></div>`;
}

async function inspectTransaction(txId) {
  try {
    const item = await api(`/transactions/${Number(txId)}`);
    $("#inspect-title").textContent = `Transaction #${item.id} — ${item.decision}`;
    $("#inspect-body").innerHTML = `
      <div class="verdict ${esc(item.decision)}" style="font-size:1.1rem">${esc(item.decision)} · ${(Number(item.risk_score || 0) * 100).toFixed(1)}% risk</div>
      <p class="muted small">${esc(item.decision_reason || "")}</p>
      <div class="kv-grid">
        <div class="kv-box"><div class="k">Amount</div><div class="v">${money(item.transaction_amt)}</div></div>
        <div class="kv-box"><div class="k">Exposure</div><div class="v">${money(item.expected_dollar_exposure)}</div></div>
        <div class="kv-box"><div class="k">Card group</div><div class="v">${esc(item.card_group || "isolated")}</div></div>
        <div class="kv-box"><div class="k">Review status</div><div class="v">${esc(item.review_status)}</div></div>
        <div class="kv-box"><div class="k">Reviewed by</div><div class="v">${esc(item.reviewed_by || "—")}</div></div>
        <div class="kv-box"><div class="k">Notes</div><div class="v">${esc(item.review_notes || "—")}</div></div>
      </div>
      <h2>Main reasons</h2>
      ${renderDriversHtml(item.top_reasons)}
      ${renderHistoryKv(item.computed_features)}
    `;
    $("#inspect-dialog").showModal();
  } catch (err) {
    showErr(err);
  }
}

async function refreshPendingBadge() {
  const badge = $("#pending-badge");
  if (!token) {
    badge.classList.add("hidden");
    return;
  }
  try {
    const res = await api("/review?status=pending&limit=500");
    const count = Number(res.count || 0);
    badge.textContent = String(count);
    badge.classList.toggle("hidden", count === 0);
  } catch {
    badge.classList.add("hidden");
  }
}

async function loadCases() {
  $("#case-error").textContent = "";
  if (!token) return ($("#case-list").innerHTML = '<p class="card">Sign in to review cases.</p>');
  const status = $("#case-status").value;
  const sortBy = $("#case-sort").value;
  const data = await api(`/review?status=${encodeURIComponent(status)}&sort_by=${encodeURIComponent(sortBy)}`);
  $("#case-list").innerHTML = `<div class="card">${renderTable(data.items || [], true)}</div>`;
  if (status === "pending") {
    const badge = $("#pending-badge");
    badge.textContent = String(data.count || 0);
    badge.classList.toggle("hidden", (data.count || 0) === 0);
  } else {
    refreshPendingBadge();
  }
}

$("#case-list").onclick = async (e) => {
  if (e.target.closest("input")) return;
  const btn = e.target.closest("button[data-id]");
  if (btn) {
    const { id, s } = btn.dataset;
    const noteEl = btn.closest("td")?.querySelector(".note-input");
    const note = noteEl ? noteEl.value.trim() : "";
    $("#case-error").textContent = "";
    btn.disabled = true;
    try {
      await api(`/review/${id}`, { review_status: s, review_notes: note || null });
      await loadCases();
    } catch (err) {
      $("#case-error").textContent = err.message;
      btn.disabled = false;
    }
    return;
  }
  const row = e.target.closest("tr[data-inspect-id]");
  if (row) inspectTransaction(row.dataset.inspectId);
};

async function loadDash() {
  $("#dash-error").textContent = "";
  const m = await api("/model-info");
  const pct = (v) => (v == null ? "n/a" : `${v}%`);
  const stat = (n, t) => `<div class="card"><div class="big">${esc(n)}</div><div class="muted small">${esc(t)}</div></div>`;
  let html = `<h2>Model on unseen test data</h2>
    <div class="row three">
      ${stat(m.roc_auc != null ? Number(m.roc_auc).toFixed(3) : "n/a", "ROC-AUC")}
      ${stat(m.pr_auc != null ? Number(m.pr_auc).toFixed(3) : "n/a", "PR-AUC")}
      ${stat(pct(m.fraud_recall_pct), "of fraud verified or blocked")}
    </div>`;
  if (!token) {
    $("#dash-body").innerHTML = html + '<p class="card">Sign in to see live activity.</p>';
    return;
  }
  const [s, h, ev] = await Promise.all([api("/summary"), api("/history?limit=15"), api("/auth/events?limit=10")]);
  const c = s.decision_counts || { Approve: 0, Verify: 0, Block: 0 };
  const total = Number(s.total_transactions || 0);
  const donutGradient =
    total > 0
      ? (() => {
          const a = (c.Approve / total) * 100;
          const v = a + (c.Verify / total) * 100;
          return `conic-gradient(#16a34a 0 ${a}%,#d97706 0 ${v}%,#dc2626 0)`;
        })()
      : "conic-gradient(#e2e8f0 0 100%)";

  const bands = s.risk_bands || [0, 0, 0, 0, 0];
  const bandRows = ["Under 5%", "5–15%", "15–30%", "30–60%", "60% or more"].map((n, i) => [n, bands[i] || 0]);
  const driverRows = (s.top_drivers || []).map(([f, x]) => [label(f), x, Number(x).toFixed(0)]);

  html += `<h2>Live activity</h2>
    <div class="row three">
      ${stat(total, "payments checked")}
      ${stat(money(s.total_volume_usd), "total value")}
      ${stat(money(s.total_expected_exposure_usd), "expected fraud exposure")}
    </div>
    <div class="row two">
      <div class="card">
        <h2>Decisions</h2>
        <div class="donut" style="--g:${donutGradient}"></div>
        ${total === 0 ? '<p class="muted small" style="text-align:center">No payments checked yet.</p>' : ""}
        ${bars([["Approve", c.Approve, null, "#16a34a"], ["Verify", c.Verify, null, "#d97706"], ["Block", c.Block, null, "#dc2626"]])}
      </div>
      <div class="card">
        <h2>Payments by risk level</h2>
        ${bars(bandRows)}
        <h2 style="margin-top:1.1rem">What pushes risk up most</h2>
        ${driverRows.length ? bars(driverRows) : '<p class="muted small">No flagged payments yet.</p>'}
      </div>
    </div>
    <div class="card" style="margin-bottom:1rem">
      <h2>Latest payments</h2>
      ${renderTable(h.items || [], false)}
    </div>
    <div class="card">
      <h2>Recent sign-ins</h2>
      ${
        (ev.items || []).length
          ? `<div class="scroll"><table><thead><tr><th>ID</th><th>User</th><th>Outcome</th><th>IP</th><th>Agent</th><th>Time</th></tr></thead><tbody>${ev.items
              .map(
                (e) =>
                  `<tr><td>#${Number(e.id)}</td><td>${esc(e.username)}</td><td>${e.success ? "Success" : "Failed"}</td><td>${esc(e.client_ip || "—")}</td><td>${esc((e.user_agent || "—").slice(0, 38))}</td><td>${esc(new Date(e.created_at).toLocaleString())}</td></tr>`
              )
              .join("")}</tbody></table></div>`
          : '<p class="muted">No sign-in events recorded yet.</p>'
      }
    </div>`;
  $("#dash-body").innerHTML = html;
}

$("#dash-body").onclick = (e) => {
  const row = e.target.closest("tr[data-inspect-id]");
  if (row) inspectTransaction(row.dataset.inspectId);
};

const showErr = (err) => {
  const id = $("section.on").id;
  if (id === "cases") $("#case-error").textContent = err.message;
  else if (id === "dash") $("#dash-error").textContent = err.message;
  else $("#error").textContent = err.message;
};

const load = () => {
  const id = $("section.on").id;
  if (id === "cases") loadCases().catch(showErr);
  if (id === "dash") loadDash().catch(showErr);
};

function setToken(t, user = "") {
  token = t;
  currentUser = t ? user : "";
  if (t) {
    sessionStorage.setItem("token", t);
    sessionStorage.setItem("username", currentUser);
    $("#user-pill").textContent = currentUser;
    $("#user-pill").classList.remove("hidden");
  } else {
    sessionStorage.removeItem("token");
    sessionStorage.removeItem("username");
    $("#user-pill").classList.add("hidden");
  }
  $("#auth").textContent = t ? "Sign out" : "Sign in";
}

document.querySelectorAll("[data-tab]").forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll("[data-tab], section").forEach((el) =>
      el.classList.toggle("on", el === b || el.id === b.dataset.tab)
    );
    load();
  };
});

$("#case-status").onchange = () => loadCases().catch(showErr);
$("#case-sort").onchange = () => loadCases().catch(showErr);
$("#refresh-cases").onclick = () => loadCases().catch(showErr);
$("#refresh-dash").onclick = () => loadDash().catch(showErr);

$("#auth").onclick = () => {
  if (token) {
    setToken(null, "");
    refreshPendingBadge();
    load();
  } else {
    $("#login-error").textContent = "";
    $("#login").showModal();
  }
};

$("#cancel").onclick = () => $("#login").close();
$("#inspect-close").onclick = () => $("#inspect-dialog").close();

["login", "inspect-dialog"].forEach((id) => {
  const dlg = document.getElementById(id);
  dlg.addEventListener("click", (e) => {
    const r = dlg.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) {
      dlg.close();
    }
  });
});

$("#login-form").onsubmit = async (e) => {
  e.preventDefault();
  $("#login-error").textContent = "";
  const btn = $("#login-submit");
  btn.disabled = true;
  try {
    const res = await api("/auth/login", Object.fromEntries(new FormData(e.target)));
    setToken(res.access_token, res.username);
    $("#login").close();
    e.target.reset();
    refreshPendingBadge();
    load();
  } catch (err) {
    $("#login-error").textContent = err.message;
  } finally {
    btn.disabled = false;
  }
};

(async () => {
  if (token) {
    try {
      const me = await api("/auth/me");
      setToken(token, me.username);
      refreshPendingBadge();
    } catch {
      setToken(null, "");
    }
  } else {
    setToken(null, "");
  }
})();