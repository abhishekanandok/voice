// Arogya Voice console — vanilla JS (no build step).
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const api = async (path, opts = {}) => {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)) : r.statusText);
  return data;
};
const fmt = (d) => (d ? new Date(d).toLocaleString("en-IN", { dateStyle: "medium", timeStyle: "short" }) : "");

let patients = [];
let selected = null;
let editing = null;
let pc = null;
let currentCallId = null;

// ------------------------------------------------------------------ tabs
document.querySelectorAll(".tab").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".tabpane").forEach((p) => p.classList.toggle("active", p.id === "tab-" + b.dataset.tab));
    if (b.dataset.tab === "kb") loadKB();
    if (b.dataset.tab === "calls") loadCalls();
  })
);

// ------------------------------------------------------------------ patients
async function loadPatients() {
  patients = await api("/api/patients?q=" + encodeURIComponent($("#patient-search").value));
  $("#patient-list").innerHTML = patients
    .map((p) => `<li data-id="${p._id}" class="${selected?._id === p._id ? "active" : ""}">${esc(p.name)}<small>${esc(p.phone)} · ${esc(p.preferred_language)}</small></li>`)
    .join("");
}
$("#patient-search").addEventListener("input", loadPatients);
$("#patient-list").addEventListener("click", (e) => {
  const li = e.target.closest("li");
  if (li) selectPatient(li.dataset.id);
});

async function selectPatient(id) {
  const d = await api("/api/patients/" + id);
  selected = d.patient;
  editing = null;
  $("#patient-form").classList.add("hidden");
  $("#patient-empty").classList.add("hidden");
  $("#patient-detail").classList.remove("hidden");
  const p = d.patient;
  $("#pd-name").textContent = p.name;
  $("#pd-meta").textContent = `${p.phone} · DOB ${p.dob} · ${p.gender || "—"} · ${p.city || ""} · language: ${p.preferred_language}`;
  const meds = (p.medications || []).map((m) => [m.name, m.dose, m.frequency].filter(Boolean).join(" ")).join("; ");
  $("#pd-clinical").innerHTML = `
    <b>Conditions</b><span>${esc((p.conditions || []).join(", ") || "—")}</span>
    <b>Medications</b><span>${esc(meds || "—")}</span>
    <b>Allergies</b><span>${esc((p.allergies || []).join(", ") || "—")}</span>
    <b>Notes</b><span>${esc(p.notes || "—")}</span>
    <b>Recording consent</b><span>${p.consent_recording ? "yes" : "no"}</span>`;
  $("#pd-facts").innerHTML =
    d.facts
      .map(
        (f) => `<li><span><span class="badge ${f.status}">${f.status}</span> <b>${esc(f.type)}</b>: ${esc(f.value)}</span>
        ${f.status === "needs_review" ? `<span class="row"><button data-fact="${f._id}" data-s="active">Approve</button><button data-fact="${f._id}" data-s="rejected" class="danger">Reject</button></span>` : ""}</li>`
      )
      .join("") || '<li class="muted">No facts yet. They are extracted after each call.</li>';
  $("#pd-appts").innerHTML =
    d.appointments.map((a) => `<li>${fmt(a.starts_at)} — ${esc(a.doctor)} <span class="badge">${a.status}</span></li>`).join("") || '<li class="muted">None</li>';
  $("#pd-calls").innerHTML =
    d.calls
      .map((c) => `<li>${fmt(c.started_at)} · ${c.channel} · ${c.status}${c.escalated ? " · ⚠️ escalated" : ""}<br><span class="muted small">${esc(c.summary || "")}</span></li>`)
      .join("") || '<li class="muted">No calls yet</li>';
  $("#call-patient").textContent = `Patient: ${p.name} (${p.phone})`;
  $("#btn-web-call").disabled = !!pc;
  $("#btn-phone-call").disabled = !!pc;
  loadPatients();
}

$("#pd-facts").addEventListener("click", async (e) => {
  const b = e.target.closest("button[data-fact]");
  if (!b) return;
  await api(`/api/facts/${b.dataset.fact}/review`, { method: "POST", body: JSON.stringify({ status: b.dataset.s }) });
  selectPatient(selected._id);
});

function openForm(p) {
  editing = p;
  const f = $("#patient-form");
  f.reset();
  $("#form-title").textContent = p ? "Edit patient" : "New patient";
  if (p) {
    for (const k of ["name", "phone", "dob", "gender", "preferred_language", "city", "notes"]) f.elements[k].value = p[k] || "";
    f.elements.conditions.value = (p.conditions || []).join(", ");
    f.elements.allergies.value = (p.allergies || []).join(", ");
    f.elements.medications.value = (p.medications || []).map((m) => [m.name, m.dose, m.frequency].join(" | ")).join("\n");
    f.elements.consent_recording.checked = !!p.consent_recording;
  }
  $("#patient-empty").classList.add("hidden");
  $("#patient-detail").classList.add("hidden");
  f.classList.remove("hidden");
}
$("#btn-new-patient").addEventListener("click", () => openForm(null));
$("#btn-edit").addEventListener("click", () => openForm(selected));
$("#btn-cancel-form").addEventListener("click", () => (selected ? selectPatient(selected._id) : location.reload()));
$("#btn-delete").addEventListener("click", async () => {
  if (!confirm(`Delete ${selected.name} and ALL their call history and memory?`)) return;
  await api("/api/patients/" + selected._id, { method: "DELETE" });
  location.reload();
});

$("#patient-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = e.target.elements;
  const split = (s) => s.split(",").map((x) => x.trim()).filter(Boolean);
  const body = {
    name: f.name.value, phone: f.phone.value, dob: f.dob.value, gender: f.gender.value,
    preferred_language: f.preferred_language.value, city: f.city.value, notes: f.notes.value,
    conditions: split(f.conditions.value), allergies: split(f.allergies.value),
    medications: f.medications.value.split("\n").map((l) => l.split("|").map((x) => x.trim())).filter((x) => x[0]).map(([name, dose = "", frequency = ""]) => ({ name, dose, frequency })),
    consent_recording: f.consent_recording.checked,
  };
  try {
    const p = editing ? await api("/api/patients/" + editing._id, { method: "PUT", body: JSON.stringify(body) }) : await api("/api/patients", { method: "POST", body: JSON.stringify(body) });
    await loadPatients();
    selectPatient(p._id);
  } catch (err) {
    alert(err.message);
  }
});

// ------------------------------------------------------------------ live events
const live = $("#live");
function addLive(html) {
  live.insertAdjacentHTML("beforeend", html);
  live.scrollTop = live.scrollHeight;
}
function connectEvents() {
  const ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws/events");
  ws.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    if (currentCallId && ev.call_id !== currentCallId && !$("#show-all").checked) return;
    if (ev.kind === "stt" && ev.data?.text) return addLive(`<div class="bubble user">🧑 ${esc(ev.data.text)}</div>`);
    if (ev.kind === "llm_res" && ev.data?.text) return addLive(`<div class="bubble bot">🤖 ${esc(ev.data.text)}</div>`);
    if (ev.kind === "tts" && ev.message.startsWith("scripted greeting")) {
      const t = ev.message.split(": ").slice(1).join(": ").replace(/^'|'$/g, "");
      return addLive(`<div class="bubble bot">🤖 ${esc(t)}</div>`);
    }
    if (!$("#show-all").checked && ["vad", "tts", "info"].includes(ev.kind)) return;
    addLive(`<div class="ev ${ev.kind}">${new Date(ev.ts * 1000).toLocaleTimeString()} ${esc(ev.kind.toUpperCase())} ${esc(ev.message)}</div>`);
  };
  ws.onclose = () => setTimeout(connectEvents, 1500);
}
connectEvents();

// ------------------------------------------------------------------ web call (WebRTC)
function setCallUI(active, text) {
  $("#btn-web-call").disabled = active || !selected;
  $("#btn-phone-call").disabled = active || !selected;
  $("#btn-hangup").classList.toggle("hidden", !active);
  $("#call-status").textContent = text;
  $("#call-status").classList.toggle("live", active);
}

function waitIce(pc) {
  if (pc.iceGatheringState === "complete") return Promise.resolve();
  return new Promise((res) => {
    const t = setTimeout(res, 2000);
    pc.addEventListener("icegatheringstatechange", () => {
      if (pc.iceGatheringState === "complete") { clearTimeout(t); res(); }
    });
  });
}

$("#btn-web-call").addEventListener("click", async () => {
  if (!selected) return;
  live.innerHTML = "";
  setCallUI(true, "requesting microphone…");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    pc = new RTCPeerConnection({ iceServers: [{ urls: "stun:stun.l.google.com:19302" }] });
    pc.addTransceiver(stream.getAudioTracks()[0], { direction: "sendrecv", streams: [stream] });
    pc.addTransceiver("video", { direction: "sendrecv" });
    pc.createDataChannel("chat");
    pc.ontrack = (e) => { if (e.track.kind === "audio") $("#bot-audio").srcObject = e.streams[0] || new MediaStream([e.track]); };
    pc.onconnectionstatechange = () => {
      if (!pc) return;
      $("#call-status").textContent = "connection: " + pc.connectionState;
      if (["failed", "closed", "disconnected"].includes(pc.connectionState)) hangup();
    };
    pc._stream = stream;
    await pc.setLocalDescription(await pc.createOffer());
    await waitIce(pc);
    setCallUI(true, "connecting…");
    const ans = await api("/api/offer", {
      method: "POST",
      body: JSON.stringify({ sdp: pc.localDescription.sdp, type: pc.localDescription.type, request_data: { patient_id: selected._id } }),
    });
    currentCallId = ans.call_id;
    await pc.setRemoteDescription({ type: ans.type, sdp: ans.sdp });
    setCallUI(true, `🔴 live — call ${currentCallId}`);
  } catch (err) {
    alert("Call failed: " + err.message);
    hangup();
  }
});

function hangup() {
  if (pc) {
    pc._stream?.getTracks().forEach((t) => t.stop());
    pc.close();
    pc = null;
  }
  setCallUI(false, currentCallId ? `ended — ${currentCallId} (summary appears in patient memory shortly)` : "idle");
  if (selected) setTimeout(() => selectPatient(selected._id), 6000);
}
$("#btn-hangup").addEventListener("click", hangup);

// ------------------------------------------------------------------ phone call (Exotel)
$("#btn-phone-call").addEventListener("click", async () => {
  if (!selected || !confirm(`Place a real phone call to ${selected.name} at ${selected.phone}?`)) return;
  live.innerHTML = "";
  try {
    const r = await api("/api/calls/phone", { method: "POST", body: JSON.stringify({ patient_id: selected._id }) });
    currentCallId = r.call_id;
    $("#call-status").textContent = `📞 dialing… call ${r.call_id} (Exotel ${r.exotel_call_sid || ""})`;
  } catch (err) {
    alert("Exotel call failed: " + err.message);
  }
});

// ------------------------------------------------------------------ knowledge base
async function loadKB() {
  const docs = await api("/api/kb");
  $("#kb-list").innerHTML =
    docs.map((d) => `<li class="row between"><span>${esc(d.title)} <span class="muted small">${esc(d.department)} · ${d.n_chunks} chunks</span></span><button data-del="${d._id}" class="danger">✕</button></li>`).join("") ||
    '<li class="muted">Empty</li>';
}
$("#kb-list").addEventListener("click", async (e) => {
  const b = e.target.closest("button[data-del]");
  if (b && confirm("Delete document?")) { await api("/api/kb/" + b.dataset.del, { method: "DELETE" }); loadKB(); }
});
$("#kb-file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  $("#kb-form").elements.text.value = await file.text();
  if (!$("#kb-form").elements.title.value) $("#kb-form").elements.title.value = file.name.replace(/\.\w+$/, "");
});
$("#kb-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = e.target.elements;
  try {
    const r = await api("/api/kb", { method: "POST", body: JSON.stringify({ title: f.title.value, department: f.department.value, text: f.text.value }) });
    alert(`Ingested ${r.chunks} chunks`);
    e.target.reset();
    loadKB();
  } catch (err) { alert(err.message); }
});
$("#btn-kb-search").addEventListener("click", async () => {
  const r = await api("/api/kb/search", { method: "POST", body: JSON.stringify({ query: $("#kb-query").value }) });
  $("#kb-results").innerHTML =
    `<p class="muted small">found=${r.found} · best score ${r.best_score} · ${r.ms} ms</p>` +
    (r.results.map((h) => `<div class="kbhit"><b>${esc(h.source)}</b> <span class="muted small">score ${h.score}</span><pre>${esc(h.text)}</pre></div>`).join("") ||
      '<p>No reliable match → the agent will say it does not know and offer a staff callback.</p>');
});

// ------------------------------------------------------------------ call history
async function loadCalls() {
  const calls = await api("/api/calls");
  $("#call-list").innerHTML = calls
    .map((c) => `<li data-id="${c._id}"><b>${esc(c.patient_name || c.patient_id)}</b> · ${c.channel} · ${c.status}${c.escalated ? " · ⚠️" : ""}<br><span class="muted small">${fmt(c.started_at)} · ${c.duration_secs ?? "–"}s</span></li>`)
    .join("");
}
$("#call-list").addEventListener("click", async (e) => {
  const li = e.target.closest("li");
  if (!li) return;
  const c = await api("/api/calls/" + li.dataset.id);
  const turns = (c.turns || [])
    .map((t) =>
      t.role === "tool"
        ? `<div class="turn tool">🔧 ${esc(t.tool_name)}(${esc(JSON.stringify(t.args))}) → ${esc(JSON.stringify(t.result).slice(0, 400))}</div>`
        : `<div class="turn"><span class="who">${t.role === "user" ? "🧑 Patient" : "🤖 Asha"}:</span> ${esc(t.text)}${t.interrupted ? " <i class='muted'>(interrupted)</i>" : ""}</div>`
    )
    .join("");
  const issues = (c.grounding_issues || []).map((g) => `<li>⚠️ "${esc(g.assistant_said)}" — ${esc(g.problem)}</li>`).join("");
  $("#call-detail").innerHTML = `<h3>${esc(c.patient_name)} — ${c.channel} call</h3>
    <p class="muted">${fmt(c.started_at)} · ${c.duration_secs ?? "–"}s · ${c.status}${c.escalated ? " · escalated" : ""}${c.emergency ? " · EMERGENCY" : ""}</p>
    ${c.summary ? `<p><b>Summary:</b> ${esc(c.summary)}</p>` : ""}
    ${c.follow_up_needed ? `<p><b>Follow-up:</b> ${esc(c.follow_up_reason)}</p>` : ""}
    <p><b>Grounding audit:</b> ${issues ? `<ul>${issues}</ul>` : c.summary ? "✔ no unsupported claims" : "pending"}</p>
    <hr>${turns || '<p class="muted">No transcript</p>'}`;
});

loadPatients();
