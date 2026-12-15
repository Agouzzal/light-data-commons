/* Local DataCards catalogue — front end. All data come from the local API (server.py);
   every string from the cards is escaped before insertion. */
"use strict";

const FACETS = [
  ["country", "Country", "Normalised from screening output; derived for navigation."],
  ["domain", "Medical domain", "Keyword rules on title, description, population, variables — not validated."],
  ["type", "Data type", "LLM synthesis (inferred)."],
  ["design", "Study design", "LLM synthesis (inferred)."],
  ["category", "Declared availability", null],
  ["route", "Access route (declared)", null],
  ["requirement", "Access requirements (declared)", null],
  ["reason", "Restriction reasons (declared)", null],
  ["custodian_type", "Custodian type", null],
  ["sensitivity", "Sensitivity flags", "LLM synthesis (inferred)."],
];
const LABELS = {
  on_request: "On request", restricted: "Restricted", conditional: "Conditional access",
  author_request: "Request to authors", named_person: "Named person", institutional_custodian: "Institutional custodian",
  government_body: "Government body", data_access_committee: "Data access committee", none_stated: "No route stated",
  reasonable_request: "Reasonable request", research_proposal: "Research proposal",
  ethics_approval_of_requester: "Ethics approval of requester", data_use_agreement: "Data use agreement",
  custodian_permission: "Custodian permission", non_commercial_only: "Non-commercial only",
  deidentified_only: "De-identified only", collaboration_or_coauthorship: "Collaboration / co-authorship", fee: "Fee",
  cross_sectional: "Cross-sectional", cohort: "Cohort", rct: "Randomised trial", case_control: "Case–control",
  qualitative: "Qualitative", mixed_methods: "Mixed methods", surveillance_or_registry: "Surveillance / registry",
  other: "Other", unclear: "Unclear",
  corresponding_author: "Corresponding author", last_author: "Last author", first_author: "First author",
  named_in_statement: "Named in the data statement",
  author_stated: "declared by authors", extracted: "extracted from article XML", inferred: "inferred — no quote",
  verified: "verified", unknown: "unknown",
  ethics_committee: "Ethics committee", institution: "Institution", government: "Government",
  third_party: "Third party", funder: "Funder", identifiable: "Identifiable", minors: "Minors",
  hiv_status: "HIV status", mental_health: "Mental health", genetic: "Genetic", geolocated: "Geolocated",
  sexual_reproductive_health: "Sexual & reproductive health", other_sensitive: "Other sensitive",
};
const FLAG_LABELS = {
  has_email: "Has contact e-mail", has_holder: "Holder identified", has_procedure: "Procedure documented",
  has_route: "Route stated", has_orcid: "Has ORCID", country_certain: "Country stated",
  multiple_datasets: "Several datasets",
};
const PAGE = 24;
const $ = (s, el = document) => el.querySelector(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const lab = (v) => LABELS[v] || v;
const fmt = (n) => (n ?? 0).toLocaleString("en-US");
const pct = (a, b) => (b ? (100 * a / b).toFixed(1) : "0.0") + " %";
const safeUrl = (u) => (/^https?:\/\//i.test(u || "") ? u : null);

const state = { q: "", org: "", year_min: "", year_max: "", sort: "relevance", flags: {}, facets: {} };
let page = 0, total = 0, loading = false, seq = 0, META = null, lastFacets = {};
const expanded = new Set();

/* ---------- state <-> URL ---------- */
function params(extra = {}) {
  const p = new URLSearchParams();
  for (const k of ["q", "org", "year_min", "year_max"]) if (state[k]) p.set(k, state[k]);
  if (state.sort !== "relevance" || state.q) p.set("sort", state.sort);
  for (const [k, v] of Object.entries(state.flags)) if (v) p.set(k, "1");
  for (const [f, set] of Object.entries(state.facets)) for (const v of set) p.append(f, v);
  for (const [k, v] of Object.entries(extra)) p.set(k, v);
  return p;
}
function setCardHash(id) {
  const p = params();
  if (id) p.set("card", id);
  history.replaceState(null, "", "#" + p.toString());
}
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  state.q = p.get("q") || ""; state.org = p.get("org") || "";
  state.year_min = p.get("year_min") || ""; state.year_max = p.get("year_max") || "";
  state.sort = p.get("sort") || "relevance"; state.flags = {}; state.facets = {};
  for (const k of Object.keys(FLAG_LABELS)) if (p.get(k) === "1") state.flags[k] = true;
  for (const [f] of FACETS) { const v = p.getAll(f); if (v.length) state.facets[f] = new Set(v); }
}
function syncControls() {
  $("#q").value = state.q; $("#org").value = state.org; $("#year_min").value = state.year_min;
  $("#year_max").value = state.year_max; $("#sort").value = state.sort;
  document.querySelectorAll("[data-flag]").forEach((b) => b.setAttribute("aria-pressed", !!state.flags[b.dataset.flag]));
}

/* ---------- stats ---------- */
function statTile(label, n, of) {
  const share = of ? Math.max(0, Math.min(100, 100 * n / of)) : null;
  return `<dl class="stat"><dt>${esc(label)}</dt><dd>${fmt(n)}${share !== null ? `<span class="pct">${pct(n, of)} of ${fmt(of)}</span><div class="meter" aria-hidden="true"><span style="width:${share.toFixed(1)}%"></span></div>` : ""}</dd></dl>`;
}
function renderGlobal(g) {
  $("#stats-global").innerHTML = [
    statTile("DataCards", g.n),
    statTile("With a contact e-mail", g.has_email, g.n),
    statTile("Holder identified in statement", g.has_holder, g.n),
    statTile("Access procedure documented", g.has_procedure, g.n),
    statTile("Access route stated", g.has_route, g.n),
    statTile("Sample size extracted (quoted)", g.has_size, g.n),
    statTile("Collection period extracted (quoted)", g.has_period, g.n),
  ].join("");
}
function renderSelection(s) {
  const filtered = s.n !== META.global.n;
  $("#stats-selection").textContent = filtered
    ? `Current selection: ${fmt(s.n)} cards — contact e-mail ${pct(s.has_email, s.n)}, holder identified ${pct(s.has_holder, s.n)}, procedure documented ${pct(s.has_procedure, s.n)}, route stated ${pct(s.has_route, s.n)}, sample size ${pct(s.has_size, s.n)}.`
    : "Statistics over all cards. Denominator: cards in the catalogue.";
}

/* ---------- facets ---------- */
function renderFacets(fc) {
  const box = $("#facets");
  const open = new Set([...box.querySelectorAll("details[open]")].map((d) => d.dataset.f));
  if (!box.children.length) ["country", "domain", "type"].forEach((f) => open.add(f));
  box.innerHTML = FACETS.map(([f, title, hint]) => {
    const sel = state.facets[f] || new Set();
    let rows = fc[f] || [];
    for (const v of sel) if (!rows.some((r) => r[0] === v)) rows = [[v, 0], ...rows];
    const show = expanded.has(f) ? rows : rows.slice(0, 8);
    return `<details class="facet" data-f="${f}" ${open.has(f) || sel.size ? "open" : ""}>
      <summary>${esc(title)}${sel.size ? ` (${sel.size})` : ""}</summary>
      ${hint ? `<p class="hint">${esc(hint)}</p>` : ""}
      <ul>${show.map(([v, n]) => `<li class="${n ? "" : "zero"}"><label><input type="checkbox" data-f="${f}" value="${esc(v)}" ${sel.has(v) ? "checked" : ""}>
        <span>${esc(lab(v))}</span><span class="n">${fmt(n)}</span></label></li>`).join("")}</ul>
      ${rows.length > 8 ? `<button type="button" class="more" data-more="${f}">${expanded.has(f) ? "Show fewer" : `Show all ${rows.length}`}</button>` : ""}
    </details>`;
  }).join("");
}
function renderActive() {
  const chips = [];
  if (state.q) chips.push(["q", null, `“${state.q}”`]);
  if (state.org) chips.push(["org", null, `Org: ${state.org}`]);
  if (state.year_min || state.year_max) chips.push(["year", null, `Year ${state.year_min || "…"}–${state.year_max || "…"}`]);
  for (const [k, v] of Object.entries(state.flags)) if (v) chips.push(["flag", k, FLAG_LABELS[k]]);
  for (const [f, set] of Object.entries(state.facets)) for (const v of set) chips.push(["facet", f + "\u0000" + v, lab(v)]);
  $("#active").innerHTML = chips.map(([t, k, l]) => `<button type="button" class="chip" data-chip="${t}" data-k="${esc(k ?? "")}">${esc(l)}</button>`).join("");
}

/* ---------- cards ---------- */
function cardHtml(c) {
  const tags = [...(c.domains || "").split("; "), ...(c.data_types || "").split("; ")].filter((t) => t && t !== "Unclassified");
  const country = c.countries || "Country not specified";
  const contact = c.contact_email
    ? `${esc(c.contact_name || "")} · <a href="mailto:${esc(c.contact_email)}">${esc(c.contact_email)}</a> <span class="terms">(${esc(lab(c.contact_role))}; not a confirmed data holder)</span>`
    : `<span class="terms">No author e-mail found in the article.</span>`;
  return `<article class="card" data-access="${esc(c.html_access)}">
    <div class="tags"><span class="tag">${esc(country)}</span>${c.country_uncertain ? '<span class="tag warn">country inferred</span>' : ""}
      ${tags.slice(0, 4).map((t) => `<span class="tag">${esc(t)}</span>`).join("")}${c.year ? `<span class="tag">${esc(c.year)}</span>` : ""}</div>
    <h2>${esc(c.title)}</h2>
    <p class="provenance">${esc(c.pub_title)} — <em>${esc(c.journal || "")}</em> ${esc(c.year || "")}</p>
    ${c.description ? `<p>${esc(c.description)}</p>` : ""}
    <dl class="facts">
      <div class="fact"><dt>Sample</dt><dd>${esc(c.sample_label || "Not extracted")}</dd></div>
      <div class="fact"><dt>Collection period</dt><dd>${esc(c.period || "Not extracted")}</dd></div>
      <div class="fact"><dt>Location</dt><dd>${esc(c.location || "Not extracted")}</dd></div>
      <div class="fact"><dt>Design</dt><dd>${esc(lab(c.design) || "Not extracted")}</dd></div>
    </dl>
    <div class="access"><h3>Access (declared by the authors)</h3>
      <div class="route"><span class="badge">${esc(lab(c.category))}</span><span class="terms" style="margin:0">${esc(lab(c.route))}</span></div>
      ${c.custodian_name ? `<p class="terms">Holder named: <strong>${esc(c.custodian_name)}</strong></p>` : ""}
      ${c.requirements ? `<p class="terms">Requirements: ${esc(c.requirements.split("; ").map(lab).join(", "))}</p>` : ""}
      <p class="people">${contact}</p>
      <div class="flags"><span class="${c.has_email ? "" : "off"}">e-mail</span><span class="${c.has_holder ? "" : "off"}">holder identified</span>
        <span class="${c.has_procedure ? "" : "off"}">procedure documented</span><span class="${c.has_orcid ? "" : "off"}">ORCID</span></div>
    </div>
    <div class="card-actions"><button type="button" class="action" data-open="${esc(c.card_id)}">Full DataCard & evidence</button>
      ${c.pmcid ? `<a class="action" href="https://pmc.ncbi.nlm.nih.gov/articles/${encodeURIComponent(c.pmcid)}/" target="_blank" rel="noopener noreferrer">Article (PMC)</a>` : ""}
      ${c.multiple_datasets ? '<span class="tag warn">may hold several datasets</span>' : ""}${c.dedup_n ? `<span class="tag warn">${c.dedup_n} possible duplicate(s)</span>` : ""}</div>
  </article>`;
}

/* ---------- loading ---------- */
async function api(path) {
  const r = await fetch(path, { headers: { Accept: "application/json" } });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
  return r.json();
}
async function load(reset) {
  if (loading && !reset) return;
  const my = ++seq;
  loading = true;
  if (reset) { page = 0; $("#grid").innerHTML = ""; $("#count").textContent = "Searching…"; }
  try {
    const res = await api("/api/search?" + params({ page: page + 1, size: PAGE, facets: reset ? 1 : 0 }));
    if (my !== seq) return;
    page = res.page; total = res.stats.n;
    $("#grid").insertAdjacentHTML("beforeend", res.items.map(cardHtml).join(""));
    if (reset) { lastFacets = res.facets; renderFacets(res.facets); renderSelection(res.stats); renderActive(); }
    if (!total) $("#grid").innerHTML = '<p class="empty">No DataCard matches these filters.</p>';
    const shown = Math.min(page * PAGE, total);
    $("#count").textContent = `${fmt(shown)} of ${fmt(total)} DataCards shown`;
    $("#more").hidden = shown >= total;
    $("#export").href = "/api/export.csv?" + params();
    $("#export").textContent = `Export ${fmt(total)} filtered cards (CSV)`;
  } catch (e) {
    if (my === seq) $("#count").textContent = "Error: " + e.message;
  } finally {
    if (my === seq) loading = false;
  }
}
function refresh() {
  history.replaceState(null, "", "#" + params().toString());
  load(true);
}

/* ---------- detail drawer ---------- */
function status(a) { return a && a.status ? `<span class="status ${esc(a.status)}" title="${esc(a.method || "")}">${esc(lab(a.status))}</span>` : ""; }
function quote(a) {
  const q = a && a.evidence && a.evidence.quote;
  return q ? `<blockquote class="${q.length > 600 ? "long" : ""}">${esc(q)}</blockquote>` : "";
}
function show(v) {
  if (v === null || v === undefined || v === "" || (Array.isArray(v) && !v.length)) return '<span class="unknown-val">Unknown</span>';
  if (Array.isArray(v)) return esc(v.map(lab).join(", "));
  if (typeof v === "boolean") return v ? "Yes" : "No";
  return esc(lab(v));
}
function row(label, a, value) {
  const v = value !== undefined ? value : show(a && a.value);
  return `<dt>${esc(label)}</dt><dd>${v}${status(a)}${quote(a)}</dd>`;
}
function detailHtml(c) {
  const ds = c.dataset, pub = c.publications[0], acc = c.access, cat = c._catalogue, rv = c.review;
  const reqs = Object.entries(acc.requirements).filter(([, a]) => a.value);
  const ss = ds.sample_size;
  const links = [
    pub.pmid && `<a class="action" href="https://pubmed.ncbi.nlm.nih.gov/${encodeURIComponent(pub.pmid)}/" target="_blank" rel="noopener noreferrer">PubMed ${esc(pub.pmid)}</a>`,
    pub.pmcid && `<a class="action" href="https://pmc.ncbi.nlm.nih.gov/articles/${encodeURIComponent(pub.pmcid)}/" target="_blank" rel="noopener noreferrer">PMC full text</a>`,
    pub.doi && `<a class="action" href="https://doi.org/${esc(pub.doi)}" target="_blank" rel="noopener noreferrer">DOI ${esc(pub.doi)}</a>`,
  ].filter(Boolean).join("");
  const stmtUrl = safeUrl(pub.statement.source_url);
  const contacts = (c.contacts || []).map((p) => `<div class="contact"><strong>${esc(p.name || "Unnamed")}</strong>
      <span class="role"> — ${esc(lab(p.role))}</span><br>
      ${p.email ? `<a href="mailto:${esc(p.email)}">${esc(p.email)}</a> <span class="role">(${esc(p.email_domain_type || "")}; deliverability ${esc(p.deliverability)})</span><br>` : ""}
      ${p.orcid ? `ORCID <a href="https://orcid.org/${esc(String(p.orcid).replace(/^https?:\/\/orcid\.org\//, ""))}" target="_blank" rel="noopener noreferrer">${esc(p.orcid)}</a><br>` : ""}
      ${p.affiliation ? `<span class="role">${esc(p.affiliation)}</span><br>` : ""}
      <span class="role">${p.is_confirmed_data_holder ? "Confirmed data holder" : "Potential contact — not confirmed as data holder"}</span>
      ${p.evidence && p.evidence.quote ? `<blockquote>${esc(p.evidence.quote)}</blockquote>` : ""}</div>`).join("") || '<p class="unknown-val">No contact found.</p>';
  return `<div data-access="${esc(acc.html_access)}" style="border-top:0">
    <p class="provenance">${esc(c.card_id)} · schema ${esc(c.schema_version)} · ${esc(lab(rv.eligibility_status))}</p>
    <h2 id="drawer-title">${esc(ds.title.value || pub.title)}${status(ds.title)}</h2>
    <p>${esc(ds.description.value || "")}${ds.description.value ? status(ds.description) : ""}</p>
    <div class="links">${links}</div>

    <section class="block"><h3>Access</h3>
      <div class="access" style="margin:0 0 12px"><div class="route"><span class="badge">${esc(lab(acc.html_access))}</span>
        <span class="terms" style="margin:0">${esc(acc.html_access_note || "")}</span></div>
        <p class="terms">Original category: <strong>${esc(lab(acc.declared_category))}</strong>. A stated route is what the authors declare, not a verified procedure.</p></div>
      <dl class="metadata">
        ${row("Declared route", acc.declared_route)}
        ${row("Holder / custodian", acc.custodian, acc.custodian.name ? esc(acc.custodian.name) + (acc.custodian.type ? ` <span class="role">(${esc(lab(acc.custodian.type))})</span>` : "") : show(null))}
        ${row("Data offered", acc.scope_offered)}
        <dt>Requirements</dt><dd>${reqs.length ? `<ul class="req-list">${reqs.map(([k, a]) => `<li>${esc(lab(k))}${status(a)}${quote(a)}</li>`).join("")}</ul>` : show(null)}</dd>
        ${row("Restriction reasons", acc.restriction_reasons)}
        ${acc.availability_plan ? `<dt>Availability plan</dt><dd>${esc(typeof acc.availability_plan === "string" ? acc.availability_plan : JSON.stringify(acc.availability_plan))}</dd>` : ""}
        <dt>Repository</dt><dd>${safeUrl(acc.repository.url) ? `<a href="${esc(acc.repository.url)}" target="_blank" rel="noopener noreferrer">${esc(acc.repository.url)}</a> <span class="role">(not verified)</span>` : show(null)}</dd>
        <dt>Data availability statement</dt><dd><blockquote class="long">${esc(pub.statement.text)}</blockquote>
          <span class="note">Location: ${esc(pub.statement.location)} · classified ${esc(pub.statement.category_method)}${stmtUrl ? ` · <a href="${esc(stmtUrl)}" target="_blank" rel="noopener noreferrer">source</a>` : ""}</span></dd>
      </dl></section>

    <section class="block"><h3>Contacts</h3>${contacts}</section>

    <section class="block"><h3>Dataset</h3><dl class="metadata">
      ${row("Population", ds.population)}
      ${row("Sample size", ss, ss.value ? esc(ss.label || fmt(ss.value)) + (ss.unit ? ` <span class="role">(${esc(ss.unit)})</span>` : "") + (ss.explanation ? `<br><span class="note">${esc(ss.explanation)}</span>` : "") : show(null))}
      ${row("Collection period", ds.collection_period)}
      ${row("Subnational location", ds.subnational_location)}
      <dt>Country (catalogue)</dt><dd>${esc(cat.countries || "Not specified")}${cat.country_uncertain ? ' <span class="status inferred">inferred / uncertain</span>' : ""}
        <span class="note">Screening text: ${esc(cat.country_text || "—")}</span></dd>
      ${row("Variables", ds.variables)}
      ${row("Data types", ds.data_types)}
      ${row("Study design", ds.study_design)}
      ${row("Data language", ds.data_language)}
      ${row("Sensitivity flags", ds.sensitivity_flags)}
      ${row("Cohort / study family", ds.cohort_family)}
      <dt>Medical domain (catalogue)</dt><dd>${esc(cat.domains)} <span class="status inferred">keyword rules</span></dd>
      ${row("File format", ds.file_format)}
      ${row("File size", ds.file_size_bytes)}
    </dl></section>

    <section class="block"><h3>Publication</h3><dl class="metadata">
      <dt>Title</dt><dd>${esc(pub.title)}</dd>
      <dt>Journal</dt><dd>${esc(pub.journal || "")} · ${esc(pub.published_date || pub.year || "")}</dd>
      <dt>Article licence</dt><dd>${safeUrl(pub.article_licence) ? `<a href="${esc(pub.article_licence)}" target="_blank" rel="noopener noreferrer">${esc(pub.article_licence)}</a>` : show(pub.article_licence)}</dd>
      ${row("Funding", pub.funding)}
      ${row("Ethics approval", pub.ethics_approval)}
      ${row("Trial registration", pub.trial_registration)}
      <dt>Screening</dt><dd>${esc(pub.screening.decision)} · score ${esc(pub.screening.score)} · ${pub.screening.human_verified ? "human-verified" : "not human-verified"}</dd>
    </dl></section>

    <section class="block"><h3>Review & provenance</h3><dl class="metadata">
      <dt>Gaps</dt><dd>${(rv.gaps || []).length ? esc(rv.gaps.join(" · ")) : "None listed"}</dd>
      <dt>Possible duplicates</dt><dd>${(rv.dedup_candidates || []).length ? rv.dedup_candidates.map((id) => `<button type="button" class="chip-link action" data-open="${esc(id)}">${esc(id)}</button>`).join(" ") + '<br><span class="note">Detected automatically, not merged — verify before merging.</span>' : "None detected"}</dd>
      ${rv.reviewer_notes ? `<dt>Notes</dt><dd>${esc(rv.reviewer_notes)}</dd>` : ""}
      <dt>Generated</dt><dd>${esc(c.provenance.generated_at)} · ${esc(c.provenance.pipeline_version)}${c.provenance.llm ? ` · ${esc(c.provenance.llm.model)} (effort ${esc(c.provenance.llm.effort)})` : ""}</dd>
    </dl>
    <p class="note">Status legend: <span class="status author_stated">declared by authors</span> quoted verbatim from the article;
      <span class="status extracted">extracted from article XML</span>; <span class="status inferred">inferred — no quote</span> LLM or rule synthesis;
      <span class="status unknown">unknown</span> not found — missing information stays unknown.</p></section>
  </div>`;
}
async function openCard(id) {
  const d = $("#drawer"), body = $("#drawer-body");
  setCardHash(id);
  body.innerHTML = '<p class="empty">Loading…</p>';
  d.hidden = false; document.body.style.overflow = "hidden";
  try {
    const c = await api("/api/card/" + encodeURIComponent(id));
    body.innerHTML = detailHtml(c);
    $(".drawer-panel").dataset.access = c.access.html_access;
    $(".drawer-panel").scrollTop = 0;
    $(".drawer .close").focus();
  } catch (e) { body.innerHTML = `<p class="empty">Error: ${esc(e.message)}</p>`; }
}
function closeDrawer() { $("#drawer").hidden = true; document.body.style.overflow = ""; setCardHash(null); }

/* ---------- events ---------- */
let tq;
function debounce(fn, ms = 300) { clearTimeout(tq); tq = setTimeout(fn, ms); }
function bind() {
  $("#q").addEventListener("input", (e) => { state.q = e.target.value.trim(); debounce(refresh); });
  $("#org").addEventListener("input", (e) => {
    state.org = e.target.value.trim(); debounce(refresh, 400);
    if (state.org.length >= 2) api("/api/orgs?q=" + encodeURIComponent(state.org)).then((rows) => {
      $("#org-list").innerHTML = rows.map(([v, n]) => `<option value="${esc(v)}">${fmt(n)} cards</option>`).join("");
    }).catch(() => {});
  });
  for (const k of ["year_min", "year_max"]) $("#" + k).addEventListener("change", (e) => { state[k] = e.target.value.replace(/\D/g, ""); refresh(); });
  $("#sort").addEventListener("change", (e) => { state.sort = e.target.value; refresh(); });
  document.querySelectorAll("[data-flag]").forEach((b) => b.addEventListener("click", () => {
    state.flags[b.dataset.flag] = !state.flags[b.dataset.flag];
    b.setAttribute("aria-pressed", !!state.flags[b.dataset.flag]); refresh();
  }));
  $("#reset").addEventListener("click", () => {
    Object.assign(state, { q: "", org: "", year_min: "", year_max: "", sort: "relevance", flags: {}, facets: {} });
    syncControls(); refresh();
  });
  $("#facets").addEventListener("change", (e) => {
    const i = e.target; if (!i.dataset.f) return;
    const set = state.facets[i.dataset.f] || (state.facets[i.dataset.f] = new Set());
    i.checked ? set.add(i.value) : set.delete(i.value);
    if (!set.size) delete state.facets[i.dataset.f];
    refresh();
  });
  $("#facets").addEventListener("click", (e) => {
    const f = e.target.dataset.more; if (!f) return;
    expanded.has(f) ? expanded.delete(f) : expanded.add(f);
    renderFacets(lastFacets);
  });
  $("#active").addEventListener("click", (e) => {
    const b = e.target.closest("[data-chip]"); if (!b) return;
    const t = b.dataset.chip, k = b.dataset.k;
    if (t === "q") state.q = ""; else if (t === "org") state.org = "";
    else if (t === "year") { state.year_min = ""; state.year_max = ""; }
    else if (t === "flag") delete state.flags[k];
    else { const [f, v] = k.split("\u0000"); state.facets[f].delete(v); if (!state.facets[f].size) delete state.facets[f]; }
    syncControls(); refresh();
  });
  document.addEventListener("click", (e) => {
    const o = e.target.closest("[data-open]"); if (o) { openCard(o.dataset.open); return; }
    if (e.target.closest("[data-close]")) closeDrawer();
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("#drawer").hidden) closeDrawer(); });
  $("#more").addEventListener("click", () => load(false));
  new IntersectionObserver((ents) => {
    if (ents[0].isIntersecting && !loading && page * PAGE < total) load(false);
  }, { rootMargin: "600px" }).observe($("#sentinel"));
  window.addEventListener("hashchange", () => {
    readHash(); syncControls(); load(true);
    const c = new URLSearchParams(location.hash.slice(1)).get("card");
    if (c) openCard(c); else if (!$("#drawer").hidden) closeDrawer();
  });
}

(async function init() {
  readHash(); syncControls(); bind();
  try {
    META = await api("/api/meta");
    renderGlobal(META.global);
    const [y0, y1] = META.years;
    $("#year_min").placeholder = y0; $("#year_max").placeholder = y1;
    $("#subtitle").textContent = `${fmt(META.global.n)} candidate datasets from LMIC human-health studies whose data are declared available on request or restricted (Filter B screening, PubMed/PMC ${y0}–${y1}). Each card is a candidate dataset; information missing from the article stays unknown.`;
    $("#meta-line").textContent = `Index built ${META.meta.built_at} from ${META.meta.source}` + (META.stale ? " — WARNING: source changed since indexing, rebuild the index." : ".");
  } catch (e) { $("#subtitle").textContent = "Cannot reach the local catalogue server: " + e.message; return; }
  load(true);
  const c = new URLSearchParams(location.hash.slice(1)).get("card");
  if (c) openCard(c);
})();
