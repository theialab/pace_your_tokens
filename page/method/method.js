(function () {
  const root = document.getElementById("method"), BASE = root.dataset.base || "method/";
  const D = window.METHOD, $ = id => document.getElementById("mv-" + id);
  const T = D.T, DESC = D.DESC, EP = D.EP, META = D.META, WJ = D.WJ, CALLS = D.CALLS, MT = META.transform;
  const GL = { m: "--tool-interaction", r: "--tool-memory", p: "--tool-perception" };
  const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");
  const data = EP.map((t, i) => ({ goal: T[i][0], how: T[i][1], ok: true, note: t.note, calls: t.calls }));
  const flat = []; data.forEach((d, ti) => d.calls.forEach((c, ci) => flat.push([ti, ci])));
  const callIdx = (ti, ci) => flat.findIndex(f => f[0] == ti && f[1] == ci);
  const taskM = data.map(d => d.calls.reduce((a, c) => a + c.m, 0));
  const CALLM = {}; META.calls.forEach(c => CALLM[c.t + "," + c.c] = c);
  const CALLD = {}; CALLS.calls.forEach(c => CALLD[c.t + "," + c.c] = c);
  const lineEl = $("line"), cv = $("mcv"), ctx = cv.getContext("2d"), ovc = $("ovc"), octx = ovc.getContext("2d"), pp = $("pp");
  const HUE = { blue: [150, 182, 240], orange: [250, 190, 130], green: [160, 220, 140], purple: [200, 165, 235], yellow: [245, 228, 120], teal: [115, 205, 190], pink: [245, 178, 212], brown: [205, 170, 130], red: [240, 130, 125] };
  const tint = (rgb, a) => "rgb(" + rgb.map(c => Math.round(255 * (1 - a) + c * a)).join(",") + ")";
  const OBJ = D.OBJ, HL = /\b(A\d+|F\d+)\b|\b([a-z_]+(?:\/[a-z_]+)?)(?=@\(| x\d)/g;
  const hueOf = (fi, id) => { for (let i = fi; i >= 0; i--) { const h = (CALLD[flat[i][0] + "," + flat[i][1]] || {}).area_hues; if (h && h[id]) return HUE[h[id]]; } return null; };
  function hl(s, fi) {
    let out = "", at = 0, m; HL.lastIndex = 0;
    while ((m = HL.exec(s))) {
      out += esc(s.slice(at, m.index)); at = m.index + m[0].length;
      if (m[2]) out += OBJ[m[2]] ? `<span class="oc" style="background:${tint([0, 2, 4].map(i => parseInt(OBJ[m[2]].slice(i, i + 2), 16)), .35)}">${m[2]}</span>` : m[2];
      else if (m[1][0] == "F") out += `<span class="fr">${m[1]}</span>`;
      else out += `<span class="ac" style="background:${tint(hueOf(fi, m[1]) || [150, 150, 150], hueOf(fi, m[1]) ? .65 : .4)}">${m[1]}</span>`;
    }
    return out + esc(s.slice(at));
  }
  let sel = [0, 1], vid = null, lastKey = "", rafOn = false, barState = null;
  const mk = (cls, parent, css) => { const e = document.createElement("div"); e.className = cls; Object.assign(e.style, css || {}); parent.appendChild(e); return e; };

  const tip = mk("tip", root);
  function showTip(ev, ti, ci) {
    const c = data[ti].calls[ci], r = c.tools[0].reason || (c.tools[0].agent ? "issued by agent" : "");
    tip.innerHTML = `<b>Task ${ti + 1}, call ${ci + 1}</b><br>${c.tools.map(t => t.name).join(", ")}<em>${esc(r.length > 80 ? r.slice(0, 80).trimEnd() + "…" : r)}</em>`;
    tip.style.display = "block"; const b = ev.currentTarget.getBoundingClientRect(), w = tip.offsetWidth;
    tip.style.left = Math.max(6, Math.min(innerWidth - w - 6, b.left + b.width / 2 - w / 2)) + "px"; tip.style.top = (b.top - tip.offsetHeight - 8) + "px";
  }

  const SQ = 9, SG = 2;
  function barProgress(p) {
    if (!barState) return; const B = barState, x = B.curX + p * B.span, mtr = B.cum + p * B.m;
    B.caretEl.style.left = x + "px"; B.fillEl.style.left = B.lineX + "px"; B.fillEl.style.width = (B.m > 0 ? p * B.L : 0) + "px";
    const txt = (+mtr.toFixed(1)) + " m"; B.clab.textContent = txt; B.rdo.textContent = "Call " + (B.cj + 1) + " of " + B.n + ", " + txt + " walked";
    const w = B.clab.offsetWidth, l = Math.max(B.bx, Math.min(B.endX - w, x - w / 2)); B.clab.style.left = l + "px";
    B.slab.style.visibility = l < B.bx + B.sw + 4 ? "hidden" : ""; B.elab.style.visibility = l + w > B.endX - B.ew - 4 ? "hidden" : "";
  }
  function build() {
    const [ti, cj] = sel, d = data[ti], n = d.calls.length, i0 = callIdx(ti, cj);
    lineEl.innerHTML = ""; $("step").innerHTML = "";
const el = (tag, cls, txt) => { const e = document.createElement(tag); if (cls) e.className = cls; if (txt != null) e.textContent = txt; return e; };
    const st = mk("tstep", $("step")), top = el("div", "tsr"); st.appendChild(top);
    const P = el("button", "tarr", "\u2039"); P.type = "button"; P.setAttribute("aria-label", "previous task"); P.disabled = ti == 0; P.onclick = () => pick(ti - 1, 0);
    const N = el("button", "tarr", "\u203a"); N.type = "button"; N.setAttribute("aria-label", "next task"); N.disabled = ti == data.length - 1; N.onclick = () => pick(ti + 1, 0);
    const ticks = el("span", "tticks");
    top.append(el("span", "tl", "Task:"), P, ticks, N);
    data.forEach((_, k) => { const x = el("button", "tk" + (k == ti ? " now" : k < ti ? " past" : " next")); x.type = "button"; x.textContent = k + 1; x.setAttribute("aria-label", "Task " + (k + 1)); if (k == ti) x.setAttribute("aria-current", "step"); x.onclick = () => pick(k, 0); ticks.appendChild(x); });
    const head = mk("tsr tlh", lineEl);
    const L = document.createElement("button"); L.className = "arr"; L.innerHTML = "&lsaquo;"; L.setAttribute("aria-label", "previous call"); L.onclick = () => step(-1); L.disabled = i0 == 0;
    const R = document.createElement("button"); R.className = "arr"; R.innerHTML = "&rsaquo;"; R.setAttribute("aria-label", "next call"); R.onclick = () => step(1); R.disabled = i0 == flat.length - 1;
    const rdo = el("span", "tl rdo"); head.append(rdo);
    const row = mk("rowbar", lineEl);
    row.appendChild(L); const host = mk("host", row); row.appendChild(R);
    const RW = row.clientWidth, PL = 40, AR = 30, bx = PL + AR, W = RW - bx - 40, G = 2, SEP0 = 18, TW = 3, TG = 1, Q = SQ, tall = Math.max(...data.flatMap(t => t.calls.map(c => c.tools.length)));
    const NUM = 0, by = NUM + tall * (Q + SG) + 8, H = by + 34, box = mk("runbar", host, { height: H + "px" });
    const used = data.reduce((a_, t, tk) => a_ + (tk == ti ? 0 : t.calls.length * (TW + TG) - TG), 0) + (data.length - 1) * SEP0 + (n + (d.note ? 1 : 0)) * (Q + G) - G;
    const k = Math.max(0, Math.min(40, (W - used) / Math.max(taskM[ti], .01))), SEP = SEP0 + Math.max(0, W - used - k * taskM[ti]) / Math.max(1, data.length - 1);
    const LG = 2, ly = by - 6 - Q, CEN = []; let x = bx, xs = null, endX = 0;
    data.forEach((t, tk) => {
      if (tk) x += SEP; const gx0 = x;
      if (tk != ti) { const cls = tk < ti ? " done" : " other";
        t.calls.forEach((c, ci) => { const hgt = Q, b = document.createElement("button"); b.className = "tick" + cls;
          b.style.left = x + "px"; b.style.top = (by - 6 - hgt) + "px"; b.style.height = hgt + "px"; b.style.width = TW + "px";
          b.style.setProperty("--c", `var(${GL[(c.tools[0] || {}).g] || "--rule"})`); b.setAttribute("aria-label", `task ${tk + 1}, call ${ci + 1}`); b.onclick = () => pick(tk, ci);
          b.onmouseenter = ev => showTip(ev, tk, ci); b.onmouseleave = () => tip.style.display = "none"; box.appendChild(b); x += TW + TG; });
        x -= TG; CEN.push((gx0 + x) / 2); return; }
      xs = []; t.calls.forEach(c => { xs.push(x); x += Q + G + c.m * k; }); endX = x - G;
      t.calls.forEach((c, ci) => {
        if (c.m > 0) { const l0 = xs[ci] + Q + LG, l1 = (ci + 1 < t.calls.length ? xs[ci + 1] : endX) - LG;
          const e_ = mk("ln" + (ci < cj ? " past" : ""), box, { left: l0 + "px", width: Math.max(1, l1 - l0) + "px", top: ly + "px" });
          if (ci < cj) { const before = t.calls.slice(0, ci).reduce((a_, c_) => a_ + c_.m, 0) + c.m / 2, now = t.calls.slice(0, cj).reduce((a_, c_) => a_ + c_.m, 0) || 1;
            e_.style.background = "var(--trail)"; e_.style.opacity = (.15 + .85 * Math.min(before / now, 1)).toFixed(3); } }
        c.tools.forEach((tl, jj) => { const b = document.createElement("button"); b.className = "sq" + (ci > cj ? " later" : "");
          b.style.left = xs[ci] + "px"; b.style.top = (by - 6 - (jj + 1) * (Q + SG) + SG) + "px"; b.style.setProperty("--c", `var(${GL[tl.g]})`);
          b.setAttribute("aria-label", `task ${tk + 1}, call ${ci + 1}, ${tl.name}`); b.onclick = () => pick(tk, ci);
          b.onmouseenter = ev => showTip(ev, tk, ci); b.onmouseleave = () => tip.style.display = "none"; box.appendChild(b); });
      });
      if (t.note) { const nb = document.createElement("button"); nb.className = "sq" + (cj < t.calls.length - 1 ? " later" : ""); nb.style.left = (endX + G) + "px"; nb.style.top = (by - 6 - Q) + "px"; nb.style.setProperty("--c", "var(--tool-memory)");
        nb.setAttribute("aria-label", `task ${tk + 1}, task note`); nb.onclick = () => pick(tk, t.calls.length - 1);
        nb.onmouseenter = ev => { tip.innerHTML = `<b>Task note</b><em>${esc(t.note.length > 80 ? t.note.slice(0, 80).trimEnd() + "\u2026" : t.note)}</em>`; tip.style.display = "block"; const bb = ev.currentTarget.getBoundingClientRect(), w = tip.offsetWidth; tip.style.left = Math.max(6, Math.min(innerWidth - w - 6, bb.left + bb.width / 2 - w / 2)) + "px"; tip.style.top = (bb.top - tip.offsetHeight - 8) + "px"; };
        nb.onmouseleave = () => tip.style.display = "none"; box.appendChild(nb); x = endX + G + Q + G; }
      CEN.push((gx0 + (t.note ? endX + G + Q : endX)) / 2);
    });
    box.style.width = RW + "px"; host.style.width = RW + "px"; host.style.marginLeft = "0";
    box.style.setProperty("--ny", (by + 6) + "px"); box.style.setProperty("--ay", (by - 6 - Q / 2) + "px"); const tl_ = mk("tl tlab", box, { left: "-82px", top: (by + 10) + "px" }); tl_.textContent = "Task:";
    const pv = document.createElement("button"); pv.type = "button"; pv.className = "tarr tprev"; pv.textContent = "\u2039"; pv.setAttribute("aria-label", "previous task"); pv.disabled = ti == 0; pv.onclick = () => pick(ti - 1, 0); pv.style.left = "0px"; box.appendChild(pv);
    const nx = document.createElement("button"); nx.type = "button"; nx.className = "tarr tnext"; nx.textContent = "\u203a"; nx.setAttribute("aria-label", "next task"); nx.disabled = ti == data.length - 1; nx.onclick = () => pick(ti + 1, 0); nx.style.left = (RW - 26) + "px"; box.appendChild(nx);
    CEN.forEach((cx, tk) => { const b = document.createElement("button"); b.type = "button"; b.className = "tk tkn" + (tk == ti ? " now" : "") + ((tk < ti || (tk == ti && cj == n - 1)) ? (data[tk].ok ? " won" : " lost") : ""); b.textContent = tk + 1; b.style.left = cx + "px"; b.setAttribute("aria-label", "Task " + (tk + 1)); if (tk == ti) b.setAttribute("aria-current", "step"); b.onclick = () => pick(tk, 0); b.onmouseenter = () => card(tk, data[tk].calls.length - 1); b.onmouseleave = () => card(sel[0], sel[1]); box.appendChild(b); });
    const curX = xs[cj] + Q / 2;
    const lineX = xs[cj] + Q + LG, fillEl = mk("fill", box, { top: ly + "px", left: lineX + "px", width: "0px" });
    const slab = mk("mlab", box, { top: (by + 14) + "px", left: xs[0] + "px" }); slab.textContent = "0 m";
    const elab = mk("mlab", box, { top: (by + 14) + "px", left: endX + "px", transform: "translateX(-100%)" }); elab.textContent = (+taskM[ti].toFixed(1)) + " m";
    const clab = mk("mlab clab", box, { top: (by + 14) + "px" });
    const caretEl = mk("caret", box, { left: curX + "px", top: (by - 3) + "px" });
    host.scrollLeft = Math.max(0, curX - host.clientWidth / 2);
    barState = { rdo, n, cj, curX, lineX, L: (cj + 1 < n ? xs[cj + 1] : endX) - LG - lineX, fillEl, caretEl, clab, slab, elab, bx: xs[0], endX, sw: slab.offsetWidth, ew: elab.offsetWidth, cum: d.calls.slice(0, cj).reduce((a_, c_) => a_ + c_.m, 0), m: d.calls[cj].m, span: (cj + 1 < n ? xs[cj + 1] + Q / 2 : endX) - curX };
    barProgress(0);
  }

  const REF = 324, LOOK = 1.45 * REF / 100 / 2.2, PT = 100 / 72;
  const MATCH = 1.88, TRAIL_LW = 1.1 * LOOK * PT / REF * MATCH, ARROW = .048, ARROW_EDGE = 1.2 * PT / REF, OPACITY = [.15, 1.0], LONGEST = 161;
  const FLOOR = [232, 233, 236], TRAIL = [235, 60, 20];
  cv.width = ovc.width = MT.w * 2; cv.height = MT.h * 2;
  const X = c => (c - MT.x0) / (MT.x1 - MT.x0) * cv.width, Y = c => (c - MT.y0) / (MT.y1 - MT.y0) * cv.height;
  const cellOf = (x, z) => [(x - MT.min_x) / MT.voxel, (z - MT.min_z) / MT.voxel];
  function smooth(P) { for (let n = 0; n < 3 && P.length > 2; n++) { const Q = [P[0]]; for (let i = 0; i < P.length - 1; i++) { const a = P[i], b = P[i + 1]; Q.push([.75 * a[0] + .25 * b[0], .75 * a[1] + .25 * b[1]], [.25 * a[0] + .75 * b[0], .25 * a[1] + .75 * b[1]]); } Q.push(P[P.length - 1]); P = Q; } return P; }
  const ovImg = {};
  function overlay(n) { if (!ovImg[n]) { const im = new Image(); im.onload = () => { lastKey = ""; frameUpdate(); }; im.src = BASE + "map/ov_" + n + ".webp"; ovImg[n] = im; } return ovImg[n]; }
  const OVS = new Set(META.ovs);

  function drawMap(p, seqNow) {
    const [ti, ci] = sel, m = CALLM[ti + "," + ci], J = WJ[(ti + 1) + "," + (ci + 1)];
    const bg0 = $("bg0"), bg1 = $("bg1");
    const a0 = BASE + "map/" + (m.bg0 || m.bg1), a1 = BASE + "map/" + m.bg1;
    if (bg0.getAttribute("src") !== a0) bg0.src = a0; if (bg1.getAttribute("src") !== a1) bg1.src = a1;
    bg1.style.display = (!J || p >= 1) ? "block" : "none";
    octx.clearRect(0, 0, ovc.width, ovc.height);
    if (J && p < 1) for (let n = m.seq0 + 1; n <= seqNow; n++) if (OVS.has(n)) { const im = overlay(n); if (im.complete && im.naturalWidth) octx.drawImage(im, 0, 0, ovc.width, ovc.height); }
    let pts = META.poly.slice(0, J ? m.trail0 : m.trail1), head = m.h1;
    if (J) {
      const n = J.frames.length, f = p * (n - 1), k = Math.floor(f), r = f - k;
      for (let i = 0; i <= k; i++) pts.push(cellOf(J.frames[i][0], J.frames[i][1]));
      if (k < n - 1 && r > 0) { const a = J.frames[k], b = J.frames[k + 1]; pts.push(cellOf(a[0] + (b[0] - a[0]) * r, a[1] + (b[1] - a[1]) * r)); }
      const fa = J.frames[k], fb = J.frames[Math.min(k + 1, n - 1)];
      const dh = ((fb[2] - fa[2] + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI; head = fa[2] + dh * (k < n - 1 ? r : 0);
    }
    ctx.clearRect(0, 0, cv.width, cv.height);
    const P = smooth(pts), W = cv.width;
    let total = 0; for (let i = 1; i < P.length; i++) total += Math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1]) * MT.voxel;
    total = Math.max(total, 1e-6); ctx.lineWidth = TRAIL_LW * W; ctx.lineCap = "round"; ctx.lineJoin = "round";
    let cum0 = 0;
    for (let i = 0; i < P.length - 1; i++) {
      cum0 += Math.hypot(P[i + 1][0] - P[i][0], P[i + 1][1] - P[i][1]) * MT.voxel; const w = OPACITY[0] + (OPACITY[1] - OPACITY[0]) * Math.min(cum0 / LONGEST, 1);
      ctx.strokeStyle = `rgb(${FLOOR.map((c, j) => Math.round(c * (1 - w) + TRAIL[j] * w)).join(",")})`;
      ctx.beginPath(); ctx.moveTo(X(P[i][0]), Y(P[i][1])); ctx.lineTo(X(P[i + 1][0]), Y(P[i + 1][1])); ctx.stroke();
    }
    if (pts.length) {
      const q = pts[pts.length - 1], x = X(q[0]), y = Y(q[1]), s = ARROW * W, al = [Math.sin(head), Math.cos(head)], ac = [al[1], -al[0]];
      ctx.beginPath(); [[1, 0], [-.7, .75], [-.3, 0], [-.7, -.75]].forEach(([u, v], i) => { const px = x + (u * al[0] + v * ac[0]) * s, py = y + (u * al[1] + v * ac[1]) * s; i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
      ctx.closePath(); ctx.fillStyle = "#000"; ctx.fill(); ctx.lineWidth = ARROW_EDGE * W; ctx.strokeStyle = "#fff"; ctx.stroke();
    }
  }
  function progressNow() { const J = WJ[(sel[0] + 1) + "," + (sel[1] + 1)]; if (!J || !vid) return [0, 0]; const t = Math.min(vid.currentTime, J.walk_s), p = Math.min(1, t / J.walk_s), f = Math.min(J.frames.length - 1, Math.floor(p * (J.frames.length - 1) + 1e-6)); return [p, J.frames[f][3]]; }
  function frameUpdate() { const [p, s] = progressNow(), key = sel + "|" + p.toFixed(4) + "|" + s; if (key !== lastKey) { lastKey = key; drawMap(p, s); barProgress(p); } }
  function loop() { frameUpdate(); if (vid && !vid.paused && !vid.ended) requestAnimationFrame(loop); else rafOn = false; }
  function kick() { if (!rafOn) { rafOn = true; requestAnimationFrame(loop); } }

  function stopMark() { const [ti, ci] = sel, d = data[ti], on = ci == d.calls.length - 1 && (!vid || vid.ended), el = $("stop"); el.hidden = !on;
    if (on) el.innerHTML = `<span class="kstar${d.ok ? " found" : ""}">\u2605</span>${d.ok ? "Found" : "Missed"}`; }
  function showCam(ti, ci) {
    const key = (ti + 1) + "," + (ci + 1), cam = $("cam"), still = CALLD[ti + "," + ci] && CALLD[ti + "," + ci].still; lastKey = "";
    if (WJ[key]) {
      const f = `${BASE}walks/t${ti + 1}c${ci + 1}`;
      cam.innerHTML = `<video src="${f}.mp4" poster="${f}.jpg" autoplay muted playsinline preload="auto"></video>`; vid = cam.firstChild;
      pp.hidden = false; pp.textContent = "Pause";
      vid.onplay = () => { pp.textContent = "Pause"; stopMark(); kick(); }; vid.onpause = () => { pp.textContent = "Play"; frameUpdate(); };
      vid.onended = () => { pp.textContent = "Play"; frameUpdate(); stopMark(); }; vid.onseeked = () => { frameUpdate(); stopMark(); }; vid.ontimeupdate = frameUpdate; vid.play().catch(() => {});
    } else {
      vid = null; cam.innerHTML = still ? `<img src="${BASE}stills/${still}" alt="camera">` : ""; pp.hidden = true;
    }
    frameUpdate(); drawMap(0, 0); if (!WJ[key]) barProgress(0); kick(); stopMark();
  }
  pp.onclick = () => { if (!vid) return; if (vid.ended) { vid.currentTime = 0; vid.play(); } else vid.paused ? vid.play() : vid.pause(); };


  const OV = {
    scene: ["Scene memory", ["Posed camera frames, a spatial map, and a hierarchical scene graph, retained outside the VLM across requests.", "Captured frames stay in scene memory until the VLM requests them."]],
    working: ["Working memory", ["At each call, the task, the semantic map, stored as an image, and the text map, the top levels of the scene graph, stored as text.", "The VLM retrieves further evidence on demand."]],
    vlm: ["VLM", ["Reads the evidence and chooses a chain of tool calls.", "One model call can cover many low-level robot actions."]],
    tools: ["Local tools", ["Execute the VLM's calls without additional VLM inference and return concise results.", "Only move and finish issue robot actions. The other tools retrieve evidence, measure routes, or write memory without moving the robot."]],
    robot: ["Robot / perception", ["Moves through discrete forward steps and turns and receives egocentric color and depth observations.", "Perception runs automatically on captured frames, without a VLM call."]]
  };
  let ovCur = "working";
  const ovNodes = [...root.querySelectorAll("#ov-svg .onode")], ovPanel = document.getElementById("ov-panel");
  const ovUnderline = () => root.querySelectorAll(".ov .onode .ot").forEach(t => {
    const b = t.getBBox(), y = parseFloat(t.getAttribute("y")) + 3.5;
    let l = t.parentNode.querySelector(".oul");
    if (!l) { l = document.createElementNS("http://www.w3.org/2000/svg", "line"); l.setAttribute("class", "oul"); t.before(l); }
    l.setAttribute("x1", b.x); l.setAttribute("x2", b.x + b.width); l.setAttribute("y1", y); l.setAttribute("y2", y);
  });
  ovUnderline(); if (document.fonts) document.fonts.ready.then(ovUnderline);

  function ovBody(t, ps) {
    return `<h3>${t}</h3>${ps.map(p => `<p>${esc(p).replace(/PacedNav/g, '<span class="method">PacedNav</span>').replace(/\bOnly move and finish\b/, 'Only <code>move</code> and <code>finish</code>')}</p>`).join("")}`;
  }
  function ovOpen(k) {
    ovNodes.forEach(n => { const o = n.dataset.k == k; n.classList.toggle("open", o); n.setAttribute("aria-expanded", o); });
    ovPanel.style.marginTop = "";
    if (!k) { ovPanel.classList.remove("l"); ovPanel.innerHTML = ""; return; }
    const [t, ps] = OV[k]; ovPanel.innerHTML = ovBody(t, ps);
    ovPanel.classList.toggle("l", k == "scene" || k == "robot");
    if (getComputedStyle(ovPanel).gridColumnStart != "auto" && innerWidth > 900) {
      const box = ovNodes.find(n => n.dataset.k == k).getBoundingClientRect(), fig = ovPanel.parentElement.querySelector(".ov").getBoundingClientRect();
      ovPanel.style.marginTop = Math.max(0, Math.min(box.top - fig.top, fig.height - ovPanel.offsetHeight)) + "px";
    }
  }
  ovOpen(ovCur);
  ovNodes.forEach(n => { const tog = () => { n.closest("figure").classList.add("used"); ovCur = ovCur == n.dataset.k ? null : n.dataset.k; ovOpen(ovCur); exCur = ovCur; exOpen(exCur); }; n.onclick = tog; n.onkeydown = e => { if (e.key == "Enter" || e.key == " ") { e.preventDefault(); tog(); } }; });
  const OVP = { call: [["working", "vlm", "tools"], ["context", "tools"]], walk: [["tools", "robot", "scene"], ["motion", "obs"]], sweep: [["tools", "robot"], ["motion"]], none: [[], []] };
  let ovTimer = 0, curAgent = false;
  let curReads = false;
  function ovMark(ph) {
    let [ns, es] = OVP[ph];
    if (ph == "call" && curReads) { ns = ns.concat("scene"); es = es.concat("query"); }
    root.querySelectorAll("#ex-svg .onode").forEach(n => n.classList.toggle("on", ns.includes(n.dataset.k)));
    root.querySelectorAll("#ex-svg .oe").forEach(e => e.classList.toggle("on", es.includes(e.dataset.e)));
  }
  function ovStep(agent, walks, reads) {
    clearTimeout(ovTimer); curAgent = agent; curReads = !!reads; const after = () => ovMark(agent ? "sweep" : "walk");
    if (agent) { after(); return; }
    ovMark("call"); if (walks) ovTimer = setTimeout(after, 1600);
  }
  const exNodes = [...root.querySelectorAll("#ex-svg .onode")], exPanel = document.getElementById("ex-panel");
  let exCur = null;
  function exOpen(k) {
    exNodes.forEach(n => { const o = n.dataset.k == k; n.classList.toggle("open", o); n.setAttribute("aria-expanded", o); });
    exPanel.querySelectorAll(".xp").forEach(x => x.classList.toggle("open", x.dataset.k == (k || "")));
    exPanel.style.marginTop = "";
    if (!k) { exPanel.classList.remove("l"); return; }
    exPanel.classList.toggle("l", k == "scene" || k == "robot");
    if (getComputedStyle(exPanel).gridColumnStart != "auto" && innerWidth > 999) {
      const box = exNodes.find(n => n.dataset.k == k).getBoundingClientRect(), fig = exPanel.parentElement.querySelector(".exov").getBoundingClientRect();
      exPanel.style.marginTop = Math.max(0, box.top - fig.top - 8) + "px";
    }
  }
  exNodes.forEach(n => { const tog = () => { n.closest("figure").classList.add("used"); exCur = exCur == n.dataset.k ? null : n.dataset.k; exOpen(exCur); ovCur = exCur; ovOpen(ovCur); }; n.onclick = tog; n.onkeydown = e => { if (e.key == "Enter" || e.key == " ") { e.preventDefault(); tog(); } }; });
  $("cards").addEventListener("click", e => {
    const b = e.target.closest(".rbtn"); if (!b) return;
    const r = b.nextElementSibling; r.hidden = !r.hidden; b.textContent = r.hidden ? "Show result" : "Hide result";
  });
  $("more").onclick = () => { const box = $("tmap").parentElement; box.classList.toggle("full"); $("more").textContent = box.classList.contains("full") ? "Show less" : "Show more"; exPanel.classList.toggle("tall", box.classList.contains("full")); };
  function args(a) { return JSON.stringify(a).replace(/"radius":(\d+)([,}])/, '"radius":$1.0$2').replace(/":/g, '": ').replace(/,"/g, ', "'); }
  function card(ti, ci) {
    const d = data[ti], ended = ci == d.calls.length - 1;
    $("goal").innerHTML = `${ti + 1}. ${esc(d.goal)} <i class="gkind">${d.how}</i>`;
    const cap = s => s.replace(/^\s*(\S)/, (m_, ch) => m_.replace(ch, ch.toUpperCase()));
    const ask = $("ask"); ask.style.display = "";
    if (d.how == "description") ask.innerHTML = `<div class="atxt">${esc(cap(DESC[ti] || ""))}</div>`;
    else if (d.how == "category") { ask.innerHTML = ""; ask.style.display = "none"; }
    else ask.innerHTML = `<img src="${BASE}goal_${ti + 1}.jpg" alt="goal image">`;
    ask.title = (ask.querySelector(".atxt") || {}).textContent || "";
    { const fa_ = c => esc(Object.entries(c.args || {}).map(([k_, v_]) => k_ + "=" + JSON.stringify(v_).replace(/","/g, '", "')).join(", "));
      const box_ = $("calls");
      box_.innerHTML = (ended && d.note ? `<div class="call tnote"><div class="cn">Task note</div><div class="vcalls"><div style="--c:var(--tool-memory)"><code><span class="fn">task note</span></code><div class="vwhy nt">${esc(d.note)}</div></div></div></div>` : "")
        + d.calls.map((cl, k) => [cl, k]).slice(ci, ci + 1).map(([cl, k]) => { const own = cl.tools;
        return `<div class="call${k == ci ? " now" : k > ci ? " later" : ""}" data-ci="${k}" role="button" tabindex="0"><div class="cn">Call ${k + 1}</div>`
          + (own.length ? `<div class="vcalls">${own.map(c => `<div class="${c.agent ? "ag" : ""}" style="--c:var(${GL[c.g]})"><code><span class="fn">${c.name}</span><span class="fa">(${fa_(c)})</span></code><div class="vwhy">${c.agent ? "issued by the agent, not the model" : "&gt; " + esc(c.reason || "")}</div></div>`).join("")}</div>` : '<p class="mut">No model call: the agent moved on its own.</p>') + "</div>"; }).join("");
      box_.querySelectorAll(".call").forEach(e_ => { const go = () => pick(ti, +e_.dataset.ci); e_.onclick = go; e_.onkeydown = ev => { if (ev.key == "Enter" || ev.key == " ") { ev.preventDefault(); go(); } }; });
      box_.scrollTop = 0; }
  }
  function pick(ti, ci) {
    sel = [ti, ci]; const d = data[ti], cd = CALLD[ti + "," + ci];
    build(); showCam(ti, ci); ovStep(!!d.calls[ci].tools[0].agent, !!WJ[(ti + 1) + "," + (ci + 1)], d.calls[ci].tools.some(c => c.name == "recall" || c.name == "reveal"));
    card(ti, ci);
    const fi = callIdx(ti, ci);
    const ended = ci == d.calls.length - 1;
    $("solved").className = "badge" + (!ended ? " pending" : d.ok ? " ok" : ""); $("solved").textContent = !ended ? "searching\u2026" : d.ok ? "solved" : "not solved";
    const NC = ci == d.calls.length - 1 && d.note ? `<div class="tool" style="--c:var(--tool-memory)"><h4>task note</h4><pre class="res note">${hl(d.note, fi)}</pre></div>` : "";
    const tools = d.calls[ci].tools;
    $("cards").innerHTML = tools.map(c => `<div class="tool" style="--c:var(${GL[c.g]})"><h4>${c.name}</h4>${c.agent ? '<p class="reason agent">issued by agent</p>' : ""}${c.result ? `<pre class="res">${hl(c.result.trim(), fi)}</pre>` : `<p class="mut">${({detect: "Added the words to the detector.", reveal: "Showed the archived frames to the VLM.", move: "Walked, capturing on the way.", finish: "Ended the task.", note: "Kept the note for later tasks."})[c.name] || "No text result."}</p>`}</div>`).join("") + NC;
    const chosen = tools.filter(c => !c.agent);
    $("chain").innerHTML = chosen.length ? `<div class="vcalls">${chosen.map(c => `<div style="--c:var(${GL[c.g]})"><code><span class="fn">${c.name}</span><span class="fa">(${esc(Object.entries(c.args || {}).map(([k_, v_]) => k_ + "=" + JSON.stringify(v_).replace(/","/g, '", "')).join(", "))})</span></code><div class="vwhy">&gt; ${esc(c.reason)}</div></div>`).join("")}</div>`
      : '<p class="mut">No model call: the agent moved on its own.</p>';
    { const fa = c => esc(Object.entries(c.args || {}).map(([k_, v_]) => k_ + "=" + JSON.stringify(v_).replace(/","/g, '", "')).join(", "));
      const NR = { detect: "Added the words to the detector.", reveal: "Showed the archived frames to the VLM.", move: "Walked, capturing on the way.", finish: "Ended the task.", note: "Kept the note for later tasks." };
      $("rows").innerHTML = chosen.length ? '<div class="chainc">' + chosen.map(c => `<div class="ccard" style="--c:var(${GL[c.g]})"><div class="cc-call"><span class="fn">${c.name}</span><span class="fa">(${fa(c)})</span></div><div class="cc-why">&ldquo;${esc(c.reason || "")}&rdquo;</div>${c.result ? `<pre class="cc-res">${hl(c.result.trim(), fi)}</pre>` : ""}</div>`).join('<span class="ccar" aria-hidden="true"></span>') + '</div>' : '<p class="mut">No model call: the agent moved on its own.</p>'; }
    const m = d.calls[ci].m, mv = tools.filter(c => c.name == "move"), det = tools.filter(c => c.name == "detect");
    $("robot").innerHTML = (m > 0 ? `<p class="rline">Walked ${m.toFixed(1)}&nbsp;m${mv.length ? " to " + mv.map(c => hl(String(Object.values(c.args)[0]), fi)).join(", ") : ""}, capturing color and depth on the way.</p>` : '<p class="rline mut">No robot motion at this call.</p>')
      + (det.length ? `<p class="rline">Detector now looks for ${det.map(c => esc((c.args.words || []).join(", "))).join("; ")}.</p>` : "");
    const rd = tools.filter(c => c.name == "recall" || c.name == "reveal"), wr = [];
    if (m > 0) wr.push('the <code style="--c:var(--tool-interaction)">move</code> captures update the map and the scene graph');
    if (NC) wr.push("the task note is kept for later tasks");
    $("scene").innerHTML = (rd.length ? rd.map(c => `<p class="rline"><b>Read</b> by <code style="--c:var(${GL[c.g]})">${c.name}</code>${c.name == "reveal" ? ": the archived frames of " + esc((c.args.targets || []).join(", ")) + ", shown to the VLM" : ""}</p>${c.result ? `<pre class="res sm">${hl(c.result.trim(), fi)}</pre>` : ""}`).join("") : "")
      + (wr.length ? `<p class="rline"><b>Written:</b> ${wr.join("; ")}.</p>` : "")
      + (!rd.length && !wr.length ? '<p class="mut">Not read or written at this call.</p>' : "");
    const img = $("map"), B = CALLS.box;
    if (cd && cd.map) { img.style.display = ""; img.src = BASE + "maps/" + cd.map; img.style.left = (cd.ox / B.w * 100) + "%"; img.style.top = (cd.oy / B.h * 100) + "%"; img.style.width = (cd.w / B.w * 100) + "%"; img.style.height = (cd.hh / B.h * 100) + "%"; }
    else img.style.display = "none";
    img.parentElement.classList.toggle("empty", !(cd && cd.map));
    {
      const tasky = cd && /^task:/.test(cd.text), cut = tasky ? cd.text.indexOf("\n\n") : -1;
      const head = tasky ? (cut < 0 ? cd.text : cd.text.slice(0, cut)) : "", rest = cd ? (tasky ? (cut < 0 ? "" : cd.text.slice(cut + 2)) : cd.text) : "";
      $("ttask").innerHTML = cd ? hl(head.replace(/\s*\(task \d+\)\s*$/m, ""), fi) : '<span class="mut">no context recorded</span>';
      $("ttask").hidden = !!cd && !head;
      $("tmap").innerHTML = hl(rest, fi); $("tmap").parentElement.hidden = !rest;
      $("tmap").parentElement.classList.remove("full"); $("more").textContent = "Show more"; exPanel.classList.remove("tall");
    }
    exOpen(exCur);
    if (window.MV_SYNC) window.MV_SYNC(ti, ci);
  }
  window.MV_PICK = pick;
  function step(n) { const i = callIdx(sel[0], sel[1]) + n; if (i >= 0 && i < flat.length) pick(flat[i][0], flat[i][1]); }
  addEventListener("keydown", e => { if (!(root.matches(":hover") || root.contains(document.activeElement))) return; if (e.key == "ArrowLeft") step(-1); if (e.key == "ArrowRight") step(1); });
  addEventListener("resize", () => { build(); barProgress(Math.max(0, progressNow()[0])); });
  const h = location.hash.match(/^#m=(\d+),(\d+)$/); pick(...(h ? [+h[1], +h[2]] : [2, 0]));
})();
