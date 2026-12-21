(function () {
  var D = [
    ['MSGNav keeps a 3D scene graph of named objects with images and calls the VLM at points that its pipeline sets.', ' Here it exhausts its budget of robot actions in seven of the ten tasks.'],
    ['3D-Mem keeps memory snapshots, images that each show a cluster of objects, and it calls a VLM at points that its pipeline sets.', ' Here it finds the handrail but never the clothes, although they are placed near the start.'],
    ['After every short move, a turn and at most 1&thinsp;m forward, the <i>unpaced</i> agent shows the VLM only the current camera image. It keeps the whole episode in one conversation, without scene memory, tool chaining, or a fresh context per task.', ' Here it stops exploring early and solves four tasks, all for the target near the start.'],
    ['The <i>geometric</i> agent keeps only a depth-based map of free and blocked space, without objects or areas. It thus moves only to frontiers and points.', ' Here it solves eight tasks: it reaches the hanging clothes twice, then stops 11&thinsp;m from them in two later tasks.'],
    ['<span class="method">PacedNav</span> keeps a persistent scene memory outside the VLM. The VLM reads a compact view of it, retrieves details on demand, and composes high-level actions into plans, so it also decides when it is next consulted.', ' Here it explores in the first task, then goes straight back and forth between targets.']
  ];
  var MODELS = {1: 'gpt-6-luna', 2: 'gpt-6.1-sol', 3: 'qwen3.8-27b', 4: 'gpt-6-luna', 5: 'gpt-6.1-sol'}, ROLE = {'gpt-6-luna': 'cheaper', 'gpt-6.1-sol': 'capable', 'qwen3.8-27b': 'open-weight', 'gpt-6-astra': 'flagship'};
  var SCENES = {
    1: 'Ten tasks alternate between a wooden handrail and hanging clothes, given by category, description, or image. <span class="method">PacedNav</span> solves all ten, and the other agents solve one to eight. The <i>unpaced</i> agent gives up on six tasks without searching, so its lower token count comes from the tasks it leaves unfinished.',
    2: 'Nine tasks, three each for a refrigerator, a picture, and a rug, five of them given by an image. <span class="method">PacedNav</span> solves all nine at the lowest token cost. The <i>geometric</i> agent also solves all nine. The <i>unpaced</i> agent solves all nine too, at 4.5 to 58 times the cost. MSGNav and 3D-Mem each miss one image task.',
    3: 'Six tasks for a carpet, a refrigerator, a freezer, a dresser, and a boiler, given by category, description, or image. <span class="method">PacedNav</span> and 3D-Mem each solve four, <span class="method">PacedNav</span> sooner and at about half of 3D-Mem\'s token cost. The <i>geometric</i> agent solves two and MSGNav one. No agent finds the dresser, and the <i>unpaced</i> agent has no run in this house.',
    4: 'Nine tasks for a microwave, a footrest, a refrigerator, a picture, and a mirror, in a house where <span class="method">PacedNav</span>\'s lead is typical for this VLM. <span class="method">PacedNav</span> and 3D-Mem each solve eight. The <i>unpaced</i> agent stops early, with one task solved.',
    5: 'Nine tasks for a nightstand and a mirror, most given by image or description, in a house where <span class="method">PacedNav</span>\'s lead is typical for this VLM. <span class="method">PacedNav</span>, 3D-Mem, and the <i>unpaced</i> agent each solve five. <span class="method">PacedNav</span> and 3D-Mem spend under a tenth of the <i>unpaced</i> agent\'s token cost.'
  };
  var CLIPS = 7;
  var KEYS = ['msgnav', '3dmem', 'unpaced', 'geometric', 'pacednav'];
  var TOK = {"1": [[1823528, "1.82M", 1823528], [334998, "335k", 334998], [165228, "165k&ndash;931k", 930962], [332234, "332k", 332234], [237644, "238k", 237644]], "2": [[9191212, "9.19M", 9191212], [6713500, "6.71M", 6713500], [8341152, "8.34M&ndash;106.51M", 106506400], [2684272, "2.68M", 2684272], [1843260, "1.84M", 1843260]], "3": [[630706, "631k", 630706], [435639, "436k", 435639], null, [649092, "649k", 649092], [223326, "223k", 223326]], "4": [[478675, "479k", 478675], [129526, "130k", 129526], [97508, "97.5k&ndash;481k", 480663], [337458, "337k", 337458], [105261, "105k", 105261]], "5": [[9657041, "9.66M", 9657041], [2170400, "2.17M", 2170400], [30069240, "30.07M&ndash;466.69M", 466686200], [2507360, "2.51M", 2507360], [2458012, "2.46M", 2458012]]};

  function tokens() {
    var row = TOK[scene] || [], N = 12;
    var mn = Math.min.apply(null, row.filter(Boolean).map(function (v) { return v[2]; }));
    function n(x) { return Math.max(1, Math.min(N, 1 + Math.floor(3 * Math.log10(x / 1e5)))); }
    document.querySelectorAll('#cmp-agents button').forEach(function (b, i) {
      if (!b.querySelector('.nm')) { var nm = document.createElement('span'); nm.className = 'nm'; while (b.firstChild) nm.appendChild(b.firstChild); b.appendChild(nm); }
      var t = b.querySelector('.cmp-tok'); if (!t) { t = document.createElement('span'); t.className = 'cmp-tok'; b.appendChild(t); }
      var ss = b.querySelector('.sts'); if (ss) ss.remove();
      var v = row[i]; if (!v) { t.innerHTML = ''; return; }
      var k0 = n(v[0]), k = n(v[2]), d = '';
      for (var j = 0; j < N; j++) d += '<i class="' + (j < k0 ? 'on' : j < k ? 'on rng' : '') + '">$</i>';
      var AG = timeline[scene] && timeline[scene].agents, A = AG && (AG[String(i + 1)] || AG[KEYS[i]]);
      if (A && A.tasks) {
        var st = '<span class="sts">' + A.found_total + '/' + A.tasks.length + '<svg viewBox="0 0 24 24" aria-label="solved"><path d="M12 2l2.9 6.9 7.1.6-5.4 4.7 1.7 7.3L12 17.8 5.7 21.5l1.7-7.3L2 9.5l7.1-.6z"/></svg>';
        b.insertAdjacentHTML('afterbegin', st + '</span>');
      }
      t.innerHTML = '<span class="dol' + (v[2] === mn ? ' low' : '') + '" title="one $ below 215k tokens, one more per factor of 2.15">' + d + '</span><span class="tv' + (v[2] === mn ? ' low' : '') + '">' + v[1] + ' tok.</span>';
    });
  }

  var NO_RUN = {3: [2]};
  var file = document.getElementById('cmp-file'),
      desc = document.getElementById('cmp-desc'), stepEl = document.getElementById('cmp-step'),
      goalEl = document.getElementById('cmp-goal'), solvedEl = document.getElementById('cmp-solved'),
      askEl = document.getElementById('cmp-ask'),
      cap = document.getElementById('cmp-cap'),
      pp = document.getElementById('cmp-pp'), sel = 4, scene = 1, mode = 'file', timeline = {}, speed = 32;
  function player() { return file; }
  var ppWatch = null, built = null, shown = null, held = false, holdTimer = 0, heldAt = null, lastAt = null;
  function agentLine() {
    var AG = timeline[scene] && timeline[scene].agents;
    return AG && (AG[String(sel + 1)] || AG[KEYS[sel]]);
  }
  var blobUrl = null, blobFor = null;
  function canSeek(v, t) {
    for (var i = 0; i < v.seekable.length; i++) if (v.seekable.start(i) <= t && t <= v.seekable.end(i)) return true;
    return false;
  }
  function viaBlob(t) {
    if (location.protocol === 'file:') return;
    var url = file.getAttribute('src');
    if (blobFor === url) return;
    blobFor = url;
    fetch(url).then(function (r) { if (!r.ok) throw 0; return r.blob(); }).then(function (b) {
      if (file.getAttribute('src') !== url) return;
      if (blobUrl) URL.revokeObjectURL(blobUrl);
      blobUrl = URL.createObjectURL(b);
      file.addEventListener('loadedmetadata', function once() {
        file.removeEventListener('loadedmetadata', once);
        file.currentTime = t;
        var pr = file.play(); if (pr && pr.catch) pr.catch(function () {}); pp.textContent = 'Pause';
      });
      file.src = blobUrl;
    }).catch(function () { blobFor = null; });
  }
  function seek(A, k) {
    var x = A.tasks[k]; if (!x) return;
    held = false; heldAt = null; clearTimeout(holdTimer); lastAt = k; shown = null;
    var v = player(), t = x.t + .01;
    if (mode === 'file' && v.src.indexOf('blob:') !== 0 && !canSeek(v, t)) { viaBlob(t); return; }
    v.currentTime = t;
    if (mode === 'file' && v.src.indexOf('blob:') !== 0) v.addEventListener('seeked', function once() {
      v.removeEventListener('seeked', once);
      if (Math.abs(v.currentTime - t) > 1) viaBlob(t);
    });
    if (v.paused) { var pr = v.play(); if (pr && pr.catch) pr.catch(function () {}); pp.textContent = 'Pause'; }
  }
  function mk(tag, cls, txt) { var e = document.createElement(tag); if (cls) e.className = cls; if (txt != null) e.textContent = txt; return e; }
  function current(A) {
    var t = player().currentTime, at = 0;
    A.tasks.forEach(function (x, k) { if (t >= x.t) at = k; });
    return at;
  }
  function buildStep(A) {
    stepEl.innerHTML = ''; shown = null; held = false; heldAt = null; lastAt = null; clearTimeout(holdTimer);
    if (!A) return;
    var n = A.tasks[0].n, top = mk('div', 'tsr'), ticks = mk('span', 'tticks');
    var tp = mk('button', 'tplay'); tp.type = 'button'; tp.onclick = function () { pp.click(); };
    function draw() { var on = pp.textContent === 'Pause'; tp.setAttribute('aria-label', on ? 'pause' : 'play');
      tp.innerHTML = on ? '<svg viewBox="0 0 18 20" aria-hidden="true"><path class="hd" fill="none" d="M5.2 4.3C5.4 8.1 5 11.9 5.3 15.7M12.8 4.2C13 8 12.7 12 12.9 15.8"/></svg>'
        : '<svg viewBox="0 0 18 20" aria-hidden="true"><path class="hd" d="M3.4 2.6C3 6.5 3.3 12.2 3.6 17.3 7.4 15.3 11.6 12.4 15.4 10 11.8 7.6 7.4 4.9 3.4 2.6Z"/></svg>'; }
    if (ppWatch) ppWatch.disconnect(); ppWatch = new MutationObserver(draw); ppWatch.observe(pp, {childList: true, characterData: true, subtree: true}); draw();
    top.append(tp, ticks);
    for (var k = 0; k < n; k++) (function (k) {
      var x = mk('button', 'tk', String(k + 1)); x.type = 'button'; x.setAttribute('aria-label', 'Task ' + (k + 1));
      x.disabled = k >= A.tasks.length; x.onclick = function () { seek(A, k); }; ticks.appendChild(x);
    })(k);
    var st = stepEl.appendChild(mk('div', 'tstep')); st.append(mk('div', 'tcap', 'Select a search task'), top);
  }
  function taskLine() {
    var A = agentLine(), key = scene + ':' + sel + ':' + !!A;
    if (key !== built) { built = key; buildStep(A); }
    if (!A) { goalEl.innerHTML = '&nbsp;'; solvedEl.hidden = true; askEl.innerHTML = ''; askEl.dataset.key = ''; return; }
    var t = player().currentTime, live = current(A);
    if (lastAt != null && live === lastAt + 1 && mode === 'file' && !file.paused && !held) {
      file.pause(); held = true; heldAt = lastAt; pp.textContent = 'Play';
      clearTimeout(holdTimer);
      holdTimer = setTimeout(function () { if (held) { held = false; heldAt = null; shown = null; var pr = file.play(); if (pr && pr.catch) pr.catch(function () {}); pp.textContent = 'Pause'; } }, 2500);
    }
    lastAt = live;
    var at = heldAt != null ? heldAt : live, cur = A.tasks[at], next = A.tasks[at + 1];
    var ended = heldAt != null || (next ? t >= next.t : (A.done != null && t >= A.done));
    var solved = (next ? next.found : A.found_total) > cur.found;
    solvedEl.hidden = false;
    var star = document.getElementById('cmp-star');
    if (!star) { star = mk('span', 'cmp-star'); star.id = 'cmp-star'; star.setAttribute('aria-hidden', 'true'); star.appendChild(mk('b')); file.parentElement.appendChild(star); }
    star.classList.toggle('on', ended); star.classList.toggle('won', solved); star.firstChild.textContent = solved ? 'solved' : 'task failed';
    var now = at + ':' + ended;
    if (now === shown) return;
    shown = now;
    var ticks = stepEl.querySelectorAll('.tk'), arrows = stepEl.querySelectorAll('.tarr');
    ticks.forEach(function (x, k) {
      x.className = 'tk' + (k === at ? ' now' : k < at ? ' past' : ' next');
      if (k === at) x.setAttribute('aria-current', 'step'); else x.removeAttribute('aria-current');
      var fin = k < at || (k === at && ended), sv = A.tasks[k] && ((A.tasks[k + 1] ? A.tasks[k + 1].found : A.found_total) > A.tasks[k].found);
      x.classList.toggle('won', fin && !!sv); x.classList.toggle('lost', fin && !sv);
    });
    if (arrows.length) { arrows[0].disabled = at === 0; arrows[1].disabled = at >= A.tasks.length - 1; }
    var lb = stepEl.querySelector('.tof'); if (lb) lb.textContent = 'Task ' + (at + 1) + ' of ' + A.tasks[0].n;
    goalEl.textContent = ''; goalEl.append(mk('span', 'tn', (at + 1) + '.'), ' ' + cur.goal);
    if (cur.how) { var kind = mk('i', 'gkind', cur.how); goalEl.append(' ', kind); }
    var ask = cur.how === 'description' && cur.desc ? 'd:' + cur.desc : cur.how === 'image' ? 'i:' + scene + ':' + cur.k : '';
    if (askEl.dataset.key !== ask) {
      askEl.dataset.key = ask; askEl.innerHTML = '';
      if (ask[0] === 'd') askEl.appendChild(mk('div', 'atxt', cur.desc.replace(/^\s*(\S)/, function (m) { return m.toUpperCase(); })));
      else if (ask[0] === 'i') { var img = mk('img'); img.alt = 'goal image'; img.src = 'compare/scene' + scene + '/goal_' + cur.k + '.jpg'; askEl.appendChild(img); }
      askEl.style.display = ask ? '' : 'none';
    }
    solvedEl.className = 'badge' + (!ended ? ' pending' : solved ? ' ok' : '');
    solvedEl.textContent = !ended ? 'searching\u2026' : solved ? 'solved' : 'not solved';
  }
  file.addEventListener('loadedmetadata', function () {
    if (file.videoWidth) document.getElementById('cmp-caps').style.setProperty('--mapx', ((file.videoHeight + 10) / file.videoWidth).toFixed(4));
  });
  function loop() { taskLine(); requestAnimationFrame(loop); }
  loop();
  function setMode(m) {
    mode = m;
    file.hidden = m !== 'file';
  }
  function playFrom0(v) { try { v.currentTime = 0; var pr = v.play(); if (pr && pr.catch) pr.catch(function () {}); pp.textContent = 'Pause'; } catch (e) {} }
  function load() {
    var url = 'compare/scene' + scene + '/agent' + (sel + 1) + '.mp4?v=' + CLIPS;
    setMode('file'); file.onerror = null;
    file.onerror = function () {
      file.onerror = null; file.removeAttribute('src'); file.hidden = true;
    };
    file.src = url; file.load(); playFrom0(file);
  }
  function loadTimeline(s) {
    if (timeline[s]) return;
    if (location.protocol === 'file:') { viaScript(s); return; }
    var urls = ['compare/scene' + s + '/timeline.json?v=' + CLIPS];
    (function next(i) {
      if (i >= urls.length) { viaScript(s); return; }
      fetch(urls[i]).then(function (r) { if (!r.ok) throw 0; return r.json(); })
        .then(function (d) { timeline[s] = d; setCaption(); }).catch(function () { next(i + 1); });
    })(0);
  }
  function viaScript(s) {
    var tag = document.createElement('script');
    tag.src = 'compare/scene' + s + '/timeline.js?v=' + CLIPS;
    tag.onload = function () { var d = (window.PAGE_TIMELINES || {})[s]; if (d) { timeline[s] = d; setCaption(); } };
    document.head.appendChild(tag);
  }
  function setCaption() {
    var sp = timeline[scene] && timeline[scene].speed || speed;
    cap.innerHTML = SCENES[scene]; tokens(); var fc = document.querySelector('#cmp-caps figcaption'); if (fc) fc.innerHTML = 'Robot camera<br><span class="cmp-vlm">The ' + ROLE[MODELS[scene]] + '&nbsp;VLM&nbsp;(<i>' + MODELS[scene] + '</i>), sped up ' + sp + '&times;</span>';
  }
  pp.addEventListener('click', function () { if (held) { held = false; heldAt = null; shown = null; } clearTimeout(holdTimer); var v = player(); if (v.paused) { v.play(); pp.textContent = 'Pause'; } else { v.pause(); pp.textContent = 'Play'; } });
  var abtns = document.querySelectorAll('#cmp-agents button'), sbtns = document.querySelectorAll('#cmp-scenes button');
  function sync() {
    abtns.forEach(function (b) {
      var i = +b.dataset.i, off = (NO_RUN[scene] || []).indexOf(i) >= 0, on = i === sel;
      b.disabled = off; b.title = off ? 'no run' : '';
      b.classList.toggle('on', on); b.setAttribute('aria-selected', on);
    });
    sbtns.forEach(function (b) { var on = +b.dataset.s === scene; b.classList.toggle('on', on); b.setAttribute('aria-selected', on); });
    desc.style.opacity = 0;
    setTimeout(function () { desc.innerHTML = D[sel][0] + (scene === 1 ? D[sel][1] : ''); desc.style.opacity = 1; }, 150);
    setCaption(); loadTimeline(scene);
  }
  function pick(i) { sel = i; sync(); load(); }
  function pickScene(s) {
    scene = s;
    if ((NO_RUN[scene] || []).indexOf(sel) >= 0) sel = 4;
    sync(); load();
  }
  abtns.forEach(function (b) { b.addEventListener('click', function () { if (!b.disabled) pick(+b.dataset.i); }); });
  sbtns.forEach(function (b) { b.addEventListener('click', function () { pickScene(+b.dataset.s); }); });
  pick(4);
})();
