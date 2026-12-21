(function () {
  var base = 'other/';
  var S = [
    {file: 'coffee_machine', d: 'Checks the room by the start, comes back down the corridor, crosses its own path, and turns back into the kitchen.', goal: 'coffee machine', split: 'val_unseen', m: 45.0},
    {file: 'bath_cabinet', d: 'Walks out to the right wing, comes back past the start, and loops round to a bathroom near where it began.', goal: 'bath cabinet', split: 'val_seen_synonyms', m: 42.5},
    {file: 'lamp', d: 'Searches back and forth in the rooms to the right, then makes a wide loop round to the lamp.', goal: 'lamp', split: 'val_seen_synonyms', m: 44.0},
    {file: 'chest_of_drawers', d: 'Looks into two rooms ahead, turns back, then crosses to the far wing and finds it in the corner room.', goal: 'chest of drawers', split: 'val_seen_synonyms', m: 43.6}
  ];
  var root = document.getElementById('other'), vid = document.getElementById('oth-file'),
      still = document.getElementById('oth-still'), wait = document.getElementById('oth-wait'),
      pp = document.getElementById('oth-pp');
  function show(i) {
    var s = S[i];
    root.querySelectorAll('#oth-scenes button').forEach(function (b) {
      var on = +b.dataset.s === i; b.classList.toggle('on', on); b.setAttribute('aria-selected', on);
    });
    document.getElementById('oth-cap').textContent = s.d + ' Found after walking ' + Math.round(s.m) + ' m.';
    vid.hidden = true; still.hidden = true; wait.hidden = false; pp.hidden = true;
    vid.onloadeddata = function () { wait.hidden = true; still.hidden = true; vid.hidden = false; pp.hidden = false; pp.textContent = 'Pause'; vid.play().catch(function () {}); };
    vid.onerror = function () {
      still.onload = function () { wait.hidden = true; still.hidden = false; };
      still.onerror = function () { still.hidden = true; wait.hidden = false; };
      still.src = base + s.file + '_50.png';
    };
    vid.src = base + s.file + '.mp4?v=3';
  }
  root.querySelectorAll('#oth-scenes button').forEach(function (b) {
    b.addEventListener('click', function () { show(+b.dataset.s); });
  });
  pp.addEventListener('click', function () {
    if (vid.paused) { vid.play().catch(function () {}); pp.textContent = 'Pause'; } else { vid.pause(); pp.textContent = 'Play'; }
  });
  var star = document.createElement('span'); star.className = 'cmp-star won'; star.setAttribute('aria-hidden', 'true');
  star.appendChild(document.createElement('b')).textContent = 'solved'; vid.parentElement.appendChild(star);
  vid.addEventListener('timeupdate', function () { star.classList.toggle('on', !vid.hidden && vid.duration > 0 && vid.currentTime >= vid.duration - 2); });
  vid.addEventListener('emptied', function () { star.classList.remove('on'); });
  show(0);
})();
