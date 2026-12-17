(() => {
  // h(x,y) = 10x² + y². With beta = 0 the same recurrence gives ordinary GD.
  function trajectory(rate, beta, steps) {
    let x = 1, y = 1, sx = 0, sy = 0;
    const points = [{ x, y }];
    for (let t = 1; t <= steps; t++) {
      sx = beta * sx + 20 * x;
      sy = beta * sy + 2 * y;
      x -= rate * sx;
      y -= rate * sy;
      points.push({ x, y });
    }
    return points;
  }

  const center = 117; // Half the inner SVG width and height.
  const format = (value, places) => {
    const rounded = value.toFixed(places);
    return Number(rounded) === 0 ? (0).toFixed(places) : rounded.replace('-', '−');
  };

  function plot(chart, points, scale) {
    const path = chart.querySelector('.gd-path');
    const dots = chart.querySelector('.gd-dots');
    const point = chart.querySelector('.gd-point');
    const coords = chart.querySelector('.gd-coords');
    const loss = chart.querySelector('.gd-loss');
    const X = x => center + scale * x;
    const Y = y => center - scale * y;
    // On h = c, the semi-axes are sqrt(c/10) and sqrt(c).
    const levels = [0.125, 0.5, 1, 2, 4, 7, 11, 18, 28, 42, 60, 85, 115];
    const contours = levels.map(c => '<ellipse cx="117" cy="117" rx="' +
      scale * Math.sqrt(c / 10) + '" ry="' + scale * Math.sqrt(c) + '"/>');
    chart.querySelector('.gd-lines').innerHTML = contours.join('') +
      '<path d="M0 117H234 M117 0V234"/><circle cx="117" cy="117" r="2.5" fill="var(--muted)"/>';
    const labels = ['<text x="280" y="129">x</text><text x="163" y="17">y</text>'];
    for (let i = -Math.floor(center / scale); i <= center / scale; i++) {
      labels.push('<text x="' + (30 + X(i)) + '" y="257">' + i + '</text>',
                  '<text x="15" y="' + (11 + Y(i)) + '">' + i + '</text>');
    }
    chart.querySelector('.gd-ticks').innerHTML = labels.join('');
    const vertices = points.map(({ x, y }) => X(x) + ',' + Y(y));
    const marks = points.map(({ x, y }) => '<circle cx="' + X(x) + '" cy="' + Y(y) + '" r="3.3"/>');
    let lastIndex = -1;

    return position => {
      const index = Math.floor(position);
      const fraction = position - index;
      const a = points[index], b = points[index + 1] || a;
      const x = X(a.x + (b.x - a.x) * fraction);
      const y = Y(a.y + (b.y - a.y) * fraction);
      path.setAttribute('points', vertices.slice(0, index + 1).concat(x + ',' + y).join(' '));
      point.setAttribute('cx', x);
      point.setAttribute('cy', y);
      // Report only actual iterates, never a loss on the interpolated segment.
      if (index !== lastIndex) {
        dots.innerHTML = marks.slice(0, index + 1).join('');
        coords.textContent = '(' + format(a.x, 4) + ', ' + format(a.y, 4) + ')';
        loss.textContent = format(10 * a.x ** 2 + a.y ** 2, 4);
        lastIndex = index;
      }
    };
  }

  function init(root) {
    const get = selector => root.querySelector(selector);
    const rate = get('[name=rate]'), beta = get('[name=momentum]');
    const play = get('.gd-play'), prev = get('.gd-prev'), next = get('.gd-next');
    const counter = get('.kvd-counter');
    const steps = Number(root.dataset.steps);
    const reduce = matchMedia('(prefers-reduced-motion: reduce)');
    let position = Number(root.dataset.step), target = position;
    let frame, timer, playing = false, plots;

    function draw(value) {
      position = value;
      plots.forEach(render => render(position));
      const step = Math.floor(position);
      const text = step + ' / ' + steps;
      if (counter.textContent !== text) counter.textContent = text;
      prev.disabled = target === 0;
      next.disabled = target === steps;
      const label = playing ? '暂停' : (position === steps ? '重播' : '播放');
      if (play.textContent !== label) play.textContent = label;
    }

    function update() {
      rate.previousElementSibling.value = rate.valueAsNumber.toFixed(3);
      beta.previousElementSibling.value = beta.valueAsNumber.toFixed(2);
      const paths = [0, beta.valueAsNumber].map(b => trajectory(rate.valueAsNumber, b, steps));
      // Choose a common viewport once per parameter change so that stepping never rescales it.
      const extent = Math.max(1, ...paths.flat().map(p => Math.max(Math.abs(p.x), Math.abs(p.y))));
      plots = paths.map((path, i) => plot(root.querySelectorAll('.gd-chart')[i], path, 101 / extent));
      draw(position);
    }

    function move(to, autoplay = false) {
      cancelAnimationFrame(frame);
      clearTimeout(timer);
      playing = autoplay;
      target = to;
      const from = position, start = performance.now();
      const duration = reduce.matches || from === to ? 0 : Math.min(750, 330 * Math.abs(to - from));
      function tick(now) {
        const t = duration ? Math.min(1, (now - start) / duration) : 1;
        if (t < 1) {
          draw(from + (to - from) * t * t * (3 - 2 * t));
          frame = requestAnimationFrame(tick);
          return;
        }
        playing = autoplay && to < steps;
        draw(to);
        if (playing) timer = setTimeout(() => move(to + 1, true), 950);
      }
      tick(start);
    }

    play.addEventListener('click', () => {
      if (playing) move(target);
      else move(target === steps ? 0 : target + 1, true);
    });
    prev.addEventListener('click', () => move(Math.max(0, target - 1)));
    next.addEventListener('click', () => move(Math.min(steps, target + 1)));
    get('.gd-reset').addEventListener('click', () => {
      rate.value = rate.defaultValue;
      beta.value = beta.defaultValue;
      update();
      move(Number(root.dataset.step));
    });
    [rate, beta].forEach(input => input.addEventListener('input', update));
    update();
    get('.kv-demo-fallback').hidden = true;
    get('.gd-lab').hidden = false;
  }

  document.querySelectorAll('.gd-demo').forEach(init);
})();
