/*
 * 线性层 Y = XW 矩阵求导逐拍连线点亮动画（60fps Canvas）。
 * 核心设计准则：
 * 1. 空间恒定：输入 X、权重 W、输出 Y（反向时为上游梯度 G_Y）三张矩阵全程固定原位，绝不跳动换位；
 * 2. 逐拍递进（线到格亮）：从全灰状态开始，每一步只叠加一个动作——新连线从已点亮格平滑生长至目标格，
 *    目标格在连线抵达时才从灰色点亮；同一幕内已点亮的格子和已画好的连线保持常亮不闪烁；
 * 3. 交互保留：点击任意格子可切换追踪的样本行 t、输入维 i、输出维 j，切换步骤与自动播放均保留选择，仅“重置”恢复初始状态。
 */
(() => {
  const SUBS = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'];
  const sub = (n) => String(n).split('').map((d) => SUBS[+d] || d).join('');
  const fmt = (v) => (v < 0 ? `−${Math.abs(v)}` : String(v));
  const paren = (v) => (v < 0 ? `(−${Math.abs(v)})` : String(v));

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const lerpArr = (a, b, t) => a.map((v, i) => lerp(v, b[i], t));
  const easeInOut = (x) => {
    const t = clamp(x, 0, 1);
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  };
  const smoothstep = (e0, e1, x) => {
    const t = clamp((x - e0) / (e1 - e0 || 1), 0, 1);
    return t * t * (3 - 2 * t);
  };

  // Unlit calm gray vs vivid lit colors
  const COL_GRAY = {
    fill: [26, 35, 52, 0.58],
    stroke: [71, 85, 105, 0.52],
    top: 'rgba(148, 163, 184, 0.58)',
    bot: 'rgba(100, 116, 139, 0.52)',
    hex: '#64748b'
  };
  const COL_FOCUS = {
    fill: [88, 62, 16, 0.94],
    stroke: [250, 204, 21, 1],
    top: '#fef9c3',
    bot: '#fde047',
    hex: '#facc15'
  };
  const COL_GRAD = {
    fill: [127, 29, 29, 0.94],
    stroke: [248, 113, 113, 1],
    top: '#fee2e2',
    bot: '#fca5a5',
    hex: '#f87171'
  };
  const PALETTE = [
    { fill: [28, 64, 142, 0.92], stroke: [96, 165, 250, 1],  top: '#dbeafe', bot: '#93c5fd', hex: '#60a5fa' }, // 蓝
    { fill: [124, 62, 16, 0.92], stroke: [251, 191, 36, 1],  top: '#fef3c7', bot: '#fcd34d', hex: '#fbbf24' }, // 橙
    { fill: [18, 94, 64, 0.92],  stroke: [52, 211, 153, 1],  top: '#d1fae5', bot: '#6ee7b7', hex: '#34d399' }, // 绿
    { fill: [98, 42, 132, 0.92], stroke: [192, 132, 252, 1], top: '#f3e8ff', bot: '#d8b4fe', hex: '#c084fc' }, // 紫
  ];

  const rgba = (arr) => `rgba(${Math.round(arr[0])},${Math.round(arr[1])},${Math.round(arr[2])},${clamp(arr[3], 0, 1).toFixed(3)})`;

  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };

  const matMul = (A, B) => {
    const m = A.length, k = A[0].length, n = B[0].length;
    const out = Array.from({ length: m }, () => Array(n).fill(0));
    for (let r = 0; r < m; r++) {
      for (let c = 0; c < n; c++) {
        let s = 0;
        for (let p = 0; p < k; p++) s += A[r][p] * B[p][c];
        out[r][c] = s;
      }
    }
    return out;
  };

  function evalQuad(p0, pc, p1, t) {
    const u = 1 - t;
    return [
      u * u * p0[0] + 2 * u * t * pc[0] + t * t * p1[0],
      u * u * p0[1] + 2 * u * t * pc[1] + t * t * p1[1],
    ];
  }

  function evalQuadTangent(p0, pc, p1, t) {
    return [
      2 * (1 - t) * (pc[0] - p0[0]) + 2 * t * (p1[0] - pc[0]),
      2 * (1 - t) * (pc[1] - p0[1]) + 2 * t * (p1[1] - pc[1]),
    ];
  }

  function roundRectPath(ctx, x, y, w, h, r) {
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x, y, w, h, r);
    else ctx.rect(x, y, w, h);
  }

  function findRectExitT(p0, pc, p1, rect, fromEnd = false) {
    const pad = fromEnd ? 4.5 : 2.5;
    const hw = rect.w / 2 + pad;
    const hh = rect.h / 2 + pad;
    const inside = (pt) => Math.abs(pt[0] - rect.x) <= hw && Math.abs(pt[1] - rect.y) <= hh;
    if (!fromEnd) {
      for (let k = 1; k <= 60; k++) {
        const t = k / 60;
        if (!inside(evalQuad(p0, pc, p1, t))) return Math.max(0, (k - 0.5) / 60);
      }
      return 0.12;
    }
    for (let k = 59; k >= 0; k--) {
      const t = k / 60;
      if (!inside(evalQuad(p0, pc, p1, t))) return Math.min(1, (k + 0.5) / 60);
    }
    return 0.88;
  }

  function drawSubQuadCurve(ctx, p0, pc, p1, t0, t1, prog, color, width = 2.2, alpha = 0.92) {
    const p = clamp(prog, 0, 1);
    if (p <= 0.015 || alpha <= 0.02 || t1 <= t0 + 0.01) return null;
    const tCur = lerp(t0, t1, p);
    ctx.save();
    ctx.globalAlpha *= alpha;
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineCap = 'round';
    const segs = 28;
    ctx.beginPath();
    for (let s = 0; s <= segs; s++) {
      const t = lerp(t0, tCur, s / segs);
      const [x, y] = evalQuad(p0, pc, p1, t);
      if (s === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
    return { tip: evalQuad(p0, pc, p1, tCur), tan: evalQuadTangent(p0, pc, p1, tCur) };
  }

  function drawCurveArrowHead(ctx, tip, tan, color, alpha = 0.92) {
    if (!tip || !tan || alpha <= 0.02) return;
    ctx.save();
    ctx.globalAlpha *= alpha;
    ctx.fillStyle = color;
    const len = Math.hypot(tan[0], tan[1]) || 1;
    const ux = tan[0] / len, uy = tan[1] / len;
    const h = 7.5, w = 3.7;
    ctx.beginPath();
    ctx.moveTo(tip[0], tip[1]);
    ctx.lineTo(tip[0] - ux * h - uy * w, tip[1] - uy * h + ux * w);
    ctx.lineTo(tip[0] - ux * h + uy * w, tip[1] - uy * h - ux * w);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawPulse(ctx, x, y, hex, alpha = 1) {
    if (alpha <= 0.02) return;
    ctx.save();
    ctx.globalAlpha *= alpha;
    ctx.shadowColor = hex;
    ctx.shadowBlur = 11;
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(x, y, 3.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = hex;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.restore();
  }

  function init(root) {
    if (root.classList.contains('kvd-ready')) return;
    const src = root.querySelector('.mgd-demo-data');
    if (!src) return;
    let demo;
    try { demo = JSON.parse(src.textContent); } catch (e) { return; }
    const X = demo.X, W = demo.W, GY = demo.GY;
    const steps = demo.steps || [];
    if (!X || !W || !GY || !steps.length) return;

    const T = X.length, Din = X[0].length, Dout = W[0].length;
    const Y = matMul(X, W);
    const XT = X[0].map((_, c) => X.map((row) => row[c]));
    const WT = W[0].map((_, c) => W.map((row) => row[c]));
    const GW = matMul(XT, GY);
    const GX = matMul(GY, WT);

    const def = demo.defaults || { t: 0, i: 1, j: 2 };
    let sel = { t: def.t, i: def.i, j: def.j };
    let cur = 0;
    let prevStep = 0;
    let prog = 1; // 0 -> 1 animation progress within current step
    let transAnim = null;
    let autoTimer = null;
    let visible = true;
    let hoverKey = '';
    const speeds = [1, 2, 0.5];
    let speedIdx = 0;
    const reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;

    // Build DOM
    const stage = el('div', 'kvd-stage');
    const viewport = el('div', 'mgd-viewport');
    const canvas = el('canvas', 'mgd-canvas');
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', demo.title || '线性层矩阵关联与反向传播逐拍动画');
    const hud = el('div', 'mgd-hud');
    const badge = el('span', 'mgd-badge', '');
    const tip = el('span', 'mgd-tip', '点击任意格子可切换追踪对象');
    hud.append(badge, tip);
    viewport.append(canvas, hud);

    const eqBar = el('div', 'mgd-eq');

    const bar = el('div', 'mgd-bar');
    const scrubBox = el('div', 'mgd-scrub');
    const scrubLabel = el('label', '', '本步动画');
    const scrubInput = el('input');
    scrubInput.type = 'range';
    scrubInput.min = '0';
    scrubInput.max = '100';
    scrubInput.value = '100';
    const scrubVal = el('span', 'kvd-counter', '100%');
    scrubBox.append(scrubLabel, scrubInput, scrubVal);

    const legend = el('div', 'kvd-legend');
    legend.style.margin = '0';
    [
      ['#64748b', '未激活（灰）'],
      ['#facc15', '当前追查格'],
      ['#60a5fa', '关联支路 1'],
      ['#fbbf24', '关联支路 2'],
      ['#f87171', '汇合所得梯度']
    ].forEach(([hex, labelText]) => {
      const item = el('span', 'kvd-legend-item');
      const sw = el('span', 'mgd-dot');
      sw.style.background = hex;
      item.append(sw, document.createTextNode(labelText));
      legend.appendChild(item);
    });
    bar.append(scrubBox, legend);

    const text = el('p', 'kvd-text');
    text.setAttribute('aria-live', 'polite');

    const controls = el('div', 'kvd-controls');
    const prevBtn = el('button', 'kvd-btn', '上一步');
    const counter = el('span', 'kvd-counter');
    const nextBtn = el('button', 'kvd-btn kvd-primary', '下一步');
    const playBtn = el('button', 'kvd-btn', '自动播放');
    const resetBtn = el('button', 'kvd-btn', '重置');
    const speedBtn = el('button', 'kvd-btn kvd-speed', '速度 1×');
    speedBtn.setAttribute('aria-label', '切换自动播放速度，当前 1×');
    [prevBtn, nextBtn, playBtn, resetBtn, speedBtn].forEach((b) => { b.type = 'button'; });
    controls.append(prevBtn, counter, nextBtn, playBtn, resetBtn, speedBtn);

    stage.append(viewport, eqBar, bar, text, controls);
    const fallback = root.querySelector('.kv-demo-fallback');
    if (fallback) fallback.hidden = true;
    root.insertBefore(stage, src);
    root.classList.add('kvd-ready');

    // Fixed geometry of X (2x3), W (3x4), Y (2x4) — NEVER moves across steps!
    function computeFixedLayout(cw, ch) {
      const compact = cw < 600;
      const gap = compact ? (cw < 340 ? 3 : 4) : 6;
      const cellW = compact ? clamp((cw - 42) / 7.8, 30, 48) : clamp((cw - 108) / 11.4, 43, 54);
      const cellH = compact ? 38 : 45;

      const makeGrid = (mx, my, rows, cols) => {
        const totW = cols * cellW + (cols - 1) * gap;
        const totH = rows * cellH + (rows - 1) * gap;
        const x0 = mx - totW / 2 + cellW / 2;
        const y0 = my - totH / 2 + cellH / 2;
        const cells = [];
        for (let r = 0; r < rows; r++) {
          const row = [];
          for (let c = 0; c < cols; c++) {
            row.push({ x: x0 + c * (cellW + gap), y: y0 + r * (cellH + gap), w: cellW, h: cellH });
          }
          cells.push(row);
        }
        return {
          cells,
          bx0: mx - totW / 2 - 7,
          bx1: mx + totW / 2 + 7,
          by0: my - totH / 2 - 6,
          by1: my + totH / 2 + 6,
          cx: mx,
          cy: my
        };
      };

      let cX, cW, cY, ops = [];
      if (compact) {
        const wX = Din * cellW + (Din - 1) * gap;
        const wW = Dout * cellW + (Dout - 1) * gap;
        const midGap = cw < 340 ? 14 : 22;
        const left = (cw - (wX + wW + midGap)) / 2;
        cX = makeGrid(left + wX / 2, 134, T, Din);
        cW = makeGrid(left + wX + midGap + wW / 2, 134, Din, Dout);
        cY = makeGrid(cw / 2, 298, T, Dout);
      } else {
        const midY = ch * 0.59;
        const wX = Din * cellW + (Din - 1) * gap;
        const wW = Dout * cellW + (Dout - 1) * gap;
        const wY = Dout * cellW + (Dout - 1) * gap;
        const opGap = clamp((cw - 36 - (wX + wW + wY)) / 2, 22, 50);
        const tot = wX + wW + wY + opGap * 2;
        const left = (cw - tot) / 2;
        cX = makeGrid(left + wX / 2, midY, T, Din);
        cW = makeGrid(left + wX + opGap + wW / 2, midY, Din, Dout);
        cY = makeGrid(left + wX + opGap + wW + opGap + wY / 2, midY, T, Dout);
        ops = [
          { x: (cX.bx1 + cW.bx0) / 2, y: midY, text: '×' },
          { x: (cW.bx1 + cY.bx0) / 2, y: midY, text: '=' },
        ];
      }
      return { X: cX, W: cW, Y: cY, ops, compact };
    }

    // Build declarative beat specification for stepIdx (0..11)
    // Each cell entry has: { style, when: 'already' | 'self' | 'arrive' | 'reset_then_self' | 'merge' }
    // Each line entry has: { from: [mat,r,c], to: [mat,r,c], colorHex, state: 'existing' | 'grow' | 'pulse_bwd', archOverW?: boolean, bend?: number }
    function buildBeatSpec(stepIdx) {
      const id = steps[stepIdx].id;
      const { t, i, j } = sel;
      const t1 = t + 1, i1 = i + 1, j1 = j + 1;

      const cellSpec = {}; // key 'X:r:c' -> { style, timing, ring, top, bot }
      const lines = [];
      let titles = { X: `输入 X (${T}×${Din})`, W: `权重 W (${Din}×${Dout})`, Y: `输出 Y = XW (${T}×${Dout})` };
      let eqText = '';
      let descText = '';
      let resetFromPrevAct = false;
      let hideOps = false;

      // Default every cell to unlit gray with standard forward symbol & value
      for (let r = 0; r < T; r++) for (let c = 0; c < Din; c++) {
        cellSpec[`X:${r}:${c}`] = { style: COL_GRAY, timing: 'off', ring: false, top: `X${sub(r + 1)}${sub(c + 1)}`, bot: fmt(X[r][c]) };
      }
      for (let r = 0; r < Din; r++) for (let c = 0; c < Dout; c++) {
        cellSpec[`W:${r}:${c}`] = { style: COL_GRAY, timing: 'off', ring: false, top: `W${sub(r + 1)}${sub(c + 1)}`, bot: fmt(W[r][c]) };
      }
      for (let r = 0; r < T; r++) for (let c = 0; c < Dout; c++) {
        cellSpec[`Y:${r}:${c}`] = { style: COL_GRAY, timing: 'off', ring: false, top: `Y${sub(r + 1)}${sub(c + 1)}`, bot: fmt(Y[r][c]) };
      }

      if (id === 's1_gray') {
        eqText = `Y = X W   其中 X 为 ${T}×${Din}，W 为 ${Din}×${Dout}，输出 Y 为 ${T}×${Dout}`;
        descText = `初始状态：输入矩阵 X、权重矩阵 W 与输出矩阵 Y 固定排好，所有格子均为灰色未激活状态。点“下一步”先看单个输出格是怎么算出来的。`;
      } else if (id === 's2_lit_y') {
        cellSpec[`Y:${t}:${j}`] = { style: COL_FOCUS, timing: 'self', ring: true, top: `Y${sub(t1)}${sub(j1)}`, bot: fmt(Y[t][j]) };
        eqText = `选中输出格 Y${sub(t1)}${sub(j1)} = ${fmt(Y[t][j])} （第 ${t1} 行样本、第 ${j1} 列输出）`;
        descText = `在输出矩阵 Y 中单独点亮 Y${sub(t1)}${sub(j1)}（也可以直接点击 Y 中其他格子切换）。接下来追查：是哪些权重参与算出了它？`;
      } else if (id === 's3_line_y_w') {
        cellSpec[`Y:${t}:${j}`] = { style: COL_FOCUS, timing: 'already', ring: true, top: `Y${sub(t1)}${sub(j1)}`, bot: fmt(Y[t][j]) };
        for (let p = 0; p < Din; p++) {
          cellSpec[`W:${p}:${j}`] = { style: PALETTE[p], timing: 'arrive', ring: false, top: `W${sub(p + 1)}${sub(j1)}`, bot: fmt(W[p][j]) };
          lines.push({ from: ['Y', t, j], to: ['W', p, j], colorHex: PALETTE[p].hex, state: 'grow', bend: (p - 1) * 18 });
        }
        eqText = `Y${sub(t1)}${sub(j1)} 只用到了 W 的第 ${j1} 列：W₁${sub(j1)} = ${fmt(W[0][j])}，W₂${sub(j1)} = ${fmt(W[1][j])}，W₃${sub(j1)} = ${fmt(W[2][j])}`;
        descText = `Y${sub(t1)}${sub(j1)} 保持高亮，向中间伸出 3 条连线接通 W 的第 ${j1} 列，连线抵达后这 3 个权重格依次点亮；W 的其余列与 Y${sub(t1)}${sub(j1)} 无关，保持灰色。`;
      } else if (id === 's4_line_w_x') {
        cellSpec[`Y:${t}:${j}`] = { style: COL_FOCUS, timing: 'already', ring: true, top: `Y${sub(t1)}${sub(j1)}`, bot: fmt(Y[t][j]) };
        for (let p = 0; p < Din; p++) {
          cellSpec[`W:${p}:${j}`] = { style: PALETTE[p], timing: 'already', ring: false, top: `W${sub(p + 1)}${sub(j1)}`, bot: fmt(W[p][j]) };
          lines.push({ from: ['Y', t, j], to: ['W', p, j], colorHex: PALETTE[p].hex, state: 'existing', bend: (p - 1) * 18 });
          cellSpec[`X:${t}:${p}`] = { style: PALETTE[p], timing: 'arrive', ring: false, top: `X${sub(t1)}${sub(p + 1)}`, bot: fmt(X[t][p]) };
          lines.push({ from: ['W', p, j], to: ['X', t, p], colorHex: PALETTE[p].hex, state: 'grow', bend: (p - 1) * 16 });
        }
        const sym = Array.from({ length: Din }, (_, p) => `X${sub(t1)}${sub(p + 1)}W${sub(p + 1)}${sub(j1)}`).join(' + ');
        const num = Array.from({ length: Din }, (_, p) => `${paren(X[t][p])}·${paren(W[p][j])}`).join(' + ');
        eqText = `Y${sub(t1)}${sub(j1)} = ${sym} = ${num} = ${fmt(Y[t][j])}`;
        descText = `保留上一拍连线，再从这 3 个权重格向左连到 X 的第 ${t1} 行并点亮 X${sub(t1)}₁～X${sub(t1)}₃：蓝、橙、绿三对同色元素分别相乘再求和，就得到 Y${sub(t1)}${sub(j1)}。`;
      } else if (id === 's5_lit_w') {
        resetFromPrevAct = prevStep === 3;
        cellSpec[`W:${i}:${j}`] = { style: COL_FOCUS, timing: resetFromPrevAct ? 'reset_then_self' : 'self', ring: true, top: `W${sub(i1)}${sub(j1)}`, bot: fmt(W[i][j]) };
        eqText = `锁定单个权重 W${sub(i1)}${sub(j1)} = ${fmt(W[i][j])} ，追查它在前向里影响了 Y 的哪些格子`;
        descText = `现在反过来求权重梯度：先把全图褪回灰色，在中间 W 里单独点亮 W${sub(i1)}${sub(j1)}（点击 W 中任意格可换一个权重追查）。`;
      } else if (id === 's6_line_w_y') {
        cellSpec[`W:${i}:${j}`] = { style: COL_FOCUS, timing: 'already', ring: true, top: `W${sub(i1)}${sub(j1)}`, bot: fmt(W[i][j]) };
        for (let r = 0; r < T; r++) {
          cellSpec[`Y:${r}:${j}`] = { style: PALETTE[r], timing: 'arrive', ring: false, top: `Y${sub(r + 1)}${sub(j1)}`, bot: fmt(Y[r][j]) };
          lines.push({ from: ['W', i, j], to: ['Y', r, j], colorHex: PALETTE[r].hex, state: 'grow', bend: r === 0 ? -22 : 22 });
        }
        eqText = `受 W${sub(i1)}${sub(j1)} 影响的输出只有第 ${j1} 列：Y₁${sub(j1)} 与 Y₂${sub(j1)} （其余列全灰，偏导恒为 0）`;
        descText = `从 W${sub(i1)}${sub(j1)} 向右连线：所有样本在算第 ${j1} 列输出时都用到了 W${sub(i1)}${sub(j1)}，因此 Y 的第 ${j1} 列整列点亮；其余列完全没用到它，偏导数为 0。`;
      } else if (id === 's7_line_w_x') {
        cellSpec[`W:${i}:${j}`] = { style: COL_FOCUS, timing: 'already', ring: true, top: `W${sub(i1)}${sub(j1)}`, bot: fmt(W[i][j]) };
        for (let r = 0; r < T; r++) {
          cellSpec[`Y:${r}:${j}`] = { style: PALETTE[r], timing: 'already', ring: false, top: `Y${sub(r + 1)}${sub(j1)}`, bot: `×X${sub(r + 1)}${sub(i1)}` };
          lines.push({ from: ['W', i, j], to: ['Y', r, j], colorHex: PALETTE[r].hex, state: 'existing', bend: r === 0 ? -22 : 22 });
          cellSpec[`X:${r}:${i}`] = { style: PALETTE[r], timing: 'arrive', ring: false, top: `X${sub(r + 1)}${sub(i1)}`, bot: fmt(X[r][i]) };
          lines.push({ from: ['W', i, j], to: ['X', r, i], colorHex: PALETTE[r].hex, state: 'grow', bend: r === 0 ? 20 : -20 });
        }
        eqText = `∂Y₁${sub(j1)}/∂W${sub(i1)}${sub(j1)} = X₁${sub(i1)} = ${fmt(X[0][i])} ， ∂Y₂${sub(j1)}/∂W${sub(i1)}${sub(j1)} = X₂${sub(i1)} = ${fmt(X[1][i])}`;
        descText = `保留右侧连线，再从 W${sub(i1)}${sub(j1)} 向左连到 X 的第 ${i1} 列：样本 1（蓝线）里与 W${sub(i1)}${sub(j1)} 相乘的是 X₁${sub(i1)}，样本 2（橙线）里与它相乘的是 X₂${sub(i1)}。`;
      } else if (id === 's8_bwd_w') {
        hideOps = true;
        titles = { X: `前向保存的 X (${T}×${Din})`, W: `权重梯度 ∇_W L (${Din}×${Dout})`, Y: `上游梯度 G_Y (${T}×${Dout})` };
        for (let r = 0; r < T; r++) for (let c = 0; c < Dout; c++) {
          cellSpec[`Y:${r}:${c}`].top = `G${sub(r + 1)}${sub(c + 1)}`;
          cellSpec[`Y:${r}:${c}`].bot = fmt(GY[r][c]);
        }
        for (let r = 0; r < Din; r++) for (let c = 0; c < Dout; c++) {
          cellSpec[`W:${r}:${c}`].top = `(∇W)${sub(r + 1)}${sub(c + 1)}`;
          cellSpec[`W:${r}:${c}`].bot = fmt(GW[r][c]);
        }
        cellSpec[`W:${i}:${j}`] = { style: COL_GRAD, timing: 'merge', prevStyle: COL_FOCUS, ring: true, top: `(∇W)${sub(i1)}${sub(j1)}`, bot: fmt(GW[i][j]) };
        for (let r = 0; r < T; r++) {
          cellSpec[`Y:${r}:${j}`] = { style: PALETTE[r], timing: 'already', ring: false, top: `G${sub(r + 1)}${sub(j1)}`, bot: fmt(GY[r][j]) };
          cellSpec[`X:${r}:${i}`] = { style: PALETTE[r], timing: 'already', ring: false, top: `X${sub(r + 1)}${sub(i1)}`, bot: fmt(X[r][i]) };
          // Pulses flow from G_Y and X into W_{i,j}!
          lines.push({ from: ['Y', r, j], to: ['W', i, j], colorHex: PALETTE[r].hex, state: 'pulse_bwd', bend: r === 0 ? 22 : -22 });
          lines.push({ from: ['X', r, i], to: ['W', i, j], colorHex: PALETTE[r].hex, state: 'pulse_bwd', bend: r === 0 ? -20 : 20 });
        }
        const sym = Array.from({ length: T }, (_, r) => `X${sub(r + 1)}${sub(i1)}·G${sub(r + 1)}${sub(j1)}`).join(' + ');
        const num = Array.from({ length: T }, (_, r) => `${paren(X[r][i])}·${paren(GY[r][j])}`).join(' + ');
        eqText = `(∇_W L)${sub(i1)}${sub(j1)} = ${sym} = ${num} = ${fmt(GW[i][j])}  （即 Xᵀ 第 ${i1} 行 · G_Y 第 ${j1} 列）`;
        descText = `反向求导：右侧换为上游梯度 G_Y，中间为权重梯度矩阵 ∇_W L = Xᵀ G_Y。蓝、橙两条支路各自把 Gₜ${sub(j1)} 与乘数 Xₜ${sub(i1)} 相乘并汇合进 (∇W)${sub(i1)}${sub(j1)} 相加，把 X 第 ${i1} 列转置成行即写成 (Xᵀ G_Y)${sub(i1)}${sub(j1)}。`;
      } else if (id === 's9_lit_x') {
        resetFromPrevAct = prevStep === 7;
        cellSpec[`X:${t}:${i}`] = { style: COL_FOCUS, timing: resetFromPrevAct ? 'reset_then_self' : 'self', ring: true, top: `X${sub(t1)}${sub(i1)}`, bot: fmt(X[t][i]) };
        eqText = `锁定单个输入格 X${sub(t1)}${sub(i1)} = ${fmt(X[t][i])} ，追查它在前向结构里参与计算 Y 的哪些格子`;
        descText = `最后用同样办法求传给前一层的输入梯度：全图褪回灰色，在左侧 X 中单独点亮 X${sub(t1)}${sub(i1)}（点击 X 中任意格可切换）。`;
      } else if (id === 's10_line_x_y') {
        cellSpec[`X:${t}:${i}`] = { style: COL_FOCUS, timing: 'already', ring: true, top: `X${sub(t1)}${sub(i1)}`, bot: fmt(X[t][i]) };
        for (let q = 0; q < Dout; q++) {
          cellSpec[`Y:${t}:${q}`] = { style: PALETTE[q], timing: 'arrive', ring: false, top: `Y${sub(t1)}${sub(q + 1)}`, bot: fmt(Y[t][q]) };
          lines.push({ from: ['X', t, i], to: ['Y', t, q], colorHex: PALETTE[q].hex, state: 'grow', archOverW: true, archIdx: q, dim: W[i][q] === 0 });
        }
        eqText = `与 X${sub(t1)}${sub(i1)} 同行相连的候选输出为第 ${t1} 行：Y${sub(t1)}₁～Y${sub(t1)}₄ （其他样本行偏导恒为 0）`;
        descText = `从 X${sub(t1)}${sub(i1)} 连线到 Y：线性层在不同样本行之间互不掺杂，X${sub(t1)}${sub(i1)} 只进入同一行（第 ${t1} 行）的 ${Dout} 个输出求和式（若某列配对权重为 0，对应支路实际偏导也为 0）。`;
      } else if (id === 's11_line_x_w') {
        cellSpec[`X:${t}:${i}`] = { style: COL_FOCUS, timing: 'already', ring: true, top: `X${sub(t1)}${sub(i1)}`, bot: fmt(X[t][i]) };
        for (let q = 0; q < Dout; q++) {
          const isZero = W[i][q] === 0;
          cellSpec[`Y:${t}:${q}`] = { style: PALETTE[q], timing: 'already', ring: false, top: `Y${sub(t1)}${sub(q + 1)}`, bot: `×W${sub(i1)}${sub(q + 1)}` };
          lines.push({ from: ['X', t, i], to: ['Y', t, q], colorHex: PALETTE[q].hex, state: 'existing', archOverW: true, archIdx: q, dim: isZero });
          cellSpec[`W:${i}:${q}`] = { style: PALETTE[q], timing: 'arrive', ring: false, top: `W${sub(i1)}${sub(q + 1)}`, bot: fmt(W[i][q]) };
          lines.push({ from: ['Y', t, q], to: ['W', i, q], colorHex: PALETTE[q].hex, state: 'grow', bend: (q - 1.5) * 14, dim: isZero });
        }
        eqText = W[i].map((v, q) => `∂Y${sub(t1)}${sub(q + 1)}/∂X${sub(t1)}${sub(i1)}=W${sub(i1)}${sub(q + 1)}=${fmt(v)}`).join(' ， ');
        descText = `保留上一拍连线，再把这 4 个候选输出格连到中间 W 的第 ${i1} 行（W${sub(i1)}₁～W${sub(i1)}₄）并点亮：它们是 X${sub(t1)}${sub(i1)} 通往各列输出的乘数权重（权重为 0 的支路以浅线标示，梯度贡献为 0）。`;
      } else {
        hideOps = true;
        titles = { X: `输入梯度 ∇_X L (${T}×${Din})`, W: `权重 W (${Din}×${Dout})`, Y: `上游梯度 G_Y (${T}×${Dout})` };
        for (let r = 0; r < T; r++) for (let c = 0; c < Dout; c++) {
          cellSpec[`Y:${r}:${c}`].top = `G${sub(r + 1)}${sub(c + 1)}`;
          cellSpec[`Y:${r}:${c}`].bot = fmt(GY[r][c]);
        }
        for (let r = 0; r < T; r++) for (let c = 0; c < Din; c++) {
          cellSpec[`X:${r}:${c}`].top = `(∇X)${sub(r + 1)}${sub(c + 1)}`;
          cellSpec[`X:${r}:${c}`].bot = fmt(GX[r][c]);
        }
        cellSpec[`X:${t}:${i}`] = { style: COL_GRAD, timing: 'merge', prevStyle: COL_FOCUS, ring: true, top: `(∇X)${sub(t1)}${sub(i1)}`, bot: fmt(GX[t][i]) };
        for (let q = 0; q < Dout; q++) {
          const isZero = W[i][q] === 0;
          cellSpec[`Y:${t}:${q}`] = { style: PALETTE[q], timing: 'already', ring: false, top: `G${sub(t1)}${sub(q + 1)}`, bot: fmt(GY[t][q]) };
          cellSpec[`W:${i}:${q}`] = { style: PALETTE[q], timing: 'already', ring: false, top: `W${sub(i1)}${sub(q + 1)}`, bot: fmt(W[i][q]) };
          lines.push({ from: ['Y', t, q], to: ['W', i, q], colorHex: PALETTE[q].hex, state: 'pulse_bwd', bend: (q - 1.5) * 14, dim: isZero });
          lines.push({ from: ['W', i, q], to: ['X', t, i], colorHex: PALETTE[q].hex, state: 'pulse_bwd', bend: (q - 1.5) * 16, dim: isZero });
        }
        const num = Array.from({ length: Dout }, (_, q) => `${paren(GY[t][q])}·${paren(W[i][q])}`).join(' + ');
        eqText = `(∇_X L)${sub(t1)}${sub(i1)} = ${num} = ${fmt(GX[t][i])}  （即 G_Y 第 ${t1} 行 · Wᵀ 第 ${i1} 列）`;
        descText = `反向求导：左侧显示完整输入梯度矩阵 ∇_X L = G_Y Wᵀ。G_Y 第 ${t1} 行的 4 个梯度分别乘上 W 第 ${i1} 行对应权重，沿各支路反向汇合进 (∇X)${sub(t1)}${sub(i1)} 相加，把 W 第 ${i1} 行转置成列即写成 (G_Y Wᵀ)${sub(t1)}${sub(i1)}。`;
      }

      return { cellSpec, lines, titles, eqText, descText, hideOps };
    }

    let lastHitBoxes = [];
    let specCache = null;
    let prevSpecCache = null;

    function syncUI() {
      specCache = buildBeatSpec(cur);
      badge.textContent = `第 ${cur + 1} / ${steps.length} 步`;
      eqBar.textContent = specCache.eqText;
      text.textContent = specCache.descText;
      counter.textContent = `${cur + 1} / ${steps.length}`;
      prevBtn.disabled = cur === 0;
      nextBtn.disabled = cur === steps.length - 1;
      const pct = Math.round(prog * 100);
      scrubInput.value = String(pct);
      scrubVal.textContent = `${pct}%`;
    }

    function goToStep(nextIdx) {
      prevStep = cur;
      prevSpecCache = buildBeatSpec(prevStep);
      cur = clamp(nextIdx, 0, steps.length - 1);
      if (reduce) {
        transAnim = null;
        prog = 1;
        syncUI();
        drawFrame(performance.now());
        return;
      }
      prog = 0;
      syncUI();
      transAnim = { t0: performance.now(), dur: 980 / speeds[speedIdx] };
      kickLoop();
    }

    function drawFrame(now) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = canvas.clientWidth || 640;
      const ch = canvas.clientHeight || 356;
      if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
        canvas.width = Math.round(cw * dpr);
        canvas.height = Math.round(ch * dpr);
      }

      if (transAnim) {
        const u = clamp((now - transAnim.t0) / transAnim.dur, 0, 1);
        prog = u;
        const pct = Math.round(prog * 100);
        scrubInput.value = String(pct);
        scrubVal.textContent = `${pct}%`;
        if (u >= 1) transAnim = null;
      }

      if (!specCache) specCache = buildBeatSpec(cur);
      const layout = computeFixedLayout(cw, ch);
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cw, ch);

      // Subtle background grid
      ctx.save();
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.045)';
      ctx.lineWidth = 1;
      for (let gx = 32; gx < cw; gx += 36) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, ch); ctx.stroke(); }
      for (let gy = 32; gy < ch; gy += 36) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(cw, gy); ctx.stroke(); }
      ctx.restore();

      // Draw fixed matrix brackets & headers
      [['X', layout.X], ['W', layout.W], ['Y', layout.Y]].forEach(([name, box]) => {
        const arm = 7;
        ctx.save();
        ctx.fillStyle = 'rgba(15, 23, 42, 0.5)';
        roundRectPath(ctx, box.bx0, box.by0, box.bx1 - box.bx0, box.by1 - box.by0, 6);
        ctx.fill();

        ctx.strokeStyle = 'rgba(148, 163, 184, 0.58)';
        ctx.lineWidth = 1.7;
        ctx.beginPath();
        ctx.moveTo(box.bx0 + arm, box.by0); ctx.lineTo(box.bx0, box.by0); ctx.lineTo(box.bx0, box.by1); ctx.lineTo(box.bx0 + arm, box.by1);
        ctx.moveTo(box.bx1 - arm, box.by0); ctx.lineTo(box.bx1, box.by0); ctx.lineTo(box.bx1, box.by1); ctx.lineTo(box.bx1 - arm, box.by1);
        ctx.stroke();

        ctx.font = '600 12px ui-monospace, SFMono-Regular, Menlo, "PingFang SC", sans-serif';
        ctx.fillStyle = '#cbd5e1';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(specCache.titles[name], box.cx, box.by0 - 6);
        ctx.restore();
      });

      // Draw operators between fixed matrices only on forward/trace steps (hide on backward steps 8 & 12!)
      if (!specCache.hideOps) {
        layout.ops.forEach((op) => {
          ctx.save();
          ctx.font = '700 17px ui-monospace, SFMono-Regular, Menlo, sans-serif';
          ctx.fillStyle = 'rgba(148, 163, 184, 0.65)';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(op.text, op.x, op.y);
          ctx.restore();
        });
      }

      // Helper to look up cell geometry
      const getGeom = (m, r, c) => layout[m].cells[r][c];
      const computeCurveGeom = (ln) => {
        const g0 = getGeom(ln.from[0], ln.from[1], ln.from[2]);
        const g1 = getGeom(ln.to[0], ln.to[1], ln.to[2]);
        const p0 = [g0.x, g0.y];
        const p1 = [g1.x, g1.y];
        let pc;
        if (ln.archOverW && !layout.compact) {
          const topClearY = Math.min(layout.X.by0, layout.W.by0, layout.Y.by0) - 32 - (ln.archIdx || 0) * 6;
          pc = [(p0[0] + p1[0]) / 2, Math.max(16, topClearY)];
        } else {
          const dx = p1[0] - p0[0], dy = p1[1] - p0[1];
          const dist = Math.hypot(dx, dy) || 1;
          pc = [(p0[0] + p1[0]) / 2 + (-dy / dist) * (ln.bend || 0), (p0[1] + p1[1]) / 2 + (dx / dist) * (ln.bend || 0)];
        }
        const t0 = findRectExitT(p0, pc, p1, g0, false);
        const t1 = findRectExitT(p0, pc, p1, g1, true);
        return { p0, pc, p1, t0, t1 };
      };

      // 1) Draw connection curve bodies BEFORE opaque cells so intermediate cells & text are never crossed!
      const pendingHeads = [];
      const pendingPulses = [];
      const phaseBase = (now * 0.00065 * speeds[speedIdx]) % 1;

      if ((cur === 0 || cur === 4 || cur === 8) && prevSpecCache && prog < 0.36) {
        const fadeA = 1 - easeInOut(smoothstep(0.0, 0.36, prog));
        prevSpecCache.lines.forEach((ln) => {
          const cg = computeCurveGeom(ln);
          const mul = ln.dim ? 0.42 : 1;
          const head = drawSubQuadCurve(ctx, cg.p0, cg.pc, cg.p1, cg.t0, cg.t1, 1, ln.colorHex, 2.0, 0.78 * fadeA * mul);
          if (head) pendingHeads.push({ ...head, color: ln.colorHex, alpha: 0.78 * fadeA * mul });
        });
      }

      specCache.lines.forEach((ln, idx) => {
        const cg = computeCurveGeom(ln);
        const mul = ln.dim ? 0.42 : 1;
        if (ln.state === 'existing') {
          const head = drawSubQuadCurve(ctx, cg.p0, cg.pc, cg.p1, cg.t0, cg.t1, 1, ln.colorHex, 2.0, 0.78 * mul);
          if (head) pendingHeads.push({ ...head, color: ln.colorHex, alpha: 0.78 * mul });
        } else if (ln.state === 'grow') {
          const lineP = easeInOut(smoothstep(0.02, 0.68, prog));
          const head = drawSubQuadCurve(ctx, cg.p0, cg.pc, cg.p1, cg.t0, cg.t1, lineP, ln.colorHex, 2.3, 0.94 * mul);
          if (head) pendingHeads.push({ ...head, color: ln.colorHex, alpha: 0.94 * mul });
        } else if (ln.state === 'pulse_bwd') {
          const head = drawSubQuadCurve(ctx, cg.p0, cg.pc, cg.p1, cg.t0, cg.t1, 1, ln.colorHex, 2.2, 0.86 * mul);
          if (head) pendingHeads.push({ ...head, color: ln.colorHex, alpha: 0.86 * mul });
          if (!ln.dim) {
            const uWave = prog < 0.98
              ? clamp(prog / 0.76, 0, 1)
              : (reduce ? 0.5 : (phaseBase + idx * 0.19) % 1);
            if (!reduce || prog < 0.98) {
              const tPulse = lerp(cg.t0, cg.t1, uWave);
              const [px, py] = evalQuad(cg.p0, cg.pc, cg.p1, tPulse);
              pendingPulses.push({ px, py, hex: ln.colorHex, alpha: Math.sin(Math.PI * clamp(uWave, 0.05, 0.95)) });
            }
          }
        }
      });

      // 2) Draw opaque matrix cells & crisp cell text
      lastHitBoxes = [];
      let activeRing = null;

      const drawMatrixCells = (mName, rows, cols) => {
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const key = `${mName}:${r}:${c}`;
            const g = getGeom(mName, r, c);
            const sp = specCache.cellSpec[key];
            lastHitBoxes.push({ key, mName, r, c, x: g.x - g.w / 2, y: g.y - g.h / 2, w: g.w, h: g.h });

            let lit = 0;
            let fromCol = COL_GRAY;
            let toCol = sp.style;
            const prevSp = prevSpecCache && prevSpecCache.cellSpec[key];
            const prevWasLit = prevSp && prevSp.timing !== 'off';
            const fadingToGray = sp.timing === 'off' && prevWasLit && (cur === 0 || cur === 4 || cur === 8);

            if (fadingToGray) {
              fromCol = prevSp.style;
              toCol = COL_GRAY;
              lit = easeInOut(smoothstep(0.0, 0.36, prog));
            } else if (sp.timing === 'already') {
              lit = 1;
            } else if (sp.timing === 'self') {
              lit = easeInOut(smoothstep(0.05, 0.8, prog));
            } else if (sp.timing === 'reset_then_self') {
              lit = easeInOut(smoothstep(0.38, 0.96, prog));
            } else if (sp.timing === 'arrive') {
              // Key continuity rule: target cell stays gray until the growing line reaches it!
              lit = easeInOut(smoothstep(0.54, 0.98, prog));
            } else if (sp.timing === 'merge') {
              fromCol = sp.prevStyle || COL_FOCUS;
              lit = easeInOut(smoothstep(0.52, 0.96, prog));
            }

            // Use higher minimum opacity for gray cells so background lines never muddy cell labels
            const baseGrayFill = [20, 28, 44, 0.92];
            const effFromFill = fromCol === COL_GRAY ? baseGrayFill : fromCol.fill;
            const effToFill = toCol === COL_GRAY ? baseGrayFill : toCol.fill;
            const fill = lerpArr(effFromFill, effToFill, lit);
            const stroke = lerpArr(fromCol.stroke, toCol.stroke, lit);
            const isHover = hoverKey === key;

            ctx.save();
            roundRectPath(ctx, g.x - g.w / 2, g.y - g.h / 2, g.w, g.h, 5);
            ctx.fillStyle = rgba(fill);
            ctx.fill();
            ctx.lineWidth = isHover ? 2.2 : ((!fadingToGray && lit > 0.5) ? 1.8 : 1.3);
            ctx.strokeStyle = isHover ? '#93c5fd' : rgba(stroke);
            ctx.stroke();

            const compactCell = g.w < 42;
            const showLitText = fadingToGray ? (lit < 0.5) : (lit > 0.45);
            const txtStyle = fadingToGray ? (showLitText ? fromCol : toCol) : (showLitText ? toCol : fromCol);
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.font = `600 ${compactCell ? 9.5 : 11}px ui-monospace, SFMono-Regular, Menlo, sans-serif`;
            ctx.fillStyle = txtStyle.top;
            ctx.fillText(sp.top, g.x, g.y - g.h * 0.19);

            ctx.font = `500 ${compactCell ? 9 : 10.5}px ui-monospace, SFMono-Regular, Menlo, "PingFang SC", sans-serif`;
            ctx.fillStyle = txtStyle.bot;
            ctx.fillText(sp.bot, g.x, g.y + g.h * 0.21);
            ctx.restore();

            if (sp.ring) {
              const ringAlpha = sp.timing === 'already' || sp.timing === 'merge' ? 1 : lit;
              activeRing = { x: g.x, y: g.y, w: g.w, h: g.h, alpha: ringAlpha, hex: lit > 0.5 ? toCol.hex : '#facc15' };
            }
          }
        }
      };

      drawMatrixCells('X', T, Din);
      drawMatrixCells('W', Din, Dout);
      drawMatrixCells('Y', T, Dout);

      // 3) Draw focus glow ring, outer-border arrowheads & traveling pulses
      if (activeRing && activeRing.alpha > 0.03) {
        ctx.save();
        ctx.globalAlpha = activeRing.alpha;
        ctx.strokeStyle = '#ffffff';
        ctx.shadowColor = activeRing.hex;
        ctx.shadowBlur = 10;
        ctx.lineWidth = 2.3;
        roundRectPath(ctx, activeRing.x - activeRing.w / 2 - 2.5, activeRing.y - activeRing.h / 2 - 2.5, activeRing.w + 5, activeRing.h + 5, 6.5);
        ctx.stroke();
        ctx.restore();
      }
      pendingHeads.forEach((h) => drawCurveArrowHead(ctx, h.tip, h.tan, h.color, h.alpha));
      pendingPulses.forEach((pl) => drawPulse(ctx, pl.px, pl.py, pl.hex, pl.alpha));
    }

    // RAF loop (runs during transitions or pulse steps 8 & 12)
    let rafId = null;
    const needsAmbientLoop = () => {
      if (reduce) return false;
      const id = steps[cur].id;
      return id === 's8_bwd_w' || id === 's12_bwd_x';
    };
    function loop(now) {
      if (!visible) { rafId = null; return; }
      drawFrame(now);
      if (transAnim || needsAmbientLoop()) {
        rafId = requestAnimationFrame(loop);
      } else {
        rafId = null;
      }
    }
    function kickLoop() {
      if (rafId == null && visible) rafId = requestAnimationFrame(loop);
    }

    if (typeof IntersectionObserver !== 'undefined') {
      const io = new IntersectionObserver((entries) => {
        visible = entries.some((e) => e.isIntersecting);
        if (visible) { drawFrame(performance.now()); kickLoop(); }
      }, { threshold: 0.05 });
      io.observe(viewport);
    }

    function hitCell(ev) {
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      for (let k = lastHitBoxes.length - 1; k >= 0; k--) {
        const b = lastHitBoxes[k];
        if (mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h) return b;
      }
      return null;
    }

    canvas.addEventListener('pointermove', (ev) => {
      const hit = hitCell(ev);
      const nk = hit ? hit.key : '';
      if (nk !== hoverKey) {
        hoverKey = nk;
        canvas.style.cursor = nk ? 'pointer' : 'default';
        drawFrame(performance.now());
      }
    });
    canvas.addEventListener('pointerleave', () => {
      hoverKey = '';
      canvas.style.cursor = 'default';
      drawFrame(performance.now());
    });
    canvas.addEventListener('click', (ev) => {
      const hit = hitCell(ev);
      if (!hit) return;
      stopAuto();
      if (hit.mName === 'X') { sel.t = hit.r; sel.i = hit.c; }
      else if (hit.mName === 'W') { sel.i = hit.r; sel.j = hit.c; }
      else if (hit.mName === 'Y') { sel.t = hit.r; sel.j = hit.c; }
      // If currently on step 1 (all gray), advance to step 2 / 5 / 9 matching what user clicked!
      if (cur === 0) {
        if (hit.mName === 'Y') { goToStep(1); return; }
        if (hit.mName === 'W') { goToStep(4); return; }
        if (hit.mName === 'X') { goToStep(8); return; }
      }
      syncUI();
      drawFrame(performance.now());
      kickLoop();
    });

    scrubInput.addEventListener('input', () => {
      stopAuto();
      transAnim = null;
      prog = clamp(Number(scrubInput.value) / 100, 0, 1);
      scrubVal.textContent = `${Math.round(prog * 100)}%`;
      drawFrame(performance.now());
    });

    const autoInterval = () => 2200 / speeds[speedIdx];
    function stopAuto() {
      if (autoTimer) { clearInterval(autoTimer); autoTimer = null; }
      playBtn.textContent = '自动播放';
      playBtn.setAttribute('aria-pressed', 'false');
    }

    prevBtn.addEventListener('click', () => {
      stopAuto();
      if (cur > 0) goToStep(cur - 1);
    });
    nextBtn.addEventListener('click', () => {
      stopAuto();
      if (cur < steps.length - 1) goToStep(cur + 1);
    });
    resetBtn.addEventListener('click', () => {
      stopAuto();
      sel = { t: def.t, i: def.i, j: def.j };
      goToStep(0);
    });
    playBtn.addEventListener('click', () => {
      if (autoTimer) { stopAuto(); return; }
      if (cur >= steps.length - 1) goToStep(0);
      else if (cur === 0) goToStep(1);
      playBtn.textContent = '暂停';
      playBtn.setAttribute('aria-pressed', 'true');
      autoTimer = setInterval(() => {
        if (cur >= steps.length - 1) { stopAuto(); return; }
        goToStep(cur + 1);
      }, autoInterval());
    });
    speedBtn.addEventListener('click', () => {
      speedIdx = (speedIdx + 1) % speeds.length;
      const v = speeds[speedIdx];
      speedBtn.textContent = `速度 ${v}×`;
      speedBtn.setAttribute('aria-label', `切换自动播放速度，当前 ${v}×`);
      if (autoTimer) {
        clearInterval(autoTimer);
        autoTimer = setInterval(() => {
          if (cur >= steps.length - 1) { stopAuto(); return; }
          goToStep(cur + 1);
        }, autoInterval());
      }
    });

    window.addEventListener('resize', () => drawFrame(performance.now()));

    syncUI();
    drawFrame(performance.now());
  }

  const run = () => document.querySelectorAll('.mgd-demo').forEach(init);
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', run);
  else run();
})();
