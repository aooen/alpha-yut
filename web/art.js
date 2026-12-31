// Vector illustrations are drawn locally. The landscape seed is unrelated to the game.
const icons = {
  help: '<circle cx="12" cy="12" r="9"/><path d="M9.3 9a2.8 2.8 0 1 1 4.2 2.5Q12 12.3 12 14M12 17h.01"/>',
  reset: '<path d="M3 10a9 9 0 1 1 2 8M3 4v6h6"/>',
  on: '<path d="M4 9h3l5-5v16l-5-5H4zM16 8a6 6 0 0 1 0 8M19 5a10 10 0 0 1 0 14"/>',
  off: '<path d="M4 9h3l5-5v16l-5-5H4zM16 10l5 5m-5 0 5-5"/>',
  close: '<path d="M6 6l12 12M6 18 18 6"/>',
  history: '<path d="M3 10a9 9 0 1 1 2 8M3 4v6h6m3-4v6l4 2"/>',
  right: '<path d="M9 6l6 6-6 6"/>',
  arrow: '<path d="M4 12h16m-6-6 6 6-6 6"/>',
  fast: '<path d="M4 5l8 7-8 7zm9 0 8 7-8 7z"/>',
  light: '<path d="M9 17c0-4-4-4-4-9a7 7 0 0 1 14 0c0 5-4 5-4 9zm1 4h4"/>',
  check: '<path d="M5 12l5 5 9-10"/>',
  throw:
    '<g transform="rotate(19 12 12)" stroke-width="3.4"><path d="M3 6v14M9 4v16M15 4v16M21 6v14"/></g>',
  globe:
    '<circle cx="12" cy="12" r="9.4"/><ellipse cx="12" cy="12" rx="4" ry="9.4"/><path d="M3 12h18"/>',
  github:
    '<path stroke="none" fill="currentColor" d="M12 1a11 11 0 0 0-3.5 21.4c.6.1.8-.2.8-.5v-2c-3 .6-3.7-1.3-3.7-1.3-.5-1.2-1.2-1.6-1.2-1.6-1-.7.1-.7.1-.7 1.1.1 1.7 1.2 1.7 1.2 1 1.7 2.5 1.2 3.1.9.1-.7.4-1.2.7-1.4-2.4-.3-5-1.2-5-5.5 0-1.2.4-2.2 1.1-3-.1-.3-.5-1.4.1-2.9 0 0 .9-.3 3.1 1.2a11 11 0 0 1 5.6 0C17 5.3 18 5.6 18 5.6c.6 1.5.2 2.6.1 2.9.7.8 1.1 1.8 1.1 3 0 4.3-2.6 5.2-5 5.5.4.3.8 1 .8 2v2.9c0 .3.2.6.8.5A11 11 0 0 0 12 1Z"/>',
};
const icon = (name) =>
  `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name]}</svg>`;
const repeat = (n, fn) => Array.from({length: n}, (_, i) => fn(i)).join('');
const cloud = `<path d="M0 30h44c13 0 13-15 3-15s-8 10-1 10h46c20 0 19-20 7-20-9 0-11 12-2 12h13c12 0 13 13 2 13H83c-10 0-10 10 0 10h71M18 23h15a14 14 0 0 1 21-12c7-20 36-21 41-4M53 18h18c11 0 11-12 2-12-7 0-8 7-2 7M39 37h32m-9 9h64"/>`;
const birds = `<path d="M0 12Q9 9 16 18Q18 6 33 5Q21 10 16 22Q11 15 0 12M36 30Q44 28 50 35Q53 26 63 26Q54 30 50 38Q45 32 36 30M57 3Q64 2 67 7Q70 0 78 0L68 10Z"/>`;

function landscape() {
  let seed = 2025;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  function hills(length, height, count) {
    return repeat(count, (layer) => {
      let y = 0;
      let d = 'M0 ' + height;
      for (let i = 0; i <= length; i += 2) {
        y = y * 0.905 + (random() - 0.5) * height * 0.042;
        const x = i / length;
        const h =
          0.57 +
          0.16 * Math.sin(14 * x + layer * 4) +
          0.09 * Math.cos(30 * x + layer * 1.9) +
          0.04 * Math.sin(59 * x) +
          0.025 * Math.cos(95 * x);
        const fade = 0.18 + 0.82 * Math.pow(Math.abs(x * 2 - 1), 1.65);
        const pos = height - (h * height + y) * fade * (1 - layer / count);
        d += 'L' + i + ' ' + pos.toFixed(1);
      }
      return `<path fill="${['#90a093', '#698678', '#3a665b', '#2b554a'][layer]}" opacity="${0.14 + 0.022 * layer}" d="${d}V${height}H0Z"/>`;
    });
  }
  function pine(x, y, size) {
    const crown = repeat(8, (i) => {
      const r = 17 + i * 10;
      const sign = i % 2 === 0 ? 1 : -1;
      const h = i * 14;
      const w = r * sign * 0.85;
      const needles = repeat(42, (j) => {
        const t = (random() - 0.5) * r;
        const a = (t / r) * 2 + (random() - 0.5) * 1.6;
        const l = (random() + 0.5) * 12;
        const b = (Math.abs(t) / r) * 16 + random() * 6;
        return `M${Math.round(t)} ${Math.round(b)}l${Math.round(l * Math.sin(a))} ${Math.round(-l * Math.cos(a))}`;
      });
      return `<path d="M0 ${h + 10}q${w / 2} 5 ${w} -17q${-w / 2} 17 ${-w} 10Z"/><g transform="translate(${w} ${h - 13})"><ellipse rx="${r * 0.44}" ry="8" cy="4"/><path stroke="currentColor" stroke-width="2" d="${needles}"/></g>`;
    });
    return `<g transform="translate(${x} ${y}) scale(${size})" fill="currentColor"><path d="M-8 160L0 0 7 160Z"/>${crown}</g>`;
  }
  document.querySelector('.backdrop').innerHTML =
    `<svg viewBox="0 0 1500 620" preserveAspectRatio="none" width="100%" height="100%">
    <g fill="none" stroke="#bda978" stroke-width="1.6" opacity=".44"><g transform="translate(-80 92) scale(1.8)">${cloud}</g><g transform="translate(1520 26) scale(-1.65 1.65)">${cloud}</g></g>
    <g transform="translate(1275 165)" fill="#4d6659" opacity=".55">${birds}</g>
    ${hills(1500, 620, 4)}
    <g color="#234a40" opacity=".22">${pine(14, 437, 1.3)}${pine(112, 539, 0.67)}${pine(1476, 473, 1.1)}${pine(1380, 556, 0.6)}</g>
  </svg>`;
  return hills(580, 230, 3);
}

// The outer lane starts just above EXIT. Reserve and finish share its animation origin.
const xy = [[540, 540]];
for (let i = 1; i <= 20; i++) {
  xy.push([
    i <= 5 ? 540 : i <= 10 ? 540 - 96 * (i - 5) : i <= 15 ? 60 : 60 + 96 * (i - 15),
    i <= 5 ? 540 - i * 96 : i <= 10 ? 60 : i <= 15 ? 60 + 96 * (i - 10) : 540,
  ]);
}
xy.push(
  [460, 140],
  [380, 220],
  [300, 300],
  [220, 380],
  [140, 460],
  [140, 140],
  [220, 220],
  [380, 380],
  [460, 460],
  [540, 540],
);
const pointStyle = (id) => `left:${xy[id][0] / 6}%;top:${xy[id][1] / 6}%`;
const gradient = (id, colors, dir = '') =>
  `<linearGradient id="${id}" ${dir}>${colors.map((c, i) => `<stop offset="${i / (colors.length - 1)}" stop-color="${c}"/>`).join('')}</linearGradient>`;
const turn = (n, shape) => repeat(n, (i) => `<g transform="rotate(${(360 * i) / n})">${shape}</g>`);

function boardArt() {
  const hills = landscape();
  const corner = `<path d="M23 65V43h10V33h10V23h22M23 33V23h10v10h-10" fill="none" stroke="#a88049" stroke-width="1.6"/>`;
  const deco = turn(
    8,
    `<path d="M-7 -18Q-11 -31 0 -41Q11 -31 7 -18L0 -10Z" fill="#d0a261" stroke="#fff0c7" stroke-width="1.4"/>
      <path d="M0 -36Q9 -27 0 -17Q-9 -27 0 -36" fill="#f4d899"/><path d="M0 -32L3 -26 0 -21 -3 -26Z" fill="#965b33"/>`,
  );
  const bloom = turn(
    8,
    `<path d="M0 -3C-20 -20 -8 -32 0 -35C8 -32 20 -20 0 -3" fill="#387469" stroke="#fff3d0" stroke-width="2"/>
       <path d="M0 -10Q-10 -21 0 -29Q10 -21 0 -10" fill="#74a18a"/><path d="M0 -16l-2 -4 2 -5 2 5Z" fill="#fff0bb"/>`,
  );
  const heart = `<circle r="20" fill="#b64e38" stroke="#ffedbd" stroke-width="2"/>${turn(8, '<circle r="2.4" cy="-12.6" fill="#ffe2a5"/>')}<circle r="7" fill="#efd48f" stroke="#802f20"/>`;
  const shells = repeat(29, (i) => {
    const id = i + 1,
      [x, y] = xy[id];
    const large = (id <= 20 && id % 5 === 0) || id === 23;
    let symbol;
    if (id === 23)
      symbol = `<circle r="48" fill="#f4dda4" stroke="#955927" stroke-width="2.3"/>
      <circle r="44" fill="#174d46"/>${deco}<g transform="rotate(22.5)">${bloom}</g>${heart}`;
    else if (id === 20)
      symbol = `<circle r="35" fill="#f9dfb1" stroke="#935324" stroke-width="2"/>
      <circle r="30.7" fill="#b54832" stroke="#973b27" stroke-width="2"/><circle r="26" fill="none" stroke="#f1bd82" stroke-width="1.2"/>
      <text id="exit-label" y="1" font-size="23" dominant-baseline="central" text-anchor="middle" font-weight="800" fill="#fff0cc">출</text>`;
    else if (large)
      symbol = `<circle r="35" fill="#e6bc80" stroke="#895225" stroke-width="2.2"/><circle r="31.5" fill="#fff0ce" stroke="#905a33" stroke-width="1.3"/>
      <circle r="26" fill="#faf0d6" stroke="#c19456" stroke-width="1.5"/>
      <g transform="scale(.62)">${bloom}${heart}</g>`;
    else
      symbol = `<circle cy="1" r="21.7" fill="#855329" opacity=".25"/><circle r="21.5" fill="#b0824a" stroke="#794722" stroke-width="1.6"/>
      <circle cy="1.5" r="18.6" fill="url(#cell)"/><circle r="16.5" fill="none" stroke="#d2ab72" stroke-width=".85"/>`;
    return `<g id="node-${id}" transform="translate(${x} ${y})"><title>${cellName(id)}</title>${symbol}</g>`;
  });
  document.getElementById('map').innerHTML = `<defs>
    ${gradient('cell', ['#e0c293', '#f6dfb9', '#fff1cf'], 'x2="0" y2="1"')}
    ${gradient('wood', ['#744022', '#ab6630', '#995523', '#ba8040', '#805022', '#b06c33', '#75411b'], 'x2=".15" y2="1"')}
    <radialGradient id="boardPaper"><stop stop-color="#fff4d9"/><stop offset=".87" stop-color="#f7e4bc"/><stop offset="1" stop-color="#edd2a4"/></radialGradient>
    <clipPath id="paperClip"><rect x="13" y="13" width="574" height="574" rx="13"/></clipPath>
    <filter id="oak"><feTurbulence type="fractalNoise" baseFrequency=".025 .55" numOctaves="3" stitchTiles="stitch"/></filter>
    <filter id="linen"><feTurbulence type="fractalNoise" baseFrequency=".5" numOctaves="3" stitchTiles="stitch"/></filter>
  </defs>
  <rect x="1" y="1" width="598" height="598" rx="25" fill="url(#wood)" stroke="#633715" stroke-width="2"/>
  <rect x="1" y="1" width="598" height="598" rx="25" opacity=".46" filter="url(#oak)" style="mix-blend-mode:soft-light"/>
  <rect x="4" y="4" width="592" height="592" rx="21" stroke="#e8ae65" stroke-width="2" fill="none"/>
  <rect x="12" y="12" width="576" height="576" rx="14" fill="url(#boardPaper)" stroke="#683711" stroke-width="3"/>
  <g clip-path="url(#paperClip)">
    <g transform="translate(10 360)" opacity=".68">${hills}</g>
    <g fill="none" stroke="#c29654" stroke-width="1.7" opacity=".49">
      <g transform="translate(211 127) scale(.94)">${cloud}</g>
      <g transform="translate(116 307) scale(.70)">${cloud}</g>
      <g transform="translate(494 241) scale(-.8 .8)">${cloud}</g>
    </g>
    <g transform="translate(264 432) scale(.85)" fill="#89633a" opacity=".47">${birds}</g>
    <rect x="15" y="15" width="570" height="570" fill="none" stroke="#9c6028" stroke-opacity=".36" stroke-width="4" rx="10"/>
    <rect x="2" y="2" width="596" height="596" opacity=".28" filter="url(#linen)" style="mix-blend-mode:multiply"/>
  </g>
  <g transform="translate(300 300)">${turn(4, `<g transform="translate(-300 -300)">${corner}</g><path d="M-225 -277H225" stroke="#b78a53" stroke-width="1.3"/>`)}</g>
  <path d="M60 60H540V540H60ZM60 60L540 540M60 540L540 60" fill="none" stroke="#a37039" stroke-width="2.8" stroke-linejoin="round"/>
  <g transform="translate(300 300)" fill="#925828">${turn(4, '<path d="M7 -247L-7 -240L7 -233L4 -240Z"/>')}</g>
  <g id="route"></g>${shells}`;
  document.querySelector('#ornament').innerHTML =
    `<svg viewBox="0 0 400 390" width="100%" height="100%" preserveAspectRatio="none" fill="none" stroke="#edd095" stroke-width="1.4">
    <g transform="translate(-72 122) scale(1.16)">${cloud}</g>
    <g transform="translate(480 182) scale(-1.3 1.3)">${cloud}</g>
    <g transform="translate(-82 265) scale(.8)">${cloud}</g>
    <g transform="translate(437 69) scale(-.65 .65)">${cloud}</g>
  </svg>`;
}

// A carved flower and a four-point knot distinguish the pieces even without color.
const marks = [
  turn(5, '<path d="M0 -1C-10 -9 -4 -14 0 -12C4 -14 10 -9 0 -1" fill="currentColor"/>') +
    '<circle r="3.2" stroke="#b93822" stroke-width="1.9" fill="currentColor"/>',
  turn(4, '<path d="M0 -1L-6 -8 0 -14 6 -8Z" fill="currentColor"/>') +
    '<path d="M-4 0L0 -4 4 0 0 4Z" fill="currentColor" stroke="#154d48" stroke-width="1.9"/>',
];
const piece = (p, n = 1) =>
  `<span class="piece p${p}"><svg viewBox="-20 -20 40 40" aria-hidden="true">${marks[p]}</svg>${n > 1 ? `<b>${n}</b>` : ''}</span>`;

function sticksArt() {
  const edges = `<path d="M-16 -68Q0 -71 16 -68M-16 68Q0 65 16 68" fill="none" stroke="#824818" opacity=".45"/>
    <g stroke-width=".9" fill="none">${repeat(16, (i) => {
      const x = ((i * 17) % 29) - 14;
      return `<path d="M${x} ${-78 + ((i * 27) % 100)}q${(i % 4) - 1.5} 28 0 ${20 + ((i * 17) % 36)}" stroke="${i % 2 ? '#935422' : '#fff1b1'}" opacity=".27"/>`;
    })}</g>`;
  const xmark = `<path d="M-7 -7L7 7M-7 7L7 -7" stroke="#5a2b12" stroke-width="3.6" stroke-linecap="round"/>`;
  const stripe = `<path d="M-16 -62Q0 -66 16 -62M-16 62Q0 58 16 62" stroke="#ad3b21" stroke-width="6" fill="none"/>
      <path d="M-16 -56Q0 -60 16 -56M-16 56Q0 52 16 56" stroke="#ad3b21" stroke-width="1.7" fill="none"/>`;
  document.getElementById('sticks').innerHTML = `<svg viewBox="0 0 340 202" width="100%" height="100%">
    <defs>
    ${gradient('round', ['#9d5524', '#dd9848', '#f3bb69', '#ffdb92', '#f5b95c', '#d38939', '#995522'])}
    ${gradient('flat', ['#c98944', '#ffe29d', '#f9cd82', '#f7c474', '#e5a554'])}
    <g id="curved">
      <rect x="-17" y="-79" width="34" height="161" rx="7" fill="#88471f" stroke="#4a270e"/>
      <rect x="-17" y="-80" width="34" height="157" rx="6" fill="url(#round)" stroke="#a0662c"/>
      <path d="M-15 -77Q0 -83 15 -77" stroke="#ffdda4" stroke-width="2.4" fill="none"/>
      ${edges}${stripe}
      ${repeat(3, (k) => `<g transform="translate(0 ${(k - 1) * 35})">${xmark}</g>`)}
    </g>
    <g id="plane">
      <rect x="-17" y="-80" width="34" height="162" rx="5" fill="#9c5320" stroke="#542f17"/>
      <rect x="-17" y="-80" width="34" height="156" rx="4" fill="url(#flat)" stroke="#ac6f2e"/>
      <rect x="-15" y="-78" width="30" height="152" rx="3" stroke="#ffdf9e" fill="none"/>
      ${edges}<path d="M-5 -74c-4 41 5 82 -3 145M7 -69Q3 7 8 68" fill="none" opacity=".25" stroke="#ad7232"/>
    </g></defs>
    ${repeat(
      4,
      (
        i,
      ) => `<g transform="translate(${[83, 141, 199, 257][i]} ${[106, 96, 96, 106][i]}) rotate(${[-17, -6, 6, 17][i]})">
      <g class="rod"><g class="round"><use href="#curved"/></g><g class="flat"><use href="#plane"/>
      ${i === 0 ? '<path d="M-8 -8L8 8M-8 8L8 -8" stroke="#ad3b21" stroke-width="4" stroke-linecap="round"/>' : ''}</g></g></g>`,
    )}
  </svg>`;
}
