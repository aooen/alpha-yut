const {createGame, square, moves, trace, play, throwResult, loadModel, rankMoves, sampleThrow, rollFor} =
  createEngine();
const $ = (selector) => document.querySelector(selector);
const dialog = $('dialog');
const steps = [-1, 1, 2, 3, 4, 5];
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const gameKey = 'alpha-yut.game.v1';
function get(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}
function save(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* File URLs can disallow storage. */
  }
}
let english = (new URLSearchParams(location.search).get('lang') || get('alpha-yut.lang')) === 'en';
let fast = get('alpha-yut.fast') === '1';
let sound = get('alpha-yut.sound') !== '0';
const t = (ko, en) => (english ? en : ko);
const me = (player) => (player ? t('알파윷', 'Alpha Yut') : t('나', 'You'));
const nameOf = (roll) =>
  (english ? ['Back-Do', 'Do', 'Gae', 'Geol', 'Yut', 'Mo'] : ['빽도', '도', '개', '걸', '윷', '모'])[
    steps.indexOf(roll)
  ];
function cellName(id) {
  if (!id) return t('대기', 'Home');
  if (id === 30) return t('완주', 'Finish');
  if (id < 20) return String(id).padStart(2, '0');
  return [t('출', 'Exit'), 'A1', 'A2', t('방', 'Center'), 'B1', 'B2', 'C1', 'C2', 'D1', 'D2'][id - 20];
}
const keyOf = (move) => move.src + ':' + move.roll;
const count = (side, id) => side.filter((c) => square(c) === id).length;
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const active = () => !phase && !game.turn && game.winner < 0;
const label = (id, text, html) => {
  const el = $(id);
  el.title = text;
  el.setAttribute('aria-label', text);
  el.innerHTML = html;
};

// AI and hints use the shipped EMA in a background thread. If file:// workers
// are disabled by the host, run the same code on the main thread.
let worker,
  net,
  requestId = 0;
const pending = new Map();
function initAI() {
  const raw = Uint8Array.from(atob(modelData), (c) => c.charCodeAt(0));
  net = loadModel(raw);
  let url;
  try {
    const code =
      createEngine.toString() +
      `
      const api=createEngine();
      let net;
      onmessage=({data})=>{
        if(data.model){ net=api.loadModel(data.model); return; }
        postMessage({id:data.id, ranked:api.rankMoves(data.game,net,2,1)});
      };`;
    url = URL.createObjectURL(new Blob([code], {type: 'text/javascript'}));
    worker = new Worker(url);
    worker.onmessage = ({data}) => {
      const entry = pending.get(data.id);
      pending.delete(data.id);
      if (entry) entry.resolve(data.ranked);
    };
    worker.onerror = (e) => {
      e.preventDefault();
      worker?.terminate();
      worker = null;
      for (const {state, resolve} of pending.values()) resolve(rankMoves(state, net, 2, 1));
      pending.clear();
    };
    worker.postMessage({model: raw.buffer}, [raw.buffer]);
  } catch {
    worker = null;
  } finally {
    if (url) URL.revokeObjectURL(url);
  }
}
function analyze(state) {
  if (!worker) return Promise.resolve(rankMoves(state, net, 2, 1));
  return new Promise((resolve) => {
    const id = ++requestId;
    pending.set(id, {resolve, state});
    worker.postMessage({id, game: state});
  });
}

// Brief resonances of wooden pieces, synthesized after a user gesture.
let audio;
function enableAudio() {
  if (!sound || !window.AudioContext) return;
  try {
    audio ||= new AudioContext();
    if (audio.state === 'suspended') audio.resume().catch(() => {});
  } catch {
    audio = null;
  }
}
function tap(freq = 500, delay = 0) {
  if (!sound || !audio || audio.state !== 'running') return;
  const at = audio.currentTime + delay;
  for (const [mult, level] of [
    [1, 0.115],
    [2.74, 0.035],
    [4.55, 0.013],
  ]) {
    const osc = audio.createOscillator(),
      gain = audio.createGain();
    osc.frequency.setValueAtTime(freq * mult, at);
    osc.frequency.exponentialRampToValueAtTime(freq * mult * 0.8, at + 0.07);
    gain.gain.setValueAtTime(0.001, at);
    gain.gain.exponentialRampToValueAtTime(level, at + 0.002);
    gain.gain.exponentialRampToValueAtTime(0.0001, at + 0.09);
    osc.connect(gain).connect(audio.destination);
    osc.start(at);
    osc.stop(at + 0.1);
  }
}

let game = createGame(),
  events = [],
  first = 0,
  turnNo = 1,
  epoch = 0;
let phase = '',
  chosen,
  hint = null,
  mask = 0,
  moving = null;
let displayedMoves = [];
const last = () => events.at(-1);
// Record only the actual decisions and throws for storage. On restore, replay
// them through the engine instead of trusting saved board positions or text.
function apply(action) {
  const prev = game;
  const entry = {seat: prev.turn, turnNo, action};
  if (Number.isInteger(action) && action >= 0 && action < 16) {
    const roll = rollFor(action);
    game = throwResult(prev, roll);
    entry.roll = roll;
    entry.passed = prev.turn !== game.turn;
  } else {
    const [src, roll] = action;
    entry.move = moves(prev).find((m) => m.src === src && m.roll === roll);
    if (!entry.move) throw new Error('Invalid move');
    game = play(prev, entry.move);
  }
  events.push(entry);
  if (prev.turn !== game.turn) turnNo++;
  hint = null;
  chosen = undefined;
}
function storeGame() {
  save(gameKey, JSON.stringify([first, ...events.map((e) => e.action)]));
}
function restoreGame() {
  try {
    const data = JSON.parse(get(gameKey));
    if (!Array.isArray(data) || !data.length || data.length > 30000) return;
    first = data.shift();
    game = createGame(first);
    for (const action of data) apply(action);
    if (last()?.roll && last().seat === game.turn) mask = last().action;
  } catch {
    game = createGame();
    events = [];
    turnNo = 1;
    first = 0;
  }
}

function controls() {
  document.documentElement.lang = english ? 'en' : 'ko';
  $('h1').textContent = t('알파윷', 'Alpha Yut');
  document.title = t('알파윷 · AI와 윷놀이', 'Alpha Yut · Play Yutnori');
  $('#exit-label').textContent = t('출', 'Exit');
  $('#exit-label').setAttribute('font-size', english ? 18 : 23);
  $('#map').setAttribute('aria-label', t('윷판', 'Yutnori board'));
  for (let i = 1; i <= 29; i++) $('#node-' + i + ' title').textContent = cellName(i);
  label(
    '#help',
    t('놀이 방법', 'How to play'),
    icon('help') + '<span>' + t('놀이 방법', 'How to play') + '</span>',
  );
  label('#language', t('Switch to English', '한국어로 전환'), icon('globe') + t('EN', '한국어'));
  label('#sound', sound ? t('소리 끄기', 'Mute') : t('소리 켜기', 'Unmute'), icon(sound ? 'on' : 'off'));
  label(
    '#reset',
    t('새 게임', 'New game'),
    icon('reset') + '<span>' + t('새 게임', 'New game') + '</span>',
  );
  label(
    '#pace',
    t('빠른 진행', 'Fast play'),
    icon('fast') + '<span>' + t('빠른 진행', 'Fast play') + '</span><i></i>',
  );
  $('#pace').setAttribute('aria-pressed', String(fast));
  label('#close', t('닫기', 'Close'), icon('close'));
  $('footer').innerHTML =
    `<span>${t('자가 대국 ' + net.games.toLocaleString('en-US') + '판으로 학습한 AI', 'AI trained on ' + net.games.toLocaleString('en-US') + ' self-play games')}</span>
    <a href="https://github.com/aooen/alpha-yut" target="_blank" rel="noopener noreferrer">${icon('github')}GitHub</a>`;
}
function scoreView() {
  $('.scores').innerHTML = game.sides
    .map((side, p) => {
      const n = count(side, 30),
        waiting = count(side, 0);
      const current = game.winner < 0 && game.turn === p;
      return `<div class="score p${p} ${current ? 'current' : ''}">
      <div class="who"><strong>${me(p)}</strong>${current ? '<i></i>' : ''}<span>${t('완주', 'Goal')} <b>${n}</b> / 4</span></div>
      <div class="reserve" role="img" aria-label="${t('대기', 'Home')} ${waiting} · ${t('이동 중', 'On board')} ${4 - waiting - n} · ${t('완주', 'Finished')} ${n}">
        ${repeat(4, (i) => (i < waiting ? piece(p) : i >= 4 - n ? `<span class="hole scored">${icon('check')}</span>` : '<span class="hole"></span>'))}
      </div></div>`;
    })
    .join('');
}
function moveLabel(m) {
  return cellName(m.src) + (m.count > 1 ? ' ×' + m.count : '') + ' → ' + cellName(m.dst);
}
function note(m) {
  return m.caught
    ? t('잡기', 'Capture')
    : m.joined
      ? t('업기', 'Stack')
      : m.dst === 30
        ? t('완주', 'Finish')
        : '';
}
function detail(e) {
  if (e.roll)
    return (
      nameOf(e.roll) +
      (e.passed
        ? t(' · 턴 종료', ' · Pass')
        : [4, 5].includes(e.roll)
          ? t(' · 한 번 더', ' · Throw again')
          : '')
    );
  return nameOf(e.move.roll) + ' · ' + moveLabel(e.move) + (note(e.move) ? ' · ' + note(e.move) : '');
}
function historyView() {
  const e = last();
  $('#history').innerHTML =
    icon('history') +
    `<span>${t('대국 기록', 'History')}</span>${e ? `<small class="p${e.seat}">${me(e.seat)} · ${detail(e)}</small>` : ''}${icon('right')}`;
}
function setRoute(move) {
  const route = $('#route');
  if (!move) {
    route.innerHTML = '';
    return;
  }
  const code = game.sides[game.turn].find((c) => square(c) === move.src);
  const points = [move.src, ...trace(code, move.roll)].map((id) => xy[id].join(',')).join(' ');
  route.innerHTML = `<polyline points="${points}" stroke="${game.turn ? '#17746e' : '#d24b2e'}" stroke-dasharray="4 10" stroke-linecap="round" stroke-width="6" fill="none"/>`;
}
function boardView() {
  let html = '';
  game.sides.forEach((side, p) => {
    for (const id of new Set(side.map(square))) {
      if (!id || id === 30 || (moving && game.turn === p && moving.src === id)) continue;
      const n = count(side, id);
      const desc = me(p) + ' · ' + cellName(id) + ' ×' + n;
      html += `<span role="img" aria-label="${desc}" title="${desc}" class="pawn" style="${pointStyle(id)}">${piece(p, n)}</span>`;
    }
  });
  if (moving)
    html += `<span class="pawn jumping" style="${pointStyle(moving.src)}">${piece(game.turn, moving.count)}</span>`;
  $('#tokens').innerHTML = html;
  const groups = new Map();
  for (const m of displayedMoves) {
    const id = m.dst === 30 && displayedMoves.some((option) => option.dst === 20) ? 20 : m.dst;
    if (!groups.has(id)) groups.set(id, []);
    groups.get(id).push(m);
  }
  $('#targets').innerHTML = [...groups.entries()]
    .map(([id, options]) => {
      const label = options.map(moveLabel).join(t(' 또는 ', ' or '));
      const best = Array.isArray(hint) && options.some((m) => keyOf(m) === keyOf(hint[0]));
      return `<button class="target${best ? ' best' : ''}" data-dest="${id}" style="${pointStyle(id)}" title="${label}" aria-label="${label}">
      <span>${best ? '★ ' : ''}${cellName(id)}</span></button>`;
    })
    .join('');
  setRoute(
    moving ||
      displayedMoves.find((m) => Array.isArray(hint) && keyOf(m) === keyOf(hint[0])) ||
      (displayedMoves.length === 1 ? displayedMoves[0] : null),
  );
}
function handView() {
  const available = moves(game);
  const usable = new Set(available.map((m) => m.roll));
  if (!usable.has(chosen)) chosen = usable.values().next().value;
  displayedMoves = active() ? available.filter((m) => m.roll === chosen) : [];
  const interactive = active() && !game.rolling;
  $('#bank').innerHTML = game.hand
    .map((n, i) => {
      if (!n) return '';
      const r = steps[i];
      const disabled = !interactive || !usable.has(r);
      return `<button class="roll" data-roll="${r}" ${disabled ? 'disabled' : ''} aria-pressed="${interactive && chosen === r}">
      ${nameOf(r)} <span>${r === -1 ? '−1' : '+' + r}</span>${n > 1 ? `<b>×${n}</b>` : ''}</button>`;
    })
    .join('');
}
function actionView() {
  const actions = $('#actions');
  if (game.winner >= 0) {
    actions.innerHTML = `<button class="primary" id="again">${icon('reset')}${t('다시 하기', 'Play again')}</button>`;
  } else if (displayedMoves.length) {
    const list = displayedMoves
      .map((m, i) => {
        const info = Array.isArray(hint) && hint.find((v) => keyOf(v) === keyOf(m));
        const best = info && hint[0] === info;
        return `<button class="option ${best ? 'best' : ''}" data-move="${i}">
        <span>${best ? '★ ' : ''}${moveLabel(m)}</span>
        <small>${note(m) || (!info && displayedMoves.length === 1 ? t('이동', 'Move') : '')}${info ? ' ' + (100 * info.probability).toFixed(1) + '%' : ''}</small>
      </button>`;
      })
      .join('');
    actions.innerHTML = `<div class="options">${list}</div><button id="hint" aria-pressed="${!!hint}" ${hint === 'loading' ? 'disabled' : ''}>${icon('light')}${hint === 'loading' ? t('분석 중…', 'Thinking…') : hint ? t('추천 수 · 예상 승률 숨기기', 'Hide move estimates') : t('AI 힌트 보기', 'Get a hint')}</button>`;
  } else {
    const ready = active() && game.rolling;
    const title = ready
      ? game.hand.some(Boolean) || last()?.move?.caught
        ? t('한 번 더 던지기', 'Throw again')
        : t('윷 던지기', 'Throw sticks')
      : phase === 'throwing'
        ? t('던지는 중…', 'Throwing…')
        : phase === 'moving'
          ? t('이동 중…', 'Moving…')
          : phase === 'rolled'
            ? t('결과 확인 중', 'Resolving throw')
            : t('알파윷 생각 중…', 'AI thinking…');
    actions.innerHTML = `<button class="primary" id="throw" ${ready ? '' : 'disabled'}>${ready ? icon('throw') : ''}${title}</button>`;
  }
}
function announce() {
  const e = last(),
    actor = phase === 'rolled' ? e.seat : game.turn;
  const mine = actor === 0;
  let title = mine ? t('내 차례', 'Your turn') : t('알파윷 차례', 'AI turn');
  let line = mine
    ? t('윷을 던져 말을 움직여 보세요.', 'Throw the sticks to move a piece.')
    : t('알파윷이 윷을 준비하고 있어요.', 'The AI is about to throw.');
  if (game.winner >= 0) {
    title = game.winner ? t('알파윷 승리', 'Alpha Yut wins') : t('내가 이겼어요!', 'You win!');
    line = t(
      `${turnNo}번째 턴에 네 말을 모두 완주했어요.`,
      `All four pieces finished on turn ${turnNo}.`,
    );
  } else if (phase === 'rolled') {
    title = nameOf(e.roll) + '!';
    line = e.passed
      ? t('움직일 말이 없어 차례를 넘겨요.', 'No active piece. Turn passes.')
      : e.roll >= 4
        ? t('한 번 더 던질 수 있어요.', 'Throw again!')
        : t(
            `${me(actor)} · ${e.roll === -1 ? '한 칸 뒤로' : e.roll + '칸 전진'}`,
            `${me(actor)} · ${e.roll === -1 ? 'One step back' : 'Advance ' + e.roll}`,
          );
  } else if (phase === 'moving') {
    title = nameOf(moving.roll) + ' · ' + moveLabel(moving);
    line = moving.caught
      ? t('상대를 잡고 한 번 더 던져요!', 'Capture! Throw again.')
      : moving.joined
        ? t('같은 편 말을 업었어요!', 'Stack formed!')
        : moving.dst === 30
          ? t('완주했어요!', 'Finished!')
          : t('말이 이동하고 있어요.', 'Moving a piece.');
  } else if (!game.rolling && phase !== 'throwing') {
    title = mine ? t('말 옮기기', 'Make a move') : title;
    line = mine
      ? hint && hint !== 'loading'
        ? t('★ 추천 수와 수별 예상 승률입니다.', '★ Best move and estimated win rates')
        : steps.filter((_, i) => game.hand[i]).length > 1
          ? t('쓸 이동권을 고른 뒤 도착 칸을 누르세요.', 'Pick a roll, then a glowing target.')
          : t('빛나는 도착 칸이나 아래 수를 선택하세요.', 'Tap a glowing target or a move below.')
      : t('알파윷이 다음 수를 고르고 있어요.', 'The AI is choosing a move.');
  } else if (phase === 'throwing') line = t('윷가락이 날아갑니다!', 'Sticks are in the air!');
  else if (e?.seat === actor && e?.move?.caught)
    line = t('잡기 성공! 한 번 더 던지세요.', 'Capture! Throw again.');
  else if (e?.seat === actor && e?.roll >= 4)
    line = t(nameOf(e.roll) + '! 한 번 더 던지세요.', nameOf(e.roll) + '! Throw again.');
  else if (e?.passed) line = t('빽도로 차례가 넘어갔어요.', 'No active piece for Back-Do. Turn passes.');
  $('#status').textContent = title;
  $('#prompt').textContent = line;
}
function render() {
  $('.tray').classList.toggle('choice', active() && !game.rolling);
  $('.tray').classList.toggle('held', game.hand.some(Boolean));
  $('#sticks').classList.toggle('toss', phase === 'throwing');
  document.querySelectorAll('.rod').forEach((rod, i) => rod.classList.toggle('up', !!(mask & (1 << i))));
  scoreView();
  handView();
  boardView();
  actionView();
  historyView();
  announce();
}

function delay(ms) {
  return fast ? ms * 0.26 : ms;
}
async function proceed(id) {
  while (dialog.open && id === epoch) await sleep(75);
  return id === epoch;
}
async function toss() {
  if (phase || !game.rolling || game.winner >= 0) return;
  const id = epoch;
  const result = sampleThrow();
  phase = 'throwing';
  render();
  const duration = reduced.matches ? 125 : fast ? 220 : 650;
  tap(424);
  await sleep(duration * 0.52);
  if (id !== epoch) return;
  mask = result;
  document.querySelectorAll('.rod').forEach((rod, i) => rod.classList.toggle('up', !!(mask & (1 << i))));
  await sleep(duration * 0.48);
  if (!(await proceed(id))) return;
  [410, 618, 369, 533].forEach((f, i) => tap(f, i * 0.038));
  apply(result);
  storeGame();
  phase = 'rolled';
  render();
  await sleep(delay(last().passed ? 1200 : game.turn === 1 ? 800 : 470));
  if (!(await proceed(id))) return;
  phase = '';
  render();
  advanceAI(id);
}
async function move(m) {
  if (phase || game.rolling || game.winner >= 0) return;
  const id = epoch;
  const code = game.sides[game.turn].find((c) => square(c) === m.src);
  phase = 'moving';
  moving = m;
  render();
  const route = trace(code, m.roll);
  for (const dst of route) {
    if (!(await proceed(id))) return;
    const ms = reduced.matches ? 10 : fast ? 50 : 163;
    const pawn = $('.jumping');
    pawn.style.transitionDuration = ms + 'ms';
    pawn.style.left = xy[dst][0] / 6 + '%';
    pawn.style.top = xy[dst][1] / 6 + '%';
    if (!reduced.matches)
      pawn.firstElementChild.animate?.(
        [{transform: 'scale(1)'}, {transform: 'scale(1.17)'}, {transform: 'scale(1)'}],
        ms,
      );
    await sleep(ms);
    if (id !== epoch) return;
    tap(365 + dst * 5);
  }
  if (m.caught || m.joined || m.dst === 30) {
    tap(735, 0.08);
    tap(532, 0.15);
  }
  await sleep(delay(m.caught || m.joined || m.dst === 30 ? 560 : 270));
  if (!(await proceed(id))) return;
  apply([m.src, m.roll]);
  storeGame();
  moving = null;
  phase = '';
  mask = 0;
  render();
  if (game.winner >= 0) showPanel('over');
  else advanceAI(id);
}
async function advanceAI(id) {
  if (id === epoch && game.turn === 1 && game.winner < 0 && !phase) {
    const state = game;
    const legal = moves(state);
    const ai = legal.length > 1 ? analyze(state) : Promise.resolve(legal);
    const [ranked] = await Promise.all([ai, sleep(delay(state.rolling ? 710 : 510))]);
    if (!(await proceed(id)) || game !== state || phase) return;
    if (state.rolling) toss();
    else move(ranked[0]);
  }
}
async function showHint() {
  if (hint) {
    hint = null;
    render();
    return;
  }
  const state = game;
  hint = 'loading';
  actionView();
  const ranked = await analyze(state);
  if (game !== state || phase || hint !== 'loading') return;
  hint = ranked;
  chosen = ranked[0].roll;
  render();
}
function resetGame(p) {
  epoch++;
  dialog.close();
  first = p;
  game = createGame(first);
  turnNo = 1;
  events = [];
  phase = '';
  chosen = undefined;
  hint = null;
  moving = null;
  mask = 0;
  storeGame();
  render();
  advanceAI(epoch);
}

function showPanel(type, options = []) {
  const labels = {
    help: t('놀이 방법', 'How to play'),
    reset: t('새 게임', 'New game'),
    history: t('대국 기록', 'Game history'),
    over: game.winner ? t('알파윷이 이겼어요', 'Alpha Yut wins') : t('승리했어요!', 'You win!'),
    choose: t('출발할 말 선택', 'Choose a piece'),
  };
  $('#dialog-title').textContent = labels[type];
  const rules = [
    [
      t('먼저 네 말을 완주시키세요', 'Bring four pieces home'),
      t(
        '출에서 시작해 오른쪽 길을 따라 위로 올라갑니다. 출에 딱 멈췄다면 한 칸 더 가야 완주합니다.',
        'Enter above Exit and follow the arrows. Pass Exit to finish. Landing on it takes one more step.',
      ),
    ],
    [
      t('윷을 던지고 도착 칸을 누르세요', 'Throw and tap a destination'),
      t(
        '도·개·걸·윷·모는 각각 1~5칸 전진합니다. 윷과 모가 나오면 한 번 더 던집니다. 이동권이 여러 개면 먼저 쓸 결과를 골라 주세요.',
        'Do, Gae, Geol, Yut and Mo advance 1–5 spaces. Yut and Mo grant another throw. Choose any playable result first.',
      ),
    ],
    [
      t('업기와 잡기', 'Stacking and capture'),
      t(
        '아군을 만나면 업어서 함께 움직입니다. 상대를 잡으면 업힌 말까지 대기로 돌려보내고 한 번 더 던집니다.',
        'Friendly pieces stack and move together. Landing on an opponent returns the whole stack to reserve and earns one throw.',
      ),
    ],
    [
      t('지름길과 빽도', 'Shortcuts and Back-Do'),
      t(
        '오른쪽 위와 왼쪽 위 모서리에서 출발하면 대각선으로 갑니다. 중앙 방에서 출발하면 출로 향합니다. 표시된 가락만 배가 나오면 빽도로 한 칸 후퇴합니다. 01에서 빽도는 출로 갑니다. 판에 내 말이 없으면 다른 이동권으로 먼저 출발하세요. 빽도만 있으면 차례가 넘어갑니다.',
        'Leave either top corner on the diagonal. Leaving Center heads toward Exit. Only the marked stick flat up means a step back. Back-Do from 01 goes to Exit. If no piece is on the board, enter with another result first or pass if only Back-Do remains.',
      ),
    ],
    [
      t('말과 힌트 읽기', 'Pieces and hints'),
      t(
        '위쪽의 말은 대기 중이며, 빈자리는 판 위의 말, 체크는 완주한 말입니다. AI 힌트는 보유한 이동권 전체를 비교해 추천 수와 예상 승률을 보여 줍니다.',
        'Pieces in the score area are waiting. Empty spots mean pieces in play and checks mean finished pieces. A hint compares all available rolls and highlights a recommended move.',
      ),
    ],
  ];
  let body = '';
  if (type === 'help')
    body =
      rules.map(([h, p]) => `<h3>${h}</h3><p>${p}</p>`).join('') +
      `<p class="info">${t('각 윷가락은 배 60%, 등 40%입니다. 브라우저에서 저장을 허용하면 대국이 자동 저장됩니다.', 'Each stick has a 60% chance of landing flat side up. Games are saved in this browser when storage is available.')}</p>`;
  if (type === 'history')
    body = events.length
      ? events
          .slice()
          .reverse()
          .map(
            (e) =>
              `<div class="row"><small>#${e.turnNo}</small><b class="p${e.seat}">${me(e.seat)}</b><span>${detail(e)}</span></div>`,
          )
          .join('')
      : `<p>${t('첫 윷을 던지면 대국 기록이 시작됩니다.', 'Throw the sticks to begin recording moves.')}</p>`;
  if (type === 'choose')
    body = options
      .map(
        (m) =>
          `<button class="select" data-option="${displayedMoves.indexOf(m)}">${moveLabel(m)}</button>`,
      )
      .join('');
  if (type === 'reset' || type === 'over') {
    if (type === 'over')
      body += `<p>${t('총 ' + turnNo + '턴', 'Total turns ' + turnNo)} · ${me(0)} ${count(game.sides[0], 30)} / 4 · ${me(1)} ${count(game.sides[1], 30)} / 4</p>`;
    else if (events.length && game.winner < 0)
      body += `<p>${t('새로 시작하면 현재 대국 기록이 사라집니다.', 'Starting a new game clears this match.')}</p>`;
    body += `<h3>${t('누가 먼저 던질까요?', 'Who throws first?')}</h3><div class="select-group">${[0, 1].map((p) => `<button class="select" data-first="${p}">${piece(p)}${me(p)}</button>`).join('')}</div>`;
  }
  $('#content').innerHTML = body;
  $('#content').scrollTop = 0;
  dialog.showModal();
}
document.addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  if (b.id === 'sound') {
    sound = !sound;
    save('alpha-yut.sound', sound ? '1' : '0');
    controls();
  }
  enableAudio();
  if (b.id === 'sound' && sound) tap();
  if (b.id === 'language') {
    english = !english;
    save('alpha-yut.lang', english ? 'en' : 'ko');
    if (location.protocol !== 'file:' && new URLSearchParams(location.search).has('lang')) {
      const url = new URL(location.href);
      url.searchParams.set('lang', english ? 'en' : 'ko');
      history.replaceState(null, '', url);
    }
    controls();
    render();
  }
  if (b.id === 'pace') {
    fast = !fast;
    save('alpha-yut.fast', fast ? '1' : '0');
    controls();
    document.body.classList.toggle('fast', fast);
  }
  if (['help', 'reset', 'history', 'again'].includes(b.id)) showPanel(b.id === 'again' ? 'reset' : b.id);
  if (b.id === 'close') dialog.close();
  if (b.dataset.first !== undefined) resetGame(Number(b.dataset.first));
  if (!active()) return;
  if (b.id === 'throw' && game.rolling) toss();
  if (b.id === 'hint') showHint();
  if (b.dataset.roll !== undefined) {
    chosen = Number(b.dataset.roll);
    render();
  }
  if (b.dataset.dest !== undefined) {
    const dst = Number(b.dataset.dest);
    const options = displayedMoves.filter((m) => m.dst === dst || (dst === 20 && m.dst === 30));
    if (options.length === 1) move(options[0]);
    else if (options.length) showPanel('choose', options);
  }
  if (b.dataset.move !== undefined) move(displayedMoves[Number(b.dataset.move)]);
  if (b.dataset.option !== undefined) {
    dialog.close();
    move(displayedMoves[Number(b.dataset.option)]);
  }
});
document.addEventListener('keydown', (e) => {
  if (e.code !== 'Space' || e.repeat || dialog.open || e.target.closest('button,a')) return;
  if (active() && game.rolling) {
    e.preventDefault();
    enableAudio();
    toss();
  }
});
function preview(e) {
  const b = e.target.closest('[data-move],[data-dest]');
  if (!b || !active()) return;
  const m =
    b.dataset.move !== undefined
      ? displayedMoves[b.dataset.move]
      : displayedMoves.find((m) => m.dst === Number(b.dataset.dest));
  if (m) setRoute(m);
}
document.addEventListener('pointerover', preview);
document.addEventListener('focusin', preview);
document.addEventListener('pointerout', (e) => {
  if (active() && e.target.closest('[data-move],[data-dest]') && displayedMoves.length > 1) {
    setRoute(displayedMoves.find((m) => Array.isArray(hint) && keyOf(m) === keyOf(hint[0])));
  }
});
dialog.addEventListener('click', (e) => {
  if (e.target === dialog) {
    const box = dialog.getBoundingClientRect();
    if (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom)
      dialog.close();
  }
});
boardArt();
sticksArt();
initAI();
restoreGame();
document.body.classList.toggle('fast', fast);
controls();
render();
advanceAI(epoch);
