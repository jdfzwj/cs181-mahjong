const HONOR = ["东", "南", "西", "北", "白", "发", "中"];
const SUIT = ["万", "筒", "索"];
const NUM = ["一", "二", "三", "四", "五", "六", "七", "八", "九"];
const PLACE = ["自家", "下家", "对家", "上家"];
const SLOT = ["bottom", "right", "top", "left"];

const PIPS = {
  1: [[50, 50]],
  2: [[50, 30], [50, 70]],
  3: [[30, 28], [50, 50], [70, 74]],
  4: [[32, 30], [68, 30], [32, 70], [68, 70]],
  5: [[32, 26], [68, 26], [50, 50], [32, 74], [68, 74]],
  6: [[32, 24], [68, 24], [32, 50], [68, 50], [32, 76], [68, 76]],
  7: [[32, 22], [68, 22], [50, 38], [32, 54], [68, 54], [32, 78], [68, 78]],
  8: [[32, 20], [68, 20], [32, 40], [68, 40], [32, 60], [68, 60], [32, 80], [68, 80]],
  9: [[30, 20], [50, 20], [70, 20], [30, 50], [50, 50], [70, 50], [30, 80], [50, 80], [70, 80]],
};

let riichiArmed = false;

function tileEl(tile, small, clickable) {
  const node = document.createElement(clickable ? "button" : "div");
  node.className = "tile" + (small ? " small" : "") + (tile.aka ? " aka" : "");
  node.dataset.uid = tile.uid;
  node.dataset.kind = tile.kind;
  if (tile.kind >= 27) {
    node.classList.add("z");
    const text = document.createElement("div");
    text.className = "honor";
    text.textContent = HONOR[tile.kind - 27];
    node.appendChild(text);
    return node;
  }
  const suit = Math.floor(tile.kind / 9);
  const rank = tile.kind % 9 + 1;
  if (suit === 0) {
    const num = document.createElement("div");
    num.className = "rank";
    num.textContent = NUM[rank - 1];
    const label = document.createElement("div");
    label.className = "suit";
    label.textContent = "万";
    node.append(num, label);
    return node;
  }
  const dots = document.createElement("div");
  dots.className = suit === 1 ? "pips" : "bams";
  for (const [x, y] of PIPS[rank]) {
    const dot = document.createElement("div");
    dot.className = suit === 1 ? "pip" : "bam";
    if (suit === 1 && rank === 5 && x === 50) dot.classList.add("red");
    dot.style.left = x + "%";
    dot.style.top = y + "%";
    dots.appendChild(dot);
  }
  node.appendChild(dots);
  const label = document.createElement("div");
  label.className = "suit";
  label.textContent = SUIT[suit];
  node.appendChild(label);
  return node;
}

function face(tile) {
  if (tile.kind >= 27) return HONOR[tile.kind - 27];
  const text = NUM[tile.kind % 9] + SUIT[Math.floor(tile.kind / 9)];
  return tile.aka ? "赤" + text : text;
}

function backEl() {
  const node = document.createElement("div");
  node.className = "tile small back";
  return node;
}

function seatView(state, offset) {
  const seat = state.seats[(state.you + offset) % 4];
  const box = document.createElement("section");
  box.className = "seat " + SLOT[offset];
  const plate = document.createElement("div");
  plate.className = "plate";
  const who = document.createElement("span");
  who.textContent = PLACE[offset];
  if (seat.dealer) {
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = "亲";
    who.appendChild(tag);
  }
  if (seat.riichi) {
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = "立直";
    who.appendChild(tag);
  }
  const score = document.createElement("b");
  score.textContent = seat.score.toLocaleString("zh-CN");
  plate.append(who, score);
  const river = document.createElement("div");
  river.className = "river";
  for (const tile of seat.river) {
    const el = tileEl(tile, true);
    if (tile.riichi) el.classList.add("sideways");
    if (tile.called) el.classList.add("called");
    river.appendChild(el);
  }
  const melds = document.createElement("div");
  melds.className = "melds";
  for (const meld of seat.melds) {
    for (const tile of meld.tiles) melds.appendChild(tileEl(tile, true));
  }
  box.append(plate, river, melds);
  if (offset === 0) {
    const hand = document.createElement("div");
    hand.className = "hand";
    const tiles = seat.hand.slice().sort((a, b) => a.kind - b.kind || Number(a.aka) - Number(b.aka) || a.uid - b.uid);
    const draw = tiles.find((tile) => tile.uid === state.last_draw);
    const rest = draw ? tiles.filter((tile) => tile !== draw) : tiles;
    const byUid = new Map(seat.hand.map((tile) => [tile.uid, tile]));
    const keyOf = (tile) => tile.kind + (tile.aka ? "*" : "");
    const keys = (riichi) => new Set(state.legal.filter((item) => item.op === "discard" && item.riichi === riichi && byUid.has(item.uid)).map((item) => keyOf(byUid.get(item.uid))));
    const legalKey = keys(riichiArmed);
    const plainKey = keys(false);
    for (const tile of rest.concat(draw ? [draw] : [])) {
      const el = tileEl(tile, false, true);
      if (tile === draw) el.classList.add("gap");
      const allowed = (riichiArmed ? legalKey : plainKey).has(keyOf(tile));
      if (!allowed || !state.yours || state.phase !== "turn") el.classList.add("dim");
      else el.addEventListener("click", () => playDiscard(state, tile.uid));
      hand.appendChild(el);
    }
    if (seat.furiten) {
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = "振听";
      plate.appendChild(tag);
    }
    box.appendChild(hand);
  } else {
    const backs = document.createElement("div");
    backs.className = "backs";
    for (let i = 0; i < seat.hand_count; i += 1) backs.appendChild(backEl());
    box.appendChild(backs);
  }
  return box;
}

function playDiscard(state, uid) {
  const wanted = riichiArmed;
  const hand = state.seats[state.you].hand;
  const tile = hand.find((item) => item.uid === uid);
  const same = (item) => {
    const other = hand.find((piece) => piece.uid === item.uid);
    return other && tile && other.kind === tile.kind && other.aka === tile.aka;
  };
  const action = state.legal.find((item) => item.op === "discard" && item.riichi === wanted && (item.uid === uid || same(item)));
  if (!action) return;
  riichiArmed = false;
  send("/api/act", { index: action.index });
}

function render(state) {
  const app = document.getElementById("app");
  app.replaceChildren();
  const table = document.createElement("div");
  table.className = "table";
  for (let offset = 0; offset < 4; offset += 1) table.appendChild(seatView(state, offset));
  const center = document.createElement("div");
  center.className = "center";
  const round = document.createElement("div");
  round.className = "round";
  round.textContent = state.kyoku + "  " + state.honba + "本场";
  const meta = document.createElement("div");
  meta.className = "meta";
  meta.textContent = "余 " + state.wall + " 张 · 立直棒 " + state.sticks;
  const dora = document.createElement("div");
  dora.className = "dora";
  for (const tile of state.dora) dora.appendChild(tileEl(tile, true));
  center.append(round, meta, dora);
  if (state.pending) {
    const pending = document.createElement("div");
    pending.className = "meta";
    pending.textContent = "打出 " + face(state.pending);
    center.appendChild(pending);
  }
  const buttons = document.createElement("div");
  buttons.className = "buttons";
  const calls = state.legal.filter((item) => item.op !== "discard");
  for (const item of calls) {
    const button = document.createElement("button");
    button.textContent = item.label;
    button.addEventListener("click", () => send("/api/act", { index: item.index }));
    buttons.appendChild(button);
  }
  if (state.legal.some((item) => item.op === "discard" && item.riichi)) {
    const button = document.createElement("button");
    button.textContent = riichiArmed ? "立直中" : "立直";
    if (riichiArmed) button.classList.add("on");
    button.addEventListener("click", () => {
      riichiArmed = !riichiArmed;
      render(state);
    });
    buttons.appendChild(button);
  }
  const again = document.createElement("button");
  again.className = "ghost";
  again.textContent = state.finished ? "下一局" : "重开";
  again.addEventListener("click", () => send(state.finished ? "/api/next" : "/api/new", {}));
  buttons.appendChild(again);
  center.appendChild(buttons);
  table.appendChild(center);
  app.appendChild(table);
  if (state.result) {
    const overlay = document.createElement("div");
    overlay.className = "overlay";
    const card = document.createElement("div");
    card.className = "card";
    const title = document.createElement("h2");
    title.textContent = state.result.kind === "win" ? "和牌" : "流局";
    card.appendChild(title);
    if (state.result.reason) {
      const reason = document.createElement("div");
      reason.textContent = state.result.reason;
      card.appendChild(reason);
    }
    for (const win of state.result.wins) {
      const line = document.createElement("div");
      line.className = "win";
      line.textContent = PLACE[(win.winner - state.you + 4) % 4] + "  " + win.han + "番" + win.fu + "符  " + (win.received > 0 ? "+" : "") + win.received;
      const yaku = document.createElement("div");
      yaku.className = "yaku";
      yaku.textContent = win.yaku.join("  ");
      card.append(line, yaku);
    }
    if (state.match_over) {
      const end = document.createElement("div");
      end.textContent = state.end_reason || "半庄结束";
      card.appendChild(end);
    }
    const next = document.createElement("button");
    next.textContent = state.match_over ? "新的半庄" : "下一局";
    next.addEventListener("click", () => send(state.match_over ? "/api/new" : "/api/next", {}));
    card.appendChild(next);
    overlay.appendChild(card);
    overlay.addEventListener("click", (event) => {
      if (event.target === overlay) overlay.remove();
    });
    app.appendChild(overlay);
  }
}

async function send(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const state = await response.json();
  if (!response.ok) {
    alert(state.error || "出牌没有成功");
    return;
  }
  render(state);
}

fetch("/api/state").then((response) => response.json()).then(render);
