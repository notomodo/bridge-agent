/* ============================================
   Bridge Agent — BBO-style frontend
   ============================================ */

let state = null;
let dealCounter = 1;

const SUIT_SYM = { S: "♠", H: "♥", D: "♦", C: "♣" };

function fmt(cardStr) {
  // Cards are rank-first: "10C", "SA", "DH", "CK" — suit is the LAST char
  const suit = cardStr[cardStr.length - 1];
  let rank = cardStr.slice(0, -1);
  if (rank === "T") rank = "10";
  const color = (suit === "H" || suit === "D") ? "red" : "black";
  return { suit: SUIT_SYM[suit] || suit, rank, color };
}

function cardEl(cardStr, extraCls) {
  const f = fmt(cardStr);
  const d = document.createElement("div");
  d.className = `card ${f.color} ${extraCls || ""}`;
  d.innerHTML = `<span class="rank">${f.rank}</span><span class="suit">${f.suit}</span>`;
  return d;
}

function backCard() {
  const d = document.createElement("div");
  d.className = "card back";
  return d;
}

/* ===== Fetch & render ===== */

async function fetchState() {
  try {
    const res = await fetch("/api/state");
    state = await res.json();
    render();
  } catch (e) { console.error(e); }
}

function render() {
  if (!state) return;

  // Top bar
  document.getElementById("contract-display").textContent = state.contract || "—";
  document.getElementById("trump-display").textContent =
    state.trump && state.trump !== "NT" ? `Trump: ${state.trump}` :
    state.trump === "NT" ? "NT" : "";
  document.getElementById("tricks-ns").textContent = state.tricks_ns;
  document.getElementById("tricks-ew").textContent = state.tricks_ew;
  document.getElementById("deal-info").textContent = `Deal ${dealCounter}`;

  // Roles
  const roles = { N: "", E: "", S: "", W: "" };
  if (state.declarer) {
    roles[state.declarer] = "(declarer)";
    if (state.dummy) roles[state.dummy] = "(dummy)";
  }
  document.getElementById("role-N").textContent = roles.N;
  document.getElementById("role-E").textContent = roles.E;
  document.getElementById("role-S").textContent = roles.S;
  document.getElementById("role-W").textContent = roles.W;

  // Hands
  renderSouthHand();
  renderNorthHand();
  renderBackHand("hand-W", state.remaining?.W || 13);
  renderBackHand("hand-E", state.remaining?.E || 13);

  // Trick
  renderTrick();

  // Panels
  const isAuction = state.phase === "auction";
  const isPlay = state.phase === "play";
  const isResult = state.game_over;

  document.getElementById("auction-section").classList.toggle("hidden", !isAuction);
  document.getElementById("play-section").classList.toggle("hidden", !isPlay);
  document.getElementById("result-section").classList.toggle("hidden", !isResult);

  if (isAuction) renderAuction();
  if (isPlay) renderPlay();
  if (isResult) {
    document.getElementById("result-text").textContent = state.result_msg || "Deal over.";
  }

  // Log
  const log = document.getElementById("log");
  log.textContent = state.log.join("\n");
  log.scrollTop = log.scrollHeight;
}

function renderSouthHand() {
  const el = document.getElementById("hand-S");
  el.innerHTML = "";
  if (!state.human_hand) return;
  const playable = state.human_turn && state.phase === "play";
  const legal = state.legal_cards || [];
  state.human_hand.forEach(c => {
    const d = cardEl(c, playable && legal.includes(c) ? "playable" : "");
    if (playable && legal.includes(c)) d.onclick = () => playCard(c);
    el.appendChild(d);
  });
}

function renderNorthHand() {
  const el = document.getElementById("hand-N");
  el.innerHTML = "";
  const isDummyVisible = state.phase === "play" && state.dummy === "N";
  if (isDummyVisible && state.dummy_hand && state.dummy_hand.length) {
    state.dummy_hand.forEach(c => el.appendChild(cardEl(c)));
  } else {
    for (let i = 0; i < 13; i++) el.appendChild(backCard());
  }
}

function renderBackHand(id, count) {
  const el = document.getElementById(id);
  el.innerHTML = "";
  for (let i = 0; i < count; i++) el.appendChild(backCard());
}

function renderTrick() {
  ["N", "E", "S", "W"].forEach(p => {
    document.getElementById(`trick-${p}`).innerHTML = "";
  });
  const status = document.getElementById("trick-status");
  const banner = document.getElementById("dummy-banner");

  if (state.phase === "play" && state.dummy) {
    banner.classList.remove("hidden");
    banner.textContent = `Dummy: ${state.dummy}`;
  } else {
    banner.classList.add("hidden");
  }

  if (!state.trick_cards || state.trick_cards.length === 0) {
    status.textContent = state.phase === "play" ? "Waiting for lead…" : "";
    return;
  }
  state.trick_cards.forEach(tc => {
    const slot = document.getElementById(`trick-${tc.player}`);
    if (slot) slot.appendChild(cardEl(tc.card));
  });
  status.textContent = `Led by ${state.trick_cards[0].player}`;
}

function renderAuction() {
  const strip = document.getElementById("auction-log");
  strip.innerHTML = "";
  if (state.auction_calls) {
    state.auction_calls.forEach(c => {
      const span = document.createElement("span");
      span.className = `call ${c.player === "S" ? "player-S" : ""} ${c.text === "Pass" ? "pass" : ""}`;
      span.textContent = `${c.player}: ${c.text}`;
      strip.appendChild(span);
    });
  }

  const box = document.getElementById("bid-buttons");
  const hint = document.getElementById("bid-hint");
  box.innerHTML = "";
  const isMyTurn = state.human_turn;
  hint.textContent = isMyTurn ? "Click a bid" : "Waiting for opponents…";

  const bids = state.legal_bids || [];
  const special = ["Pass", "X", "XX"];
  const byLevel = {};
  bids.forEach(b => {
    if (special.includes(b)) return;
    const lvl = parseInt(b[0]);
    if (!byLevel[lvl]) byLevel[lvl] = [];
    byLevel[lvl].push(b);
  });

  special.forEach(b => {
    if (!bids.includes(b)) return;
    const btn = document.createElement("button");
    btn.className = `btn ${b === "Pass" ? "pass-btn" : b === "X" || b === "XX" ? "dbl-btn" : ""} ${isMyTurn ? "" : "disabled"}`;
    btn.textContent = b;
    if (isMyTurn) btn.onclick = () => makeBid(b);
    box.appendChild(btn);
  });

  Object.keys(byLevel).sort((a, b) => a - b).forEach(lvl => {
    byLevel[lvl].forEach(b => {
      const btn = document.createElement("button");
      btn.className = `btn ${isMyTurn ? "" : "disabled"}`;
      btn.textContent = b;
      if (isMyTurn) btn.onclick = () => makeBid(b);
      box.appendChild(btn);
    });
  });
}

function renderPlay() {
  const box = document.getElementById("play-buttons");
  const hint = document.getElementById("play-hint");
  box.innerHTML = "";
  const isMyTurn = state.human_turn;
  const legal = state.legal_cards || [];

  if (isMyTurn) {
    hint.textContent = `Play one of: ${legal.join(", ")}`;
    state.human_hand.forEach(c => {
      const f = fmt(c);
      const isLegal = legal.includes(c);
      const btn = document.createElement("button");
      btn.className = `btn ${f.color} ${isLegal ? "playable" : "disabled"}`;
      btn.textContent = `${f.suit}${f.rank}`;
      if (isLegal) btn.onclick = () => playCard(c);
      box.appendChild(btn);
    });
  } else {
    hint.textContent = "Waiting for opponents…";
    state.human_hand.forEach(c => {
      const f = fmt(c);
      const btn = document.createElement("button");
      btn.className = `btn ${f.color} disabled`;
      btn.textContent = `${f.suit}${f.rank}`;
      box.appendChild(btn);
    });
  }
}

/* ===== Actions ===== */

function makeBid(bid) {
  if (!state || state.phase !== "auction" || !state.human_turn) return;
  fetch("/api/bid", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ bid }),
  }).then(async r => {
    if (!r.ok) { const e = await r.json().catch(() => ({})); alert(e.error || "Invalid bid"); return; }
    fetchState();
  }).catch(e => { console.error(e); alert("Bid failed"); });
}

function playCard(card) {
  if (!state || state.phase !== "play" || !state.human_turn) return;
  fetch("/api/play_card", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ card }),
  }).then(async r => {
    if (!r.ok) { const e = await r.json().catch(() => ({})); alert(e.error || "Illegal card"); return; }
    fetchState();
  }).catch(e => { console.error(e); alert("Play failed"); });
}

function newDeal() {
  dealCounter++;
  fetch("/api/new_deal", { method: "POST" })
    .then(async r => { await r.json(); fetchState(); })
    .catch(e => console.error(e));
}

/* ===== Init ===== */
fetchState();
setInterval(fetchState, 2500);