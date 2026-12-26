import {
  activeDuring,
  clamp,
  escortChildPoint,
  eventsNearTime,
  formatClock,
  frameAt,
  nextTheme,
  offsetPolylinePoint,
  polylineMidpoint,
  resolveTheme,
  spreadPoint,
  themeButtonLabel,
  toMs,
  travelAt,
  travelDisplayWindow,
  wrapTextByLength,
} from "./playbackCore.mjs?v=20260706-overlap-fix";

const els = {
  experimentSelect: document.querySelector("#experimentSelect"),
  playButton: document.querySelector("#playButton"),
  routeButton: document.querySelector("#routeButton"),
  themeButton: document.querySelector("#themeButton"),
  speedSelect: document.querySelector("#speedSelect"),
  modeButton: document.querySelector("#modeButton"),
  panelButton: document.querySelector("#panelButton"),
  dayLabel: document.querySelector("#dayLabel"),
  timeLabel: document.querySelector("#timeLabel"),
  timeSlider: document.querySelector("#timeSlider"),
  startLabel: document.querySelector("#startLabel"),
  endLabel: document.querySelector("#endLabel"),
  canvas: document.querySelector("#mapCanvas"),
  loadingOverlay: document.querySelector("#loadingOverlay"),
  workspace: document.querySelector(".workspace"),
  scenarioTitle: document.querySelector("#scenarioTitle"),
  scenarioSummary: document.querySelector("#scenarioSummary"),
  eventList: document.querySelector("#eventList"),
  messageList: document.querySelector("#messageList"),
  agentDetails: document.querySelector("#agentDetails"),
};

const ctx = els.canvas.getContext("2d");
const state = {
  experiments: [],
  experiment: null,
  bundle: null,
  mapImage: new Image(),
  mapReady: false,
  playing: false,
  currentMs: 0,
  startMs: 0,
  endMs: 0,
  speed: 60,
  lastTick: 0,
  selectedAgentId: "",
  showRoutes: false,
  theme: "light",
  positions: new Map(),
  view: { scale: 1, offsetX: 0, offsetY: 0, width: 0, height: 0 },
};

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function setLoading(message, detail = "") {
  els.loadingOverlay.classList.remove("hidden");
  els.loadingOverlay.innerHTML = `<strong>${escapeHtml(message)}</strong><span>${escapeHtml(detail)}</span>`;
}

function hideLoading() {
  els.loadingOverlay.classList.add("hidden");
}

async function fetchJson(path) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`Failed to load ${path}: ${response.status}`);
  }
  return response.json();
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    state.mapReady = false;
    state.mapImage = new Image();
    state.mapImage.onload = () => {
      state.mapReady = true;
      resolve();
    };
    state.mapImage.onerror = () => reject(new Error(`Failed to load map image: ${src}`));
    state.mapImage.src = src;
  });
}

async function init() {
  applyTheme("light");
  setLoading("Loading experiments", "Reading viewer/experiments.json");
  const data = await fetchJson("experiments.json");
  state.experiments = data.experiments;
  for (const experiment of state.experiments) {
    const option = document.createElement("option");
    option.value = experiment.id;
    option.textContent = experiment.label;
    els.experimentSelect.append(option);
  }
  els.experimentSelect.value = data.defaultExperiment || state.experiments[0]?.id;
  bindEvents();
  await loadExperiment(els.experimentSelect.value);
  requestAnimationFrame(tick);
}

function bindEvents() {
  els.experimentSelect.addEventListener("change", () => {
    loadExperiment(els.experimentSelect.value).catch((error) => setLoading("Load failed", error.message));
  });
  els.playButton.addEventListener("click", () => {
    state.playing = !state.playing;
    els.playButton.textContent = state.playing ? "Pause" : "Play";
    state.lastTick = 0;
  });
  els.routeButton.addEventListener("click", () => {
    state.showRoutes = !state.showRoutes;
    els.routeButton.textContent = state.showRoutes ? "Routes On" : "Routes Off";
    render();
  });
  els.themeButton.addEventListener("click", () => {
    applyTheme(nextTheme(state.theme));
    render();
  });
  els.speedSelect.addEventListener("change", () => {
    state.speed = Number(els.speedSelect.value);
  });
  els.timeSlider.addEventListener("input", () => {
    const fraction = Number(els.timeSlider.value) / Number(els.timeSlider.max);
    state.currentMs = state.startMs + fraction * (state.endMs - state.startMs);
    state.playing = false;
    els.playButton.textContent = "Play";
    render();
  });
  els.modeButton.addEventListener("click", () => {
    document.body.classList.toggle("cinematic");
    resizeCanvas();
    render();
  });
  els.panelButton.addEventListener("click", () => {
    els.workspace.classList.toggle("panel-collapsed");
    els.panelButton.textContent = els.workspace.classList.contains("panel-collapsed") ? "Show Panel" : "Hide Panel";
    resizeCanvas();
    render();
  });
  els.canvas.addEventListener("click", onCanvasClick);
  window.addEventListener("resize", () => {
    resizeCanvas();
    render();
  });
}

function applyTheme(theme) {
  state.theme = resolveTheme(theme);
  document.body.dataset.theme = state.theme;
  els.themeButton.textContent = themeButtonLabel(state.theme);
  els.themeButton.title = state.theme === "light" ? "Switch to dark theme" : "Switch to light theme";
}

function cssVariable(name, fallback) {
  const value = getComputedStyle(document.body).getPropertyValue(name).trim();
  return value || fallback;
}

async function loadExperiment(experimentId) {
  state.experiment = state.experiments.find((item) => item.id === experimentId);
  if (!state.experiment) return;
  setLoading("Loading animation bundle", state.experiment.bundle);
  state.bundle = await fetchJson(state.experiment.bundle);
  state.startMs = toMs(state.bundle.metadata.defaultStartTime || state.bundle.metadata.startTime);
  state.endMs = toMs(state.bundle.metadata.defaultEndTime || state.bundle.metadata.endTime);
  state.currentMs = state.startMs;
  state.selectedAgentId = suggestedSelectedAgent(state.bundle.metadata.kind);
  await loadImage(state.bundle.map.path);
  els.scenarioTitle.textContent = state.bundle.metadata.label;
  els.scenarioSummary.textContent = state.bundle.scriptedChapters[0]?.summary || "";
  els.startLabel.textContent = formatClock(new Date(state.startMs).toISOString());
  els.endLabel.textContent = formatClock(new Date(state.endMs).toISOString());
  state.playing = false;
  els.playButton.textContent = "Play";
  resizeCanvas();
  hideLoading();
  render();
}

function suggestedSelectedAgent(kind) {
  if (kind === "route_disruption") return "agent_layla";
  if (kind === "caregiver_handoff") return "agent_jun";
  if (kind === "claim_confirmation") return "agent_diego";
  return "agent_diego";
}

function tick(timestamp) {
  if (state.playing && state.bundle) {
    if (!state.lastTick) state.lastTick = timestamp;
    const deltaSeconds = (timestamp - state.lastTick) / 1000;
    state.lastTick = timestamp;
    state.currentMs += deltaSeconds * state.speed * 1000;
    if (state.currentMs >= state.endMs) {
      state.currentMs = state.endMs;
      state.playing = false;
      els.playButton.textContent = "Play";
    }
    render();
  } else {
    state.lastTick = timestamp;
  }
  requestAnimationFrame(tick);
}

function resizeCanvas() {
  const rect = els.canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  els.canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  els.canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (!state.bundle) return;
  const mapWidth = state.bundle.map.width;
  const mapHeight = state.bundle.map.height;
  const scale = Math.min(rect.width / mapWidth, rect.height / mapHeight);
  const width = mapWidth * scale;
  const height = mapHeight * scale;
  state.view = {
    scale,
    width,
    height,
    offsetX: (rect.width - width) / 2,
    offsetY: (rect.height - height) / 2,
  };
}

function mapToScreen(point) {
  return [
    state.view.offsetX + point[0] * state.view.scale,
    state.view.offsetY + point[1] * state.view.scale,
  ];
}

function screenToMap(point) {
  return [
    (point[0] - state.view.offsetX) / state.view.scale,
    (point[1] - state.view.offsetY) / state.view.scale,
  ];
}

function render() {
  if (!state.bundle || !state.mapReady) return;
  updateTimeLabels();
  computePositions();
  drawScene();
  renderPanel();
}

function updateTimeLabels() {
  const iso = new Date(state.currentMs).toISOString();
  const frame = frameAt(state.bundle.frames, state.currentMs);
  els.dayLabel.textContent = frame?.day ? `Day ${frame.day}` : "Day";
  els.timeLabel.textContent = formatClock(iso);
  const denominator = Math.max(1, state.endMs - state.startMs);
  els.timeSlider.value = String(Math.round(((state.currentMs - state.startMs) / denominator) * Number(els.timeSlider.max)));
}

function computePositions() {
  const bundle = state.bundle;
  const frame = frameAt(bundle.frames, state.currentMs);
  const baseStates = frame?.agents || {};
  const occupied = new Map();
  state.positions = new Map();

  for (const [agentId, agent] of Object.entries(bundle.agents)) {
    const agentState = baseStates[agentId] || {};
    const placeId = agentState.place || agent.homePlace || "place_north_homes";
    if (!occupied.has(placeId)) occupied.set(placeId, []);
    occupied.get(placeId).push(agentId);
  }

  for (const [placeId, agentIds] of occupied.entries()) {
    const place = bundle.places[placeId] || bundle.places.place_north_homes;
    const center = place.stop || place.entry || [0, 0];
    agentIds.forEach((agentId, index) => {
      const point = spreadPoint(center, index, agentIds.length, place.spread_radius || 18, bundle.map.width, bundle.map.height);
      state.positions.set(agentId, {
        point,
        placeId,
        traveling: false,
        taskName: "",
        routeIds: [],
      });
    });
  }

  const recentlyCompleted = new Map();
  for (const segment of bundle.travelSegments) {
    const { endMs } = travelDisplayWindow(segment);
    if (endMs <= state.currentMs && state.currentMs - endMs <= 12 * 60 * 1000) {
      recentlyCompleted.set(segment.agentId, segment);
      if (segment.childAttached && segment.childId) recentlyCompleted.set(segment.childId, segment);
    }
  }
  const completedByDestination = new Map();
  for (const [agentId, segment] of recentlyCompleted.entries()) {
    if (!completedByDestination.has(segment.destinationPlace)) completedByDestination.set(segment.destinationPlace, []);
    completedByDestination.get(segment.destinationPlace).push({ agentId, segment });
  }
  for (const [destinationPlace, arrivals] of completedByDestination.entries()) {
    const destination = bundle.places[destinationPlace];
    if (!destination) continue;
    const center = destination.stop || destination.entry;
    arrivals.forEach(({ agentId, segment }, index) => {
      state.positions.set(agentId, {
        point: spreadPoint(center, index, arrivals.length, destination.spread_radius || 18, bundle.map.width, bundle.map.height),
        placeId: destinationPlace,
        traveling: false,
        taskName: segment.taskName,
        routeIds: segment.routeIds,
      });
    });
  }

  for (const segment of travelAt(bundle.travelSegments, state.currentMs)) {
    const progress = Number.isFinite(segment.playbackProgress) ? segment.playbackProgress : 1;
    const point = offsetPolylinePoint(segment.polyline, progress, segment.visualLaneOffsetPx || 0);
    state.positions.set(segment.agentId, {
      point,
      placeId: "",
      traveling: true,
      taskName: segment.taskName,
      routeIds: segment.routeIds,
    });
    if (segment.childAttached && segment.childId) {
      state.positions.set(segment.childId, {
        point: escortChildPoint(point),
        placeId: "",
        traveling: true,
        taskName: segment.taskName,
        routeIds: segment.routeIds,
        escortedBy: segment.agentId,
      });
    }
  }
}

function drawScene() {
  const rect = els.canvas.getBoundingClientRect();
  ctx.clearRect(0, 0, rect.width, rect.height);
  ctx.fillStyle = cssVariable("--map-bg", "#f7f9fb");
  ctx.fillRect(0, 0, rect.width, rect.height);
  ctx.drawImage(state.mapImage, state.view.offsetX, state.view.offsetY, state.view.width, state.view.height);
  drawRouteLayer();
  drawMessages();
  drawAgents();
}

function drawRouteLayer() {
  const bundle = state.bundle;
  const activeRouteEvents = activeDuring(bundle.routeEvents, state.currentMs);
  const alternativeRouteIds = new Set();
  for (const event of activeRouteEvents) {
    const decisions = event.decisions || [];
    for (const decision of decisions.slice(0, 10)) {
      for (const routeId of decision.selectedRouteIds || []) alternativeRouteIds.add(routeId);
    }
  }

  if (state.showRoutes) {
    for (const [routeId, route] of Object.entries(bundle.routes)) {
      drawPolyline(route.polyline, {
        color: "#24303a",
        width: 2,
        alpha: 0.25,
      });
      if (alternativeRouteIds.has(routeId)) {
        drawPolyline(route.polyline, {
          color: "#63b3d9",
          width: 3,
          alpha: 0.6,
        });
      }
    }

    const selectedPosition = state.positions.get(state.selectedAgentId);
    if (selectedPosition?.routeIds?.length) {
      for (const routeId of selectedPosition.routeIds) {
        const route = bundle.routes[routeId];
        if (route) {
          drawPolyline(route.polyline, { color: "#f0b44c", width: 4, alpha: 0.7 });
        }
      }
    }
  }

  for (const event of activeRouteEvents) {
    const route = bundle.routes[event.routeId];
    if (!route?.polyline?.length) continue;
    drawWarningMarker(route.polyline);
  }
}

function drawPolyline(polyline, options) {
  if (!polyline || polyline.length < 2) return;
  ctx.save();
  ctx.globalAlpha = options.alpha ?? 1;
  ctx.strokeStyle = options.color;
  ctx.lineWidth = options.width;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  polyline.forEach((point, index) => {
    const [x, y] = mapToScreen(point);
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.restore();
}

function drawRouteLabel(label, polyline, color) {
  if (!polyline || polyline.length === 0) return;
  const [x, y] = mapToScreen(polyline[Math.floor(polyline.length / 2)]);
  drawTag(label, x, y - 14, color);
}

function drawWarningMarker(polyline) {
  const [mx, my] = mapToScreen(polylineMidpoint(polyline));
  const size = 18;
  const topY = my - 40;
  ctx.save();
  ctx.shadowColor = "rgba(0,0,0,0.35)";
  ctx.shadowBlur = 8;
  ctx.shadowOffsetY = 4;
  ctx.strokeStyle = "#5f1915";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(mx, topY + size * 1.6);
  ctx.lineTo(mx, my + 2);
  ctx.stroke();

  ctx.fillStyle = "#f7c54b";
  ctx.strokeStyle = "#d7352a";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(mx, topY);
  ctx.lineTo(mx - size, topY + size * 1.7);
  ctx.lineTo(mx + size, topY + size * 1.7);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#4a1712";
  ctx.font = "bold 22px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("!", mx, topY + size * 1.32);
  ctx.textAlign = "left";
  ctx.restore();
}

function drawAgents() {
  const sorted = [...state.positions.entries()].sort((a, b) => a[1].point[1] - b[1].point[1]);
  for (const [agentId, position] of sorted) {
    const agent = state.bundle.agents[agentId];
    if (!agent) continue;
    drawAgent(agent, position, agentId === state.selectedAgentId);
  }
}

function drawAgent(agent, position, selected) {
  const [x, y] = mapToScreen(position.point);
  const scale = agent.isChild ? 0.72 : 1;
  const body = 10 * scale;
  const head = 6 * scale;
  ctx.save();
  ctx.shadowColor = "rgba(0,0,0,0.28)";
  ctx.shadowBlur = 8;
  ctx.shadowOffsetY = 3;
  ctx.fillStyle = selected ? "#ffffff" : "rgba(255,255,255,0.9)";
  ctx.beginPath();
  ctx.ellipse(x, y + 10 * scale, 11 * scale, 5 * scale, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.shadowBlur = 0;

  ctx.fillStyle = agent.color;
  ctx.strokeStyle = selected ? "#f0b44c" : "#1d2228";
  ctx.lineWidth = selected ? 3 : 1.5;
  ctx.beginPath();
  ctx.roundRect(x - body, y - 2 * scale, body * 2, body * 1.7, 5 * scale);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = agent.isChild ? "#f6d7b7" : "#f0c7a4";
  ctx.beginPath();
  ctx.arc(x, y - 8 * scale, head, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  if (position.traveling) {
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(x + 10 * scale, y - 3 * scale);
    ctx.lineTo(x + 16 * scale, y);
    ctx.lineTo(x + 10 * scale, y + 3 * scale);
    ctx.stroke();
  }
  ctx.restore();

  if (selected || keyAgent(agent.id)) {
    drawTag(agent.name, x, y - 24 * scale, selected ? "#f0b44c" : "#2d343c");
  }
}

function keyAgent(agentId) {
  const kind = state.bundle.metadata.kind;
  if (kind === "route_disruption") return ["agent_layla", "agent_yusuf"].includes(agentId);
  if (kind === "caregiver_handoff") return ["agent_mei", "agent_jun", "agent_ava"].includes(agentId);
  if (kind === "claim_confirmation") return ["agent_diego", "agent_fiona"].includes(agentId);
  return false;
}

function drawMessages() {
  const messages = eventsNearTime(state.bundle.messages, new Date(state.currentMs).toISOString(), 4 * 60 * 1000);
  for (const message of messages.slice(0, 3)) {
    const position = state.positions.get(message.senderId);
    if (!position) continue;
    const [x, y] = mapToScreen(position.point);
    drawBubble(message.text, x + 10, y - 120, message.sourceType === "official");
  }
}

function drawBubble(text, x, y, official) {
  const rect = els.canvas.getBoundingClientRect();
  const maxWidth = 250;
  const lines = wrapTextByLength(text, 30).slice(0, 5);
  ctx.save();
  ctx.font = "11px Inter, sans-serif";
  const width = Math.min(maxWidth, Math.max(140, ...lines.map((line) => ctx.measureText(line).width + 22)));
  const height = lines.length * 14 + 18;
  const bottomSafe = 54;
  const bx = clamp(x, 8, Math.max(8, rect.width - width - 8));
  const by = clamp(y, 8, Math.max(8, rect.height - height - bottomSafe));
  ctx.fillStyle = official ? "rgba(37, 58, 70, 0.94)" : "rgba(31, 36, 42, 0.94)";
  ctx.strokeStyle = official ? "#63b3d9" : "#f0b44c";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.roundRect(bx, by, width, height, 8);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = "#f0f4f2";
  lines.forEach((line, index) => ctx.fillText(line, bx + 11, by + 18 + index * 14));
  ctx.restore();
}

function drawTag(text, x, y, color) {
  ctx.save();
  ctx.font = "11px Inter, sans-serif";
  const width = ctx.measureText(text).width + 14;
  ctx.fillStyle = color;
  ctx.strokeStyle = "rgba(0,0,0,0.25)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(x - width / 2, y - 10, width, 18, 6);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = color === "#f0b44c" ? "#21170a" : "#f0f4f2";
  ctx.fillText(text, x - width / 2 + 7, y + 3);
  ctx.restore();
}

function renderPanel() {
  const iso = new Date(state.currentMs).toISOString();
  const activeRoutes = activeDuring(state.bundle.routeEvents, state.currentMs);
  const nearbyMessages = eventsNearTime(state.bundle.messages, iso, 8 * 60 * 1000);
  const nearbyCoordination = eventsNearTime(state.bundle.coordinationEvents, iso, 8 * 60 * 1000);
  const nearbyClaims = eventsNearTime(state.bundle.claimEvents, iso, 8 * 60 * 1000);
  const activeChapter = activeDuring(state.bundle.scriptedChapters, state.currentMs)[0];

  if (activeChapter) {
    els.scenarioSummary.textContent = activeChapter.summary;
  }

  const cards = [];
  for (const routeEvent of activeRoutes) {
    cards.push(eventCard(routeEvent.label, routeEvent.description, ["route", routeEvent.routeId], "warn"));
  }
  for (const coord of nearbyCoordination) {
    cards.push(
      eventCard(
        `${coord.type || "coordination"}: ${coord.status}`,
        coord.note || `${nameOf(coord.sourceAgentId)} -> ${nameOf(coord.targetAgentId)} for ${nameOf(coord.beneficiaryId)}`,
        [formatClock(coord.time), coord.taskName].filter(Boolean),
        coord.status === "accepted" || coord.status === "committed" ? "ok" : "",
      ),
    );
  }
  for (const claim of nearbyClaims) {
    cards.push(eventCard(`${claim.sourceType} claim: ${claim.status}`, claim.proposition, [formatClock(claim.time), claim.routeId], claim.sourceType === "official" ? "ok" : ""));
  }
  els.eventList.innerHTML = cards.join("") || `<div class="event-card"><p>No highlighted event near this time.</p></div>`;

  els.messageList.innerHTML =
    nearbyMessages
      .map((message) =>
        messageCard(
          `${nameOf(message.senderId)} ${message.visibility === "private" ? "DM" : "post"}`,
          message.text,
          [formatClock(message.time), message.sourceType || message.type].filter(Boolean),
        ),
      )
      .join("") || `<div class="message-card"><p>No message near this time.</p></div>`;

  renderAgentDetails();
}

function eventCard(title, body, pills, kind) {
  const pillClass = kind ? ` ${kind}` : "";
  return `<div class="event-card"><strong>${escapeHtml(title)}</strong><p>${escapeHtml(body || "")}</p><div class="pill-row">${pills
    .filter(Boolean)
    .map((pill) => `<span class="pill${pillClass}">${escapeHtml(pill)}</span>`)
    .join("")}</div></div>`;
}

function messageCard(title, body, pills) {
  return `<div class="message-card"><strong>${escapeHtml(title)}</strong><p>${escapeHtml(body)}</p><div class="pill-row">${pills
    .map((pill) => `<span class="pill">${escapeHtml(pill)}</span>`)
    .join("")}</div></div>`;
}

function renderAgentDetails() {
  const agent = state.bundle.agents[state.selectedAgentId];
  const position = state.positions.get(state.selectedAgentId);
  if (!agent || !position) {
    els.agentDetails.innerHTML = "Click an agent on the map.";
    return;
  }
  const placeLabel = position.placeId ? state.bundle.places[position.placeId]?.label || position.placeId : "In transit";
  els.agentDetails.innerHTML = `<div class="agent-card"><strong>${escapeHtml(agent.name)}</strong><p>${escapeHtml(agent.archetype || "")}</p><div class="pill-row">
    <span class="pill">${escapeHtml(placeLabel)}</span>
    <span class="pill${position.traveling ? " ok" : ""}">${position.traveling ? "traveling" : "stationary"}</span>
    ${position.taskName ? `<span class="pill">${escapeHtml(position.taskName)}</span>` : ""}
    ${position.escortedBy ? `<span class="pill ok">with ${escapeHtml(nameOf(position.escortedBy))}</span>` : ""}
  </div></div>`;
}

function nameOf(agentId) {
  if (!agentId) return "";
  return state.bundle.agents[agentId]?.name || (agentId === "system_official" ? "Official" : agentId);
}

function onCanvasClick(event) {
  if (!state.bundle) return;
  const rect = els.canvas.getBoundingClientRect();
  const clicked = screenToMap([event.clientX - rect.left, event.clientY - rect.top]);
  let best = null;
  let bestDistance = Infinity;
  for (const [agentId, position] of state.positions.entries()) {
    const distance = Math.hypot(position.point[0] - clicked[0], position.point[1] - clicked[1]);
    if (distance < bestDistance) {
      best = agentId;
      bestDistance = distance;
    }
  }
  if (best && bestDistance * state.view.scale < 28) {
    state.selectedAgentId = best;
    render();
  }
}

init().catch((error) => {
  console.error(error);
  setLoading("Viewer initialization failed", error.message);
});
