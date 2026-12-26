export function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

export function toMs(isoTime) {
  return new Date(isoTime).getTime();
}

export function resolveTheme(value) {
  return value === "dark" || value === "light" ? value : "light";
}

export function nextTheme(value) {
  return resolveTheme(value) === "light" ? "dark" : "light";
}

export function themeButtonLabel(value) {
  return resolveTheme(value) === "light" ? "Light Mode" : "Dark Mode";
}

export const MIN_ESCORT_TRAVEL_MS = 8 * 60 * 1000;
export const VISUAL_STAGGER_STEP_MS = 75 * 1000;
export const VISUAL_STAGGER_MAX_MS = 5 * 60 * 1000;
export const VISUAL_LANE_SPACING_PX = 5;
export const VISUAL_LANE_MAX_OFFSET_PX = 10;
export const ESCORT_CHILD_OFFSET = [8, 5];

function isAttachedEscort(segment) {
  return segment?.childAttached === true || String(segment?.childAttached).toLowerCase() === "true";
}

export function travelDisplayWindow(segment) {
  const start = toMs(segment?.startTime);
  const actualEnd = toMs(segment?.endTime);
  if (!Number.isFinite(start) || !Number.isFinite(actualEnd)) {
    return { startMs: start, endMs: actualEnd, actualEndMs: actualEnd };
  }

  let end = actualEnd;
  const actualDuration = actualEnd - start;
  if (isAttachedEscort(segment) && segment.childId && actualDuration > 0 && actualDuration < MIN_ESCORT_TRAVEL_MS) {
    end = start + MIN_ESCORT_TRAVEL_MS;
  }
  return { startMs: start, endMs: end, actualEndMs: actualEnd };
}

export function interpolatePolyline(polyline, progress) {
  const sample = samplePolyline(polyline, progress);
  return sample.point;
}

function samplePolyline(polyline, progress) {
  if (!Array.isArray(polyline) || polyline.length === 0) {
    return {
      point: [0, 0],
      tangent: [1, 0],
    };
  }
  if (polyline.length === 1) {
    return {
      point: [polyline[0][0], polyline[0][1]],
      tangent: [1, 0],
    };
  }

  const target = clamp(progress, 0, 1);
  const lengths = [];
  let total = 0;
  for (let index = 1; index < polyline.length; index += 1) {
    const [x0, y0] = polyline[index - 1];
    const [x1, y1] = polyline[index];
    const length = Math.hypot(x1 - x0, y1 - y0);
    lengths.push(length);
    total += length;
  }
  if (total <= 0) {
    return {
      point: [polyline[0][0], polyline[0][1]],
      tangent: [1, 0],
    };
  }

  let distance = target * total;
  for (let index = 1; index < polyline.length; index += 1) {
    const segmentLength = lengths[index - 1];
    if (distance <= segmentLength || index === polyline.length - 1) {
      const [x0, y0] = polyline[index - 1];
      const [x1, y1] = polyline[index];
      const local = segmentLength === 0 ? 0 : distance / segmentLength;
      return {
        point: [x0 + (x1 - x0) * local, y0 + (y1 - y0) * local],
        tangent: [x1 - x0, y1 - y0],
      };
    }
    distance -= segmentLength;
  }

  const [x0, y0] = polyline[polyline.length - 2];
  const [x1, y1] = polyline[polyline.length - 1];
  return {
    point: polyline[polyline.length - 1],
    tangent: [x1 - x0, y1 - y0],
  };
}

export function offsetPolylinePoint(polyline, progress, offsetPx) {
  const sample = samplePolyline(polyline, progress);
  if (!offsetPx) return sample.point;
  const [dx, dy] = sample.tangent;
  const length = Math.hypot(dx, dy);
  if (length <= 0) return sample.point;
  const normal = [-dy / length, dx / length];
  const effectiveOffset = offsetPx * Math.sin(Math.PI * clamp(progress, 0, 1));
  return [sample.point[0] + normal[0] * effectiveOffset, sample.point[1] + normal[1] * effectiveOffset];
}

export function escortChildPoint(parentPoint) {
  return [parentPoint[0] + ESCORT_CHILD_OFFSET[0], parentPoint[1] + ESCORT_CHILD_OFFSET[1]];
}

export function polylineMidpoint(polyline) {
  return interpolatePolyline(polyline, 0.5);
}

export function spreadPoint(center, index, total, radius, width, height) {
  if (!center) return [0, 0];
  if (total <= 1) return [center[0], center[1]];
  const ringRadius = Math.max(6, radius || 16);
  const angle = (Math.PI * 2 * index) / total - Math.PI / 2;
  return [
    clamp(center[0] + Math.cos(angle) * ringRadius, 0, width),
    clamp(center[1] + Math.sin(angle) * ringRadius, 0, height),
  ];
}

export function eventsNearTime(events, isoTime, windowMs) {
  const current = toMs(isoTime);
  return (events || [])
    .filter((event) => Number.isFinite(toMs(event.time || event.startTime)))
    .filter((event) => Math.abs(toMs(event.time || event.startTime) - current) <= windowMs)
    .sort((a, b) => toMs(a.time || a.startTime) - toMs(b.time || b.startTime));
}

export function activeDuring(events, timeMs) {
  return (events || []).filter((event) => {
    const start = toMs(event.startTime || event.time);
    const end = toMs(event.endTime || event.time);
    return timeMs >= start && timeMs <= end;
  });
}

export function frameAt(frames, timeMs) {
  if (!frames || frames.length === 0) return null;
  let lo = 0;
  let hi = frames.length - 1;
  while (lo <= hi) {
    const mid = Math.floor((lo + hi) / 2);
    const midTime = toMs(frames[mid].time);
    if (midTime <= timeMs) lo = mid + 1;
    else hi = mid - 1;
  }
  return frames[Math.max(0, hi)];
}

function routeListKey(routeIds) {
  if (Array.isArray(routeIds)) return routeIds.join(">");
  return String(routeIds || "");
}

function visualGroupKey(segment) {
  const routeKey = routeListKey(segment.routeIds);
  if (!routeKey) return "";
  return [
    segment.startTime || "",
    segment.originPlace || "",
    segment.destinationPlace || "",
    routeKey,
  ].join("|");
}

function centeredLaneOffset(index, total) {
  if (total <= 1) return 0;
  const centered = (index - (total - 1) / 2) * VISUAL_LANE_SPACING_PX;
  return clamp(centered, -VISUAL_LANE_MAX_OFFSET_PX, VISUAL_LANE_MAX_OFFSET_PX);
}

function travelVisualAssignments(segments) {
  const groups = new Map();
  for (const segment of segments || []) {
    const key = visualGroupKey(segment);
    if (!key) continue;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(segment);
  }

  const assignments = new Map();
  for (const groupedSegments of groups.values()) {
    if (groupedSegments.length <= 1) continue;
    groupedSegments.sort((a, b) => {
      const left = `${a.agentId || ""}|${a.childId || ""}|${a.taskName || ""}`;
      const right = `${b.agentId || ""}|${b.childId || ""}|${b.taskName || ""}`;
      return left.localeCompare(right);
    });
    groupedSegments.forEach((segment, index) => {
      assignments.set(segment, {
        visualStaggerMs: Math.min(index * VISUAL_STAGGER_STEP_MS, VISUAL_STAGGER_MAX_MS),
        visualLaneOffsetPx: centeredLaneOffset(index, groupedSegments.length),
      });
    });
  }
  return assignments;
}

export function travelAt(segments, timeMs) {
  const assignments = travelVisualAssignments(segments || []);
  return (segments || [])
    .map((segment) => {
      const { startMs, endMs } = travelDisplayWindow(segment);
      const assignment = assignments.get(segment) || {
        visualStaggerMs: 0,
        visualLaneOffsetPx: 0,
      };
      const visualStartMs = startMs + assignment.visualStaggerMs;
      const visualEndMs = endMs + assignment.visualStaggerMs;
      const duration = Math.max(1, visualEndMs - visualStartMs);
      return {
        ...segment,
        playbackStartMs: startMs,
        playbackEndMs: visualEndMs,
        visualStartMs,
        visualStaggerMs: assignment.visualStaggerMs,
        visualLaneOffsetPx: assignment.visualLaneOffsetPx,
        playbackProgress: clamp((timeMs - visualStartMs) / duration, 0, 1),
      };
    })
    .filter((segment) => Number.isFinite(segment.playbackStartMs) && Number.isFinite(segment.playbackEndMs))
    .filter((segment) => timeMs >= segment.playbackStartMs && timeMs <= segment.playbackEndMs);
}

export function formatClock(isoTime) {
  const date = new Date(isoTime);
  const month = `${date.getMonth() + 1}`.padStart(2, "0");
  const day = `${date.getDate()}`.padStart(2, "0");
  const hours = `${date.getHours()}`.padStart(2, "0");
  const minutes = `${date.getMinutes()}`.padStart(2, "0");
  return `${date.getFullYear()}-${month}-${day} ${hours}:${minutes}`;
}

export function wrapTextByLength(text, maxChars) {
  const words = String(text || "").split(/\s+/).filter(Boolean);
  const lines = [];
  let current = "";

  for (const word of words) {
    if (word.length > maxChars) {
      if (current) {
        lines.push(current);
        current = "";
      }
      for (let index = 0; index < word.length; index += maxChars) {
        lines.push(word.slice(index, index + maxChars));
      }
      continue;
    }

    const next = current ? `${current} ${word}` : word;
    if (next.length > maxChars && current) {
      lines.push(current);
      current = word;
    } else {
      current = next;
    }
  }

  if (current) lines.push(current);
  return lines;
}
