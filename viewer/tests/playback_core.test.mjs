import assert from "node:assert/strict";
import {
  eventsNearTime,
  escortChildPoint,
  interpolatePolyline,
  nextTheme,
  offsetPolylinePoint,
  polylineMidpoint,
  resolveTheme,
  spreadPoint,
  themeButtonLabel,
  travelAt,
  wrapTextByLength,
} from "../src/playbackCore.mjs";

const point = interpolatePolyline(
  [
    [0, 0],
    [10, 0],
    [10, 10],
  ],
  0.75,
);
assert.deepEqual(point.map(Math.round), [10, 5]);

const spread = spreadPoint([100, 100], 2, 4, 18, 200, 200);
assert(spread[0] >= 0 && spread[0] <= 200);
assert(spread[1] >= 0 && spread[1] <= 200);
assert.notDeepEqual(spread, [100, 100]);

const near = eventsNearTime(
  [
    { id: "old", time: "2026-05-11T07:20:00" },
    { id: "hit", time: "2026-05-11T07:30:00" },
    { id: "future", time: "2026-05-11T07:45:00" },
  ],
  "2026-05-11T07:31:00",
  3 * 60 * 1000,
);
assert.deepEqual(
  near.map((event) => event.id),
  ["hit"],
);

const midpoint = polylineMidpoint([
  [0, 0],
  [100, 0],
  [100, 100],
]);
assert.deepEqual(midpoint.map(Math.round), [100, 0]);

const wrapped = wrapTextByLength(
  "Official update: a fallen tree is blocking lanes on North Homes to Office Hub. Expect major delays until 09:30.",
  26,
);
assert(wrapped.length > 3);
assert(wrapped.every((line) => line.length <= 32));

const shortEscort = {
  agentId: "agent_diego",
  childId: "agent_leo",
  childAttached: true,
  startTime: "2026-05-11T07:30:00",
  endTime: "2026-05-11T07:35:00",
};
const stretchedEscort = travelAt([shortEscort], new Date("2026-05-11T07:37:00").getTime());
assert.equal(stretchedEscort.length, 1);
assert(stretchedEscort[0].playbackProgress > 0.7);
assert(stretchedEscort[0].playbackProgress < 1);
assert.equal(travelAt([shortEscort], new Date("2026-05-11T07:39:00").getTime()).length, 0);

const shortSoloTravel = {
  agentId: "agent_omar",
  childAttached: false,
  startTime: "2026-05-11T07:30:00",
  endTime: "2026-05-11T07:35:00",
};
assert.equal(travelAt([shortSoloTravel], new Date("2026-05-11T07:37:00").getTime()).length, 0);

const simultaneousEscorts = [
  {
    agentId: "agent_diego",
    childId: "agent_leo",
    childAttached: true,
    startTime: "2026-05-11T07:30:00",
    endTime: "2026-05-11T07:35:00",
    originPlace: "place_north_homes",
    destinationPlace: "place_school",
    routeIds: ["route_north_school"],
  },
  {
    agentId: "agent_hannah",
    childId: "agent_zoe",
    childAttached: true,
    startTime: "2026-05-11T07:30:00",
    endTime: "2026-05-11T07:35:00",
    originPlace: "place_north_homes",
    destinationPlace: "place_school",
    routeIds: ["route_north_school"],
  },
  {
    agentId: "agent_marta",
    childId: "agent_ines",
    childAttached: true,
    startTime: "2026-05-11T07:30:00",
    endTime: "2026-05-11T07:35:00",
    originPlace: "place_north_homes",
    destinationPlace: "place_school",
    routeIds: ["route_north_school"],
  },
];
const staggeredEscorts = travelAt(simultaneousEscorts, new Date("2026-05-11T07:32:00").getTime());
assert.equal(staggeredEscorts.length, 3);
assert.deepEqual(
  staggeredEscorts.map((segment) => segment.visualStaggerMs),
  [0, 75 * 1000, 150 * 1000],
);
assert(staggeredEscorts[0].playbackProgress > staggeredEscorts[1].playbackProgress);
assert(staggeredEscorts[1].playbackProgress > staggeredEscorts[2].playbackProgress);
assert.deepEqual(
  staggeredEscorts.map((segment) => segment.visualLaneOffsetPx),
  [-5, 0, 5],
);

const simultaneousSoloPickups = [
  {
    agentId: "agent_mei",
    childAttached: false,
    startTime: "2026-05-04T17:30:00",
    endTime: "2026-05-04T17:35:00",
    originPlace: "place_clinic",
    destinationPlace: "place_school",
    routeIds: ["route_school_clinic"],
    taskName: "Pick up Ava from school",
  },
  {
    agentId: "agent_nora",
    childAttached: false,
    startTime: "2026-05-04T17:30:00",
    endTime: "2026-05-04T17:35:00",
    originPlace: "place_clinic",
    destinationPlace: "place_school",
    routeIds: ["route_school_clinic"],
    taskName: "Pick up Eli from school",
  },
];
const staggeredSoloPickups = travelAt(simultaneousSoloPickups, new Date("2026-05-04T17:33:00").getTime());
assert.equal(staggeredSoloPickups.length, 2);
assert.deepEqual(
  staggeredSoloPickups.map((segment) => segment.visualStaggerMs),
  [0, 75 * 1000],
);
assert(staggeredSoloPickups[0].playbackProgress > staggeredSoloPickups[1].playbackProgress);
assert.deepEqual(
  staggeredSoloPickups.map((segment) => segment.visualLaneOffsetPx),
  [-2.5, 2.5],
);

const offsetStart = offsetPolylinePoint(
  [
    [0, 0],
    [100, 0],
  ],
  0,
  10,
);
const offsetMiddle = offsetPolylinePoint(
  [
    [0, 0],
    [100, 0],
  ],
  0.5,
  10,
);
const offsetEnd = offsetPolylinePoint(
  [
    [0, 0],
    [100, 0],
  ],
  1,
  10,
);
assert.deepEqual(offsetStart.map(Math.round), [0, 0]);
assert.deepEqual(offsetMiddle.map(Math.round), [50, 10]);
assert.deepEqual(offsetEnd.map(Math.round), [100, 0]);

assert.deepEqual(escortChildPoint([100, 200]), [108, 205]);

assert.equal(resolveTheme("dark"), "dark");
assert.equal(resolveTheme("light"), "light");
assert.equal(resolveTheme("unexpected"), "light");
assert.equal(nextTheme("light"), "dark");
assert.equal(nextTheme("dark"), "light");
assert.equal(themeButtonLabel("light"), "Light Mode");
assert.equal(themeButtonLabel("dark"), "Dark Mode");

console.log("playback core tests passed");
