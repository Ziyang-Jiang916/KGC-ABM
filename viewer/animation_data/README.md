# KGC-ABM Animation Data

This directory contains compact, prebuilt playback bundles for the KGC-ABM
Animation Viewer:

- `routine.json`: seven-day routine baseline.
- `branch_a.json`: route-disruption event branch.
- `branch_b.json`: caregiver-unavailability and handoff branch.
- `branch_c.json`: public-claim and formal-confirmation branch.

The bundles are derived from finalized KGC-ABM simulation outputs. They retain
only the structured state, movement, route, message, event, and chapter data
needed by the viewer. They are not substitutes for the complete raw output
archives, which are distributed separately from the source repository.

The viewer can use these files immediately after the repository is cloned.
Users with compatible KGC-ABM run outputs can regenerate a bundle with
`viewer/tools/build_animation_bundle.py`.

These derived data files are licensed under CC BY 4.0. See
`LICENSE_DATA.txt`. The viewer and simulation software are licensed separately
under Apache License 2.0.
