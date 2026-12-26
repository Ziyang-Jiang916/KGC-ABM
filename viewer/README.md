# KGC-ABM Animation Viewer

The KGC-ABM Animation Viewer is a trace-driven playback interface for
simulation outputs. It does not call an LLM or rerun the simulator. It loads
compact animation bundles and presents agent movement, route state, events,
messages, and selected-agent details on the project map.

## Start the Viewer

Run from the repository root:

```powershell
python viewer/tools/serve_viewer.py --port 8765
```

Open:

```text
http://127.0.0.1:8765/viewer/
```

The repository includes prepared playback bundles for:

- Routine Baseline
- Branch A: Route Disruption
- Branch B: Caregiver Handoff
- Branch C: Public Claim Confirmation

## Controls

- Select an experiment.
- Play or pause the timeline.
- Change playback speed.
- Scrub directly to a time.
- Show or hide route overlays.
- Switch between light and dark themes.
- Use cinematic mode for a map-focused view.
- Click an agent to inspect its current state.

## Regenerating Bundles

The prepared bundles are derived playback artifacts. Regeneration uses
`viewer/tools/build_animation_bundle.py` with an explicit simulation output
directory. See the tool's `--help` output for the required arguments.

Complete raw simulation outputs are distributed separately from the source
repository.
