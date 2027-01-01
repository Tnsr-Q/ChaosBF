# Lineage Observatory

## Counterfactual Observatory

Download the `lineage-observatory` artifact from the
[workflow](../../.github/workflows/lineage-observatory.yml), extract it and open
`observatory.html` locally. All source, data and styles are embedded. To rebuild
from the repository root with Python 3.12 and the project requirements installed:

```sh
mkdir -p results
git rev-parse HEAD > results/revision.txt
python3 chaosbf/src/lineage_observatory.py record --output results/reference.json
python3 chaosbf/src/counterfactual.py run results/reference.json --output results/counterfactual.json
python3 chaosbf/src/lineage_observatory.py build results/counterfactual.json --output results/observatory.html
```

The build verifies the embedded lineage, re-executes the pairs and checks
each sample using the [counterfactual verifier](counterfactual.md). Use a
recording generated from the same simulation and recorder sources.

The reference demo opens on the discovery pair at its final tick. Predict the
balance of wins and losses, then reveal the fresh results. Select an arrow
or equals sign to replay its seed. The seed menu also works without a prediction.
A positive Δ means the child's terminal score exceeded the parent's. Only fresh
pairs contribute to the statistics. The browser checks the reported summary
against the differences, including a repeat of the paired bootstrap using the
v1 protocol's NumPy PCG64 stream. The selected example says little about other
edits or independent searches.

Use the slider or its arrow, Home and End keys. Playback starts only on request.
The cursor advances in VM ticks while each reading shows the latest recorded
sample at or before that tick. A square ends each trace at its own halt.
Output length counts bytes **currently in the buffer**, which can decrease.
The 20-byte [fitness boundary](fitness_v2.md) can affect the ranking.
Use **Full lineage** and **Compare edge** or the edge menu to inspect other
inputs. Each experiment records one edge. For another, run the same commands
with `--child ID` on the counterfactual run and open the resulting JSON.

**Export replay** saves a `chaosbf_observatory` v1 JSON file. It contains
the original experiment text and the selected child, seed, tick, measurement
and reveal state. **Open recording** accepts that file, the original
`chaosbf_counterfactual` experiment or a lineage recording (up to 64 MiB).
The limit applies to the entire file, including the selection wrapper. If the
export is larger, the viewer shows a warning and skips the download. Rebuild
with fewer pairs or a larger stride to produce a smaller recording.
Imports stop playback. The browser validates ancestry, path identifiers,
tick order, measurements, endpoints, statistics and selection before replacing
the view. It does not execute the VM or authenticate provenance. Use
`python3 chaosbf/src/counterfactual.py verify results/counterfactual.json`
to reproduce a recording independently.

## Lineage-only build

Record the reference run, compare a second run from the same checkout, and build
a standalone replay. Install the repository's `requirements.txt` first.

```sh
python3 chaosbf/src/lineage_observatory.py record --output results/reference.json
python3 chaosbf/src/lineage_observatory.py record --output results/repeated.json
cmp results/reference.json results/repeated.json
python3 chaosbf/src/lineage_observatory.py verify results/reference.json
python3 chaosbf/src/lineage_observatory.py build results/reference.json --output results/lineage.html
```

Open `results/lineage.html` as a local file in a browser. It embeds the whole
recording and needs no server, network connection or external assets.
**Download JSON** preserves the original recording bytes. **Open recording** accepts that
JSON or another run. Try recording a smaller population to see how the same page
adapts.

```sh
python3 chaosbf/src/lineage_observatory.py record --seed 7 --offspring 24 --steps 60 --output results/second.json
```

The reference settings are four ordered founders, seed 42, initial energy 320,
temperature 0.65, up to 360 VM ticks per evaluation, eight bins per manual axis,
maximum depth four, and 1,800 offspring. VM edits use the Metropolis gate.
Search-level emitter proposals still use the zoom-grid mutation policy. Use
`record --help` to see the configurable settings, including ordered repeated
`--founder` values. Evaluation totals, VM ticks, occupancy and scores come from
the evaluated run. For byte-identical regeneration, use the same source and the
same Python, NumPy and zlib versions.

## Recording schema v1

| Field | Contents |
| --- | --- |
| `kind`, `schema_version` | `chaosbf_lineage` and `1` |
| `provenance` | Git revision when available, a content fingerprint of the recorder and simulation source, and runtime versions |
| `run` | Founder genome strings in evaluation order, seed, offspring budget, energy, temperature, step budget, grid and VM gate settings |
| `archive` | Zoom-grid [archive v3](grid_contracts.md), including ordered evaluations, final cell histories and champions, and curriculum windows |
| `observations` | One entry per evaluation in the same order, with its ID, admission cell path, pre-split champion decision, and final VM state |

Every ID is zero-based. Each nonfounder links to the earlier archive champion
used to create it and inherits that parent's founder family. An observation
stores admission status before the cell can split. Final occupants come from
the final leaves and may include evaluations that did not win their admission
cell. The validator reconstructs admissions and final cell membership from the
recorded descriptors and checks selected parent links. `verify` reruns every VM
and compares the canonical recording, including all final tape bytes.

The final VM observation contains code, physical tape size in cells, pointer
address, ending energy, temperature and entropy, observed branch hits and
trials, banked copies, mutation decisions, learning credit, and the inputs to
the archive fitness calculation. The sparse `tape` array lists sorted
`[address, byte]` pairs for nonzero bytes. Every unlisted valid address holds
zero. The tape is a final snapshot, with no invented intermediate frames.
Banked copies describe VM events, while offspring describe independent grid
evaluations. With no branch trials the inspector shows the rate as unavailable.
Lyapunov divergence and learned coordinates are outside this recording schema.

## Browser evidence

The [Observatory workflow](../../.github/workflows/lineage-observatory.yml) publishes
the built HTML, reference and alternate recordings, screenshots, and browser
reports together. The automation uses desktop Chromium and WebKit with the
iPhone 13 viewport and touch profile. It checks offline loading, both plot
views, first and last events, keyboard controls, touch taps, ancestry and best
selection, tape display, filtering, reduced-motion pause, JSON download and
reload, and switching recordings. Both engines also select every outcome and
seed, compare all three displayed readings for each VM endpoint to the raw
paths, and exercise early halts, missing evidence, rejected imports and resume
from an exported selection. Each report includes the recording revision, file
sizes in bytes and a single local load time from navigation through two
animation frames, including validation. Timings depend on the test machine.
After the counterfactual build above, run

```sh
python -m pip install playwright==1.62.0
python -m playwright install chromium webkit
python3 chaosbf/src/lineage_observatory.py record --seed 7 --offspring 24 --steps 60 --output results/second.json
python3 chaosbf/src/counterfactual.py run results/second.json --child 4 --pairs 3 --output results/alternate.json
for browser in chromium webkit; do
  python3 chaosbf/tests/check_observatory_browser.py --browser "$browser" \
    --html results/observatory.html --recording results/reference.json \
    --experiment results/counterfactual.json --alternate-pairs results/alternate.json \
    --secondary results/second.json --output results/visual
done
```

For physical iPhone Safari verification, open the standalone HTML on the device,
switch to airplane mode, and repeat the first/last scrub, point tap, drag,
two-finger pinch, pause and JSON export/import checks. Confirm the page fits
portrait width and works with Reduce Motion enabled. WebKit's automated iPhone
profile covers engine and layout behavior. Physical Safari file handling,
gesture behavior and OS integration require a device check.
