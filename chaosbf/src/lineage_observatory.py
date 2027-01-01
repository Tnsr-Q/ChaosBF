#!/usr/bin/env python3
"""Record, verify and build offline replays of the ChaosBF zoom grid."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import platform
import subprocess
import zlib
from tempfile import NamedTemporaryFile

import numpy as np

from grid_archive import validate_archive
from zoom_grid_map_elites import ZoomGridMAPElites
from chaosbf_v3 import COST_POLICY
from trajectory import add_trajectory_arguments, record_trajectories

SOURCE = Path(__file__).resolve().parent
TEMPLATE = SOURCE / "observatory"
SCHEMA_VERSION = 1
KIND = "chaosbf_lineage"
FOUNDERS = (
    "++[>+<-].>{+.:;}.?*.",
    ":+[>+<-];.>.<{+}.?=",
    "{?}{.}{?}^=v=.>:;..",
    "*=@=:{;}.>+.?.<+:.",
)


@dataclass(frozen=True)
class RunConfig:
    seed: int = 42
    offspring: int = 1800
    energy: float = 320.0
    temperature: float = 0.65
    steps: int = 360
    bins: int = 8
    depth: int = 4
    occupancy_threshold: int = 10
    improvement_delta: float = 0.1
    use_metropolis: bool = True
    founders: tuple[str, ...] = FOUNDERS
    cost_policy: int = COST_POLICY


def canonical_json(recording):
    return json.dumps(recording, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n"


def provenance():
    digest = sha256()
    for name in ("lineage_observatory.py", "zoom_grid_map_elites.py", "grid_contracts.py",
                 "chaosbf_v3.py", "rng_streams.py"):
        digest.update(name.encode() + b"\0" + (SOURCE / name).read_bytes() + b"\0")
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {"revision": revision, "source_sha256": digest.hexdigest(),
            "python": platform.python_version(), "numpy": np.__version__,
            "zlib": zlib.ZLIB_RUNTIME_VERSION}


def record_run(config, *, recorder=None):
    if (not config.founders or any(not genome for genome in config.founders)
            or not isfinite(config.energy) or config.energy <= 0
            or not isfinite(config.temperature) or config.temperature <= 0
            or config.seed < 0 or config.seed > 2**53 - 1):
        raise ValueError("Use nonempty founders, finite positive energy and temperature, and a safe nonnegative seed.")

    observations = []
    pending_vm = None

    def capture_vm(vm, stats):
        nonlocal pending_vm
        pending_vm = {
            "code": "".join(vm.code),
            "tape_size": len(vm.M),
            "tape": [(address, byte) for address, byte in enumerate(vm.M) if byte],
            "pointer": vm.p,
            "energy": stats["energy"],
            "temperature": stats["temperature"],
            "entropy": stats["entropy"],
            "branch_trials": stats["branch_trials"],
            "branch_hits": stats["branch_hits"],
            "copies_banked": stats["replications"],
            "mutation_accepts": stats["metropolis_accepts"],
            "mutation_rejects": stats["metropolis_rejects"],
            "learning_credit": stats["learning_credit_total"],
            "write_energy_credit": stats["write_energy_credit"],
            "write_energy_debit": stats["write_energy_debit"],
            "complexity_ema": stats["dK_dt_ema"],
            "energy_window_used": vm.E_window_used,
            "energy_window_ticks": vm.E_window_steps,
        }

    def capture_admission(event, path, champion):
        nonlocal pending_vm
        observations.append({"evaluation_id": event.evaluation_id, "admission_cell": path,
                             "champion_on_admission": champion, "vm": pending_vm})
        pending_vm = None

    search = ZoomGridMAPElites(
        initial_bins=config.bins, max_depth=config.depth, steps_per_eval=config.steps,
        occupancy_threshold=config.occupancy_threshold, improvement_delta=config.improvement_delta,
        seed=config.seed, use_metropolis=config.use_metropolis, observe_vm=capture_vm,
        cost_policy=config.cost_policy,
        observe_admission=capture_admission, recorder=recorder,
    )
    search.run(list(config.founders), iterations=config.offspring, E=config.energy,
               T=config.temperature, verbose=False)
    recording = {"kind": KIND, "schema_version": SCHEMA_VERSION, "provenance": provenance(),
                 "run": asdict(config), "archive": search.archive_data(), "observations": observations}
    validate_recording(recording)
    return recording


def validate_recording(recording):
    """Check the envelope, archive relations, VM counters and tape encoding."""
    if recording.get("kind") != KIND or recording.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported Lineage Observatory recording.")
    archive, run, observations = (recording[k] for k in ("archive", "run", "observations"))
    validate_archive(archive)
    config = archive["config"]
    records = archive["evaluations"]
    founders = run["founders"]
    if (archive["runner"] != "zoom_grid" or archive["contract"]["model"] is not None or not founders
            or len(records) != len(observations) or len(records) != len(founders) + run["offspring"]
            or archive["stats"]["offspring_evaluations"] != run["offspring"]
            or config["seed"] != run["seed"] or config["steps_per_eval"] != run["steps"]
            or config["initial_bins"] != run["bins"] or config["max_depth"] != run["depth"]
            or config["occupancy_threshold"] != run["occupancy_threshold"]
            or config["improvement_delta"] != run["improvement_delta"]
            or archive["contract"]["cost_policy"] != run.get("cost_policy", COST_POLICY)
            or archive["contract"]["vm_options"]["use_metropolis"] is not run["use_metropolis"]):
        raise ValueError("Recording and archive configuration or event counts disagree.")

    # Rebuild admission/split state using the recorded measures. This independently
    # checks that ancestry refers to the archive champion selected at that point.
    measures = iter(records)

    class RecordedGrid(ZoomGridMAPElites):
        def _evaluate(self, genome, E, T):
            event = next(measures)
            return event["fitness"], np.array(event["descriptors"]), event["vm_ticks"]

    search = RecordedGrid(
        seed=run["seed"], initial_bins=run["bins"], max_depth=run["depth"],
        occupancy_threshold=config["occupancy_threshold"], improvement_delta=config["improvement_delta"],
        steps_per_eval=run["steps"], use_metropolis=run["use_metropolis"],
        cost_policy=run.get("cost_policy", COST_POLICY),
    )
    champions = set()
    ticks = 0
    for event_id, (event, observation) in enumerate(zip(records, observations)):
        parent = event["parent_id"]
        if (event["evaluation_id"] != event_id or observation["evaluation_id"] != event_id
                or event["initial_energy"] != run["energy"] or event["initial_temperature"] != run["temperature"]
                or (event_id < len(founders)) != (parent is None)
                or (parent is None and event["genome"] != founders[event_id])
                or (parent is not None and parent not in champions)):
            raise ValueError(f"Invalid evaluation or selected parent at event {event_id}.")
        vm = observation["vm"]
        step_count = event["vm_ticks"]
        tape_size, pointer = vm["tape_size"], vm["pointer"]
        window = vm["energy_window_ticks"]
        if (type(step_count) is not int or not 0 <= step_count <= run["steps"]
                or not isinstance(vm["code"], str) or type(tape_size) is not int or tape_size < 1
                or type(pointer) is not int or not 0 <= pointer < tape_size
                or type(window) is not int or window <= 0
                or vm["energy_window_used"] < 0 or not all(isfinite(vm[field]) for field in (
                    "energy", "temperature", "entropy", "learning_credit", "complexity_ema", "energy_window_used"))
                or any(type(vm[field]) is not int or vm[field] < 0 for field in (
                    "branch_hits", "branch_trials", "copies_banked", "mutation_accepts", "mutation_rejects"))
                or not 0 <= vm["branch_hits"] <= vm["branch_trials"] <= step_count
                or not 0 <= vm["copies_banked"] <= step_count):
            raise ValueError(f"Invalid VM state at event {event_id}.")
        score = vm["complexity_ema"] / max(1.0, vm["energy_window_used"] / window)
        if event["fitness"] != score or event["descriptors"][1] != score * 2 - 1:
            raise ValueError(f"Invalid recorded fitness at event {event_id}.")
        previous = -1
        for address, byte in vm["tape"]:
            if (type(address) is not int or type(byte) is not int
                    or not previous < address < tape_size or not 1 <= byte <= 255):
                raise ValueError(f"Invalid tape byte at event {event_id}.")
            previous = address

        point = search._index_coordinates(event["fitness"], np.array(event["descriptors"]))
        path, _ = search._locate(search._coarse_coords(point), point)
        node = search.leaves.get(path)
        old_champion = node.champion.evaluation_id if node is not None else None
        improved = search.add_to_grid(event["genome"], event["initial_energy"], event["initial_temperature"])
        if (tuple(map(tuple, observation["admission_cell"])) != path
                or observation["champion_on_admission"] is not improved):
            raise ValueError(f"Invalid champion admission at event {event_id}.")
        champions.discard(old_champion)
        if path in search.leaves:
            champions.add(search.leaves[path].champion.evaluation_id)
        else:
            champions.update(node.champion.evaluation_id for leaf, node in search.leaves.items()
                             if leaf[:-1] == path)
        ticks += step_count

    expected_leaves = {path: (leaf.champion.evaluation_id, [event.evaluation_id for event in leaf.history])
                       for path, leaf in search.leaves.items()}
    recorded_leaves = {tuple(map(tuple, leaf["cell_id"])): (leaf["champion_id"], leaf["evaluation_ids"])
                       for leaf in archive["leaves"]}
    if (recorded_leaves != expected_leaves or archive["stats"]["vm_ticks"] != ticks
            or archive["stats"]["improvements"] != search.improvements):
        raise ValueError("Invalid final archive membership, champion or VM tick total.")


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def build_html(recording):
    if recording.get("kind") == "chaosbf_counterfactual":
        # The experiment verifier also replays the embedded lineage.
        from counterfactual import verify
        verify(recording)
    else:
        validate_recording(recording)
    scripts = "\n".join((TEMPLATE / name).read_text(encoding="utf-8")
                        for name in ("evidence.js", "replay.js", "app.js"))
    html = (TEMPLATE / "index.html").read_text(encoding="utf-8")
    # JSON script data is inert, but literal markup could still close its tag.
    payload = json.dumps(canonical_json(recording)).replace("<", "\\u003c")
    for token, content in (("/* STYLES */", (TEMPLATE / "style.css").read_text(encoding="utf-8")),
                           ("/* SCRIPT */", scripts),
                           ("/* RECORDING */", payload)):
        html = html.replace(token, content, 1)
    return html


def main():
    defaults = RunConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record", help="Run the reference search or override its configuration")
    add_trajectory_arguments(record)
    record.add_argument("--output", type=Path, required=True)
    for name in ("seed", "offspring", "energy", "temperature", "steps", "bins", "depth",
                 "occupancy_threshold", "improvement_delta", "cost_policy"):
        default = getattr(defaults, name)
        record.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default)
    record.add_argument("--metropolis", action=argparse.BooleanOptionalAction, default=defaults.use_metropolis)
    record.add_argument("--founder", dest="founders", action="append", default=None,
                        help="Replace the default founders, in supplied order")
    build = commands.add_parser("build", help="Embed a validated lineage or counterfactual recording in one offline HTML file")
    build.add_argument("recording", type=Path)
    build.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify", help="Validate and regenerate a recording for byte comparison")
    verify.add_argument("recording", type=Path)

    args = parser.parse_args()
    try:
        if args.command == "record":
            options = {name: getattr(args, name) for name in asdict(defaults)
                       if name not in ("founders", "use_metropolis")}
            config = RunConfig(**options, founders=tuple(args.founders or defaults.founders),
                               use_metropolis=args.metropolis)
            with record_trajectories(args.trajectory, stride=args.trajectory_stride,
                                     output=args.output) as recorder:
                recording = record_run(config, recorder=recorder)
                write_text(args.output, canonical_json(recording))
            stats = recording["archive"]["stats"]
            print(f"Recorded {stats['evaluations']} evaluations and {stats['vm_ticks']} VM ticks.")
        else:
            recording = json.loads(args.recording.read_text(encoding="utf-8"))
            if args.command == "build":
                write_text(args.output, build_html(recording))
                print(f"Built {args.output}")
            else:
                validate_recording(recording)
                regenerated = record_run(RunConfig(**recording["run"]))
                if canonical_json(regenerated) != canonical_json(recording):
                    raise ValueError("Regenerated recording differs from the supplied recording.")
                print(f"Verified {len(regenerated['observations'])} evaluations against a fresh run.")
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
