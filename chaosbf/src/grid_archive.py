"""Read-only legacy inspection and versioned grid archive I/O."""

from collections import Counter
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

ARCHIVE_VERSION = 3


@dataclass(frozen=True)
class ArchiveInspection:
    data: dict
    diagnostics: tuple[str, ...] = ()

    def champions(self):
        """Yield (cell coordinates, saved champion) where the file identifies one."""
        if self.data.get('schema_version') != ARCHIVE_VERSION and 'elites' in self.data:
            for cell, record in self.data['elites'].items():
                yield cell, record
            return
        by_id = {record['evaluation_id']: record for record in self.data.get('evaluations', [])}
        for leaf in self.data.get('leaves', []):
            if leaf.get('champion_id') in by_id:
                yield leaf['cell_id'], by_id[leaf['champion_id']]


def validate_archive(data):
    """Validate v3 archives before their measurements are used."""
    import math
    from grid_contracts import GRID_FEATURE_VERSION, LATENT_AXES, MANUAL_AXES
    from chaosbf_v3 import _COST_POLICIES, FITNESS_VERSION
    from aurora import MODEL_VERSION, STATE_FEATURE_ORDER, validate_training

    def fail(path, detail):
        raise ValueError(f"{path}: {detail}")

    def field(obj, key, path):
        if not isinstance(obj, dict) or key not in obj:
            fail(path + "." + key, "required field is missing")
        return obj[key]

    def integer(value, path, minimum=0):
        if type(value) is not int or value < minimum:
            fail(path, f"expected an integer >= {minimum}")
        return value

    def finite(value, path):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            fail(path, "expected a finite number")
        return value

    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != ARCHIVE_VERSION:
        fail("schema_version", "unsupported archive version")
    if "elites" in data:
        fail("elites", "legacy champions cannot coexist with v3 leaves")
    runner = field(data, "runner", "archive")
    if runner not in ("zoom_grid", "fixed_grid"):
        fail("runner", "unsupported grid runner")
    contract = field(data, "contract", "archive")
    for name, expected in (("fitness_version", FITNESS_VERSION), ("feature_version", GRID_FEATURE_VERSION)):
        actual = field(contract, name, "contract")
        if type(actual) is not int or actual != expected:
            fail("contract." + name, "unsupported version")
    policy = field(contract, "cost_policy", "contract")
    if type(policy) is not int or policy not in _COST_POLICIES:
        fail("contract.cost_policy", "unsupported version")
    options = field(contract, "vm_options", "contract")
    for name in ("use_pid", "use_variance_shaping", "grammar_aware"):
        if type(field(options, name, "contract.vm_options")) is not bool:
            fail("contract.vm_options." + name, "expected boolean")
    if "use_metropolis" in options and type(options["use_metropolis"]) is not bool:
        fail("contract.vm_options.use_metropolis", "expected boolean")

    model = field(contract, "model", "contract")
    if model is not None:
        if not isinstance(model, dict):
            fail("contract.model", "expected a model reference")
        try:
            validate_training(model.get("training"))
        except ValueError as exc:
            fail("contract.model.training", str(exc))
        for key, value in (("version", MODEL_VERSION), ("latent_dim", 2), ("state_features", 10),
                           ("is_trained", True), ("transform", "aurora_raw_v1"),
                           ("architecture", "dense_relu_dense"),
                           ("feature_order", ["output_tail_bytes", *STATE_FEATURE_ORDER])):
            if model.get(key) != value or (isinstance(value, bool) and type(model.get(key)) is not bool):
                fail("contract.model." + key, "incompatible model metadata")
        trace = integer(model.get("trace_length"), "contract.model.trace_length", 1)
        if model.get("input_dim") != trace + 10:
            fail("contract.model.input_dim", "incompatible feature dimensions")
        integer(model.get("hidden_dim"), "contract.model.hidden_dim", 1)
        digest = model.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            fail("contract.model.sha256", "expected a SHA-256 identity")
    axes = MANUAL_AXES + (LATENT_AXES if model is not None else ())
    config = field(data, "config", "archive")
    integer(field(config, "seed", "config"), "config.seed")
    # The earliest v3 writers predate both run budgets and the gate option.
    if "run_budgets" in config and "use_metropolis" not in options:
        fail("contract.vm_options.use_metropolis", "required for runs with budget metadata")
    if field(config, "axes", "config") != list(axes):
        fail("config.axes", "incompatible feature ordering")
    if field(config, "axis_bounds", "config") not in ([-3.0, 3.0], (-3.0, 3.0)):
        fail("config.axis_bounds", "unsupported axis bounds")
    steps = integer(field(config, "steps_per_eval", "config"), "config.steps_per_eval", 1)
    bins_field = "initial_bins" if runner == "zoom_grid" else "bins_per_dim"
    bins = integer(field(config, bins_field, "config"), "config." + bins_field, 1)
    depth = integer(field(config, "max_depth", "config"), "config.max_depth") if runner == "zoom_grid" else 0
    if runner == "zoom_grid" and integer(field(config, "n_dims", "config"), "config.n_dims") != len(axes):
        fail("config.n_dims", "does not match axes")
    norm = config.get("normalization") if runner == "fixed_grid" else None
    if norm is not None:
        if not isinstance(norm, dict) or norm.get("version") != 1 or norm.get("kind") != "population_zscore":
            fail("config.normalization", "unsupported normalization")
        integer(norm.get("samples"), "config.normalization.samples", 2)
        for key in ("mean", "scale"):
            vals = field(norm, key, "config.normalization")
            if not isinstance(vals, list) or len(vals) != len(axes):
                fail("config.normalization." + key, "incorrect dimensions")
            for i, val in enumerate(vals):
                finite(val, f"config.normalization.{key}[{i}]")
                if key == "scale" and val <= 0:
                    fail(f"config.normalization.scale[{i}]", "must be positive")

    records = field(data, "evaluations", "archive")
    leaves = field(data, "leaves", "archive")
    stats = field(data, "stats", "archive")
    if not isinstance(records, list) or not isinstance(leaves, list):
        fail("evaluations", "evaluations and leaves must be arrays")
    if integer(field(stats, "evaluations", "stats"), "stats.evaluations") != len(records):
        fail("stats.evaluations", "does not match evaluation count")
    founders = 0
    for i, record in enumerate(records):
        path = f"evaluations[{i}]"
        if integer(field(record, "evaluation_id", path), path + ".evaluation_id") != i:
            fail(path + ".evaluation_id", "must match evaluation order")
        ticks = integer(field(record, "vm_ticks", path), path + ".vm_ticks")
        if ticks > steps:
            fail(path + ".vm_ticks", "exceeds steps_per_eval")
        for key in ("fitness", "initial_energy", "initial_temperature"):
            finite(field(record, key, path), path + "." + key)
        if not isinstance(field(record, "genome", path), str):
            fail(path + ".genome", "expected string")
        descriptors = field(record, "descriptors", path)
        if not isinstance(descriptors, (list, tuple)) or len(descriptors) != len(axes):
            fail(path + ".descriptors", "incorrect dimensions")
        for j, value in enumerate(descriptors):
            finite(value, f"{path}.descriptors[{j}]")
        if descriptors[1] != 2 * record["fitness"] - 1:
            fail(path + ".fitness", "inconsistent with descriptors[1]")
        parent = field(record, "parent_id", path)
        family = integer(field(record, "family", path), path + ".family")
        if parent is None:
            founders += 1
            if family != i:
                fail(path + ".family", "founder family must equal its ID")
        elif type(parent) is not int or parent < 0 or parent >= i or records[parent].get("family") != family:
            fail(path + ".parent_id", "must reference an earlier evaluation in the same family")
    if integer(field(stats, "offspring_evaluations", "stats"), "stats.offspring_evaluations") != len(records) - founders:
        fail("stats.offspring_evaluations", "does not match recorded lineage")
    if integer(field(stats, "vm_ticks", "stats"), "stats.vm_ticks") != sum(r["vm_ticks"] for r in records):
        fail("stats.vm_ticks", "does not equal recorded VM ticks")

    budgets = config.get("run_budgets")
    if budgets is not None:
        if not isinstance(budgets, list):
            fail("config.run_budgets", "expected a list")
        previous_end = 0
        for index, budget in enumerate(budgets):
            path = f"config.run_budgets[{index}]"
            start = integer(field(budget, "start_evaluation", path), path + ".start_evaluation")
            end = integer(field(budget, "end_evaluation", path), path + ".end_evaluation")
            start_ticks = integer(field(budget, "start_ticks", path), path + ".start_ticks")
            end_ticks = integer(field(budget, "end_ticks", path), path + ".end_ticks")
            tick_budget = field(budget, "tick_budget", path)
            if not previous_end <= start <= end <= len(records):
                fail(path, "inconsistent run boundaries")
            if start_ticks != sum(record["vm_ticks"] for record in records[:start]):
                fail(path + ".start_ticks", "does not match preceding evaluations")
            elapsed = sum(record["vm_ticks"] for record in records[start:end])
            if end_ticks - start_ticks != elapsed:
                fail(path + ".end_ticks", "does not match run evaluations")
            if tick_budget is not None:
                integer(tick_budget, path + ".tick_budget", 1)
                if elapsed != tick_budget or end == start:
                    fail(path + ".tick_budget", "does not match spent ticks")
                final = records[end - 1]["vm_ticks"]
                if final > min(steps, tick_budget - (elapsed - final)):
                    fail(path + ".tick_budget", "final evaluation exceeds remaining ticks")
            previous_end = end
    cells, membership = set(), Counter()
    for index, leaf in enumerate(leaves):
        path = f"leaves[{index}]"
        coordinates = field(leaf, "cell_id", path)
        if not isinstance(coordinates, (list, tuple)) or not 1 <= len(coordinates) <= depth + 1:
            fail(path + ".cell_id", "invalid path depth")
        cell = []
        for level, coordinate in enumerate(coordinates):
            if not isinstance(coordinate, (list, tuple)) or len(coordinate) != len(axes):
                fail(path + ".cell_id", "incorrect coordinate dimensions")
            for value in coordinate:
                if type(value) is not int or not 0 <= value < (bins if level == 0 else 2):
                    fail(path + ".cell_id", "coordinate is outside the grid")
            cell.append(tuple(coordinate))
        cell = tuple(cell)
        if runner == "zoom_grid":
            import numpy as np
            edges = np.linspace(-3.0, 3.0, bins + 1)
            lower = [float(edges[c]) for c in cell[0]]
            upper = [float(edges[c + 1]) for c in cell[0]]
            for bits in cell[1:]:
                midpoint = [(l + h) / 2 for l, h in zip(lower, upper)]
                lower = [m if bit else l for l, m, bit in zip(lower, midpoint, bits)]
                upper = [h if bit else m for h, m, bit in zip(upper, midpoint, bits)]
            bounds = field(leaf, "bounds", path)
            if (not isinstance(bounds, list) or len(bounds) != len(axes)
                    or any(not isinstance(bound, (list, tuple)) or len(bound) != 2 for bound in bounds)):
                fail(path + ".bounds", "incorrect dimensions")
            for axis, bound in enumerate(bounds):
                for side, expected in enumerate((lower[axis], upper[axis])):
                    actual = finite(bound[side], f"{path}.bounds[{axis}][{side}]")
                    if actual != expected:
                        fail(path + ".bounds", "does not match the cell path")
            if integer(field(leaf, "level", path), path + ".level") != len(cell) - 1:
                fail(path + ".level", "does not match path depth")
        if cell in cells or any(cell[:n] in cells for n in range(1, len(cell))):
            fail(path + ".cell_id", "duplicate or overlapping cell")
        cells.add(cell)
        ids = field(leaf, "evaluation_ids", path)
        if not isinstance(ids, list) or not ids:
            fail(path + ".evaluation_ids", "cell must contain evaluations")
        for rid in ids:
            if type(rid) is not int or not 0 <= rid < len(records):
                fail(path + ".evaluation_ids", "unknown evaluation")
            point = list(records[rid]["descriptors"])
            if norm:
                point = [(x - mean) / scale for x, mean, scale in zip(point, norm["mean"], norm["scale"])]
            point = [max(-3.0, min(3.0, x)) for x in point]
            if runner == "zoom_grid":
                import numpy as np
                coarse = tuple(int(value) for value in np.searchsorted(
                    np.linspace(-3.0, 3.0, bins + 1)[1:-1], point, side="right"))
            else:
                coarse = tuple(min(bins - 1, int((x + 3.0) / 6.0 * bins)) for x in point)
            if coarse != cell[0]:
                fail(path + ".cell_id", f"does not contain evaluations[{rid}]")
            if runner == "zoom_grid":
                low = [float(edges[c]) for c in coarse]
                high = [float(edges[c + 1]) for c in coarse]
            else:
                low = [-3 + c * 6 / bins for c in coarse]
                high = [-3 + (c + 1) * 6 / bins for c in coarse]
            for bits in cell[1:]:
                middle = [(l + h) / 2 for l, h in zip(low, high)]
                actual = tuple(int(x >= m) for x, m in zip(point, middle))
                if actual != bits:
                    fail(path + ".cell_id", f"does not contain evaluations[{rid}]")
                low = [m if bit else l for l, m, bit in zip(low, middle, bits)]
                high = [h if bit else m for h, m, bit in zip(high, middle, bits)]
        champion = integer(field(leaf, "champion_id", path), path + ".champion_id")
        if champion != min(ids, key=lambda rid: (-records[rid]["fitness"], rid)):
            fail(path + ".champion_id", "does not match the deterministic champion")
        if "best_fitness" in leaf:
            best = finite(leaf["best_fitness"], path + ".best_fitness")
            if best != records[champion]["fitness"]:
                fail(path + ".best_fitness", "does not match the champion fitness")
        if "n_elites" in leaf and integer(leaf["n_elites"], path + ".n_elites") != 1:
            fail(path + ".n_elites", "expected one champion per occupied cell")
        membership.update(ids)
    if membership != Counter(range(len(records))):
        fail("leaves", "each evaluation must belong to exactly one cell")
    if any(cell[:n] in cells for cell in cells for n in range(1, len(cell))):
        fail("leaves", "overlapping ancestor and descendant cells")
    if runner == "zoom_grid":
        for name in ("n_leaves", "n_elites"):
            if name in stats and integer(stats[name], "stats." + name) != len(leaves):
                fail("stats." + name, "does not match occupied leaf count")
        coarse_count = len({cell[0] for cell in cells})
        if integer(field(stats, "occupied_coarse_bins", "stats"), "stats.occupied_coarse_bins") != coarse_count:
            fail("stats.occupied_coarse_bins", "does not match occupied coarse bins")
        if integer(field(stats, "occupied_adaptive_leaves", "stats"), "stats.occupied_adaptive_leaves") != len(leaves):
            fail("stats.occupied_adaptive_leaves", "does not match leaf count")
        splits = {cell[:n] for cell in cells for n in range(1, len(cell))}
        if integer(field(stats, "subdivisions", "stats"), "stats.subdivisions") != len(splits):
            fail("stats.subdivisions", "does not match subdivision paths")
        capacity = bins ** len(axes)
        if integer(field(stats, "logical_coarse_capacity", "stats"), "stats.logical_coarse_capacity") != capacity:
            fail("stats.logical_coarse_capacity", "incorrect coarse capacity")
        if integer(field(stats, "logical_leaf_capacity", "stats"), "stats.logical_leaf_capacity") != capacity + len(splits) * (2 ** len(axes) - 1):
            fail("stats.logical_leaf_capacity", "incorrect leaf capacity")
    else:
        if integer(field(stats, "grid_size", "stats"), "stats.grid_size") != len(leaves):
            fail("stats.grid_size", "does not match cells")
        if integer(field(stats, "logical_cell_capacity", "stats"), "stats.logical_cell_capacity") != bins ** len(axes):
            fail("stats.logical_cell_capacity", "incorrect capacity")


def read_archive(filepath, *, expected_model=None):
    """Read a saved archive without rebinning, rescoring or loading any model.

    Pass a model reference from a validated encoder to check identity before reuse.
    """
    data = json.loads(Path(filepath).read_text(encoding='utf-8'))
    version = data.get('schema_version')
    if version == ARCHIVE_VERSION:
        try:
            validate_archive(data)
        except KeyError as exc:
            raise ValueError(f"Archive is missing required field {exc}.") from exc
        if expected_model is not None and expected_model != data['contract']['model']:
            raise ValueError("Archive model reference does not match the supplied encoder.")
        return ArchiveInspection(data)
    if (version not in (None, 1, 2)
            or not ('leaves' in data or 'elites' in data)):
        raise ValueError(f"Unsupported grid archive schema: {version!r}.")
    if expected_model is not None:
        raise ValueError("Legacy archive has no verifiable model reference.")
    missing = ['fitness_version', 'feature_version', 'cost_policy', 'model identity',
               'initial energy and temperature']
    if not data.get('evaluations'):
        missing.extend(['evaluation history', 'parentage'])
        if 'elites' not in data:
            missing.append('champion IDs')
    return ArchiveInspection(data, tuple(f"Legacy archive lacks {field}." for field in missing))


def write_archive(filepath, data):
    """Validate and replace an archive after writing it successfully."""
    validate_archive(data)
    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=target.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        with temporary.open('w', encoding='utf-8') as output:
            json.dump(data, output, indent=2, allow_nan=False)
            output.write('\n')
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
