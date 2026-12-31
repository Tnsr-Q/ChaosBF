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
        if 'elites' in self.data:
            for cell, record in self.data['elites'].items():
                yield cell, record
            return
        by_id = {record['evaluation_id']: record for record in self.data.get('evaluations', [])}
        for leaf in self.data.get('leaves', []):
            if leaf.get('champion_id') in by_id:
                yield leaf['cell_id'], by_id[leaf['champion_id']]


def validate_archive(data):
    """Validate the current archive contract and its evaluation references."""
    if data.get('schema_version') != ARCHIVE_VERSION:
        raise ValueError("Unsupported grid archive version.")
    from grid_contracts import GRID_FEATURE_VERSION, LATENT_AXES, MANUAL_AXES
    from chaosbf_v3 import COST_POLICY, FITNESS_VERSION

    contract = data['contract']
    expected = {'fitness_version': FITNESS_VERSION, 'feature_version': GRID_FEATURE_VERSION,
                'cost_policy': COST_POLICY}
    for field, value in expected.items():
        if contract.get(field) != value:
            raise ValueError(f"Missing or incompatible archive contract field: {field}.")
    model = contract['model']
    axes = MANUAL_AXES + (LATENT_AXES if model is not None else ())
    if data['config']['axes'] != list(axes):
        raise ValueError("Archive axes do not match its feature and model contract.")
    if model is not None:
        from aurora import MODEL_VERSION
        if (model.get('version') != MODEL_VERSION or model.get('latent_dim') != 2
                or not model.get('sha256') or model.get('is_trained') is not True):
            raise ValueError("Missing or incompatible archive model reference.")

    records = data['evaluations']
    by_id = {record['evaluation_id']: record for record in records}
    if set(by_id) != set(range(len(records))) or len(records) != data['stats']['evaluations']:
        raise ValueError("Archive evaluation IDs or count are inconsistent.")
    for record in records:
        parent = record['parent_id']
        values = [record['initial_energy'], record['initial_temperature'], record['fitness'],
                  *record['descriptors']]
        if len(record['descriptors']) != len(axes) or not all(map(isfinite, values)):
            raise ValueError("Evaluation has nonfinite values or mismatched descriptor dimensions.")
        if parent is None:
            valid_family = record['family'] == record['evaluation_id']
        else:
            valid_family = (parent in by_id and parent < record['evaluation_id']
                            and by_id[parent]['family'] == record['family'])
        if not valid_family:
            raise ValueError("Archive contains an invalid parent or family reference.")
    cell_ids = set()
    membership = Counter()
    for leaf in data['leaves']:
        cell = tuple(tuple(coordinate) for coordinate in leaf['cell_id'])
        if (not cell or cell in cell_ids
                or any(len(coordinate) != len(axes) for coordinate in cell)):
            raise ValueError("Archive contains duplicate or invalid cell coordinates.")
        cell_ids.add(cell)
        ids = leaf['evaluation_ids']
        if not ids or any(key not in by_id for key in ids):
            raise ValueError("Archive cell references an unknown or missing evaluation.")
        if leaf['champion_id'] != min(ids, key=lambda key: (-by_id[key]['fitness'], key)):
            raise ValueError("Archive cell champion does not match its evaluations.")
        membership.update(ids)
    if membership != Counter(by_id.keys()):
        raise ValueError("Every evaluation must belong to exactly one archive cell.")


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
