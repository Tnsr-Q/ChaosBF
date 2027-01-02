"""Independent numerical checks and reproducible paired ablation for temporal AURORA."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aurora import AURORADescriptors, TinyAutoencoder, WEIGHTS, info_nce
from grid_archive import read_archive
from temporal_pairs import build_dataset
from trajectory import read_trajectory, record_trajectories
from zoom_grid_map_elites import ZoomGridMAPElites


def fixture():
    model = TinyAutoencoder(3, hidden_dim=4, seed=1)
    model.b_enc1 += 0.1
    model.b_dec1 += 0.2
    x = np.random.default_rng(246).normal(size=(6, 3))
    # Index 0 serves as both anchor and positive. Negative 4 occurs twice.
    return model, x, ((0, 1, (3, 4)), (2, 0, (1, 5)), (3, 0, (2, 4)))


def finite_differences():
    model, x, pairs = fixture()
    latent = model.encode(x)
    margin = min(abs(x @ model.W_enc1 + model.b_enc1).min(),
                 abs(latent @ model.W_dec1 + model.b_dec1).min())
    if margin < 1e-3 or np.linalg.norm(latent, axis=1).min() < 1e-3:
        raise ValueError("Fixture too close to an activation or normalization boundary")
    metrics, analytical = model.gradients(x, pairs=pairs)

    def reference():
        z, reconstruction = model.forward(x)
        directions = z / np.linalg.norm(z, axis=1, keepdims=True)
        losses = []
        for a, p, negatives in pairs:
            logits = directions[[p, *negatives]] @ directions[a] / 0.1
            losses.append(np.logaddexp.reduce(logits) - logits[0])
        return np.mean((x - reconstruction)**2) + 0.1 * np.mean(losses)

    np.testing.assert_allclose(reference(), metrics["loss"], atol=1e-12, rtol=0)
    report = {}
    for key in WEIGHTS:
        param = getattr(model, key)
        numeric = np.empty_like(param)
        step = 1e-6
        for index in np.ndindex(param.shape):
            initial = param[index]
            param[index] = initial + step
            upper = reference()
            param[index] = initial - step
            lower = reference()
            param[index] = initial
            numeric[index] = (upper - lower) / (2 * step)
        absolute = abs(numeric - analytical[key])
        relative = absolute / np.maximum(1e-15, abs(numeric) + abs(analytical[key]))
        if not ((absolute <= 1e-7) | (relative <= 1e-4)).all():
            raise AssertionError(f"gradient mismatch for {key}")
        report[key] = {"parameters": int(param.size), "max_absolute": float(absolute.max()),
                       "max_relative": float(relative.max())}
    return report


def collection(folder):
    path = folder / "training.jsonl"
    genomes = ["+.", ">>+.", "{:};..", ".++.", ":>.+<", "+:.+", "*+?.", ">+.<.", "?.+"]
    with record_trajectories(path, run_id="ablation-44", stride=10) as recorder:
        AURORADescriptors(seed=0).collect_training_data(
            genomes, steps=40, verbose=False, recorder=recorder)
    return path, build_dataset(read_trajectory(path), seed=0, strict=True)


def temporal_margin(data, ids, z):
    """Compare adjacent-tick cosine to same-target-tick cosine in other genomes."""
    unit = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
    by_tick = {}
    for i in ids:
        by_tick.setdefault(data.row_ids[i][3], []).append(i)
    margins = []
    for i, j in zip(ids, ids[1:]):
        left, right = data.row_ids[i], data.row_ids[j]
        if left[:3] == right[:3] and right[3] - left[3] == data.stride:
            others = [k for k in by_tick[right[3]] if data.genomes[k] != data.genomes[i]]
            if others:
                margins.append(unit[i] @ unit[j] - np.mean(unit[others] @ unit[i]))
    return {"adjacent_pairs": len(margins), "mean_cosine_margin": float(np.mean(margins))}


def ablation(folder):
    _, data = collection(folder)
    initial = AURORADescriptors(seed=0)
    indices, pairs = next(data.batches(8))
    control = deepcopy(initial.ae)
    control.train_step(data.X[indices])
    report = {"seed": 0, "first_batch": indices.tolist(), "row_ids": data.row_ids, "pairs": data.pairs,
              "held_out_indices": data.held_out_indices.tolist()}
    for alpha in (0.0, 0.1):
        step = deepcopy(initial.ae)
        metrics = step.train_batch(data.X[indices], features=data.X, pairs=pairs, alpha=alpha)
        delta = {k: float(np.linalg.norm(getattr(step, k) - getattr(control, k))) for k in WEIGHTS}
        model = deepcopy(initial)
        log = model.train_temporal(data, epochs=5, batch_size=8, alpha=alpha)
        batches = [row["indices"] for row in log["batches"]]
        if alpha == 0:
            report["batches"] = batches
            baseline = deepcopy(control)
            for batch in batches[1:]:
                baseline.train_step(data.X[batch])
            for key in WEIGHTS:
                np.testing.assert_array_equal(getattr(model.ae, key), getattr(baseline, key))
        elif batches != report["batches"]:
            raise AssertionError("Ablation changed the minibatches")
        result = {"step_delta_vs_reconstruction": delta, "first_step": metrics,
                  "model_sha256": log["model_sha256"], "training": log["training"]}
        z, reconstruction = model.ae.forward(data.X)
        for split, ids in (("train", data.train_indices), ("held_out", data.held_out_indices)):
            result[split] = {"rows": len(ids), "mse": float(np.mean((data.X[ids] - reconstruction[ids])**2)),
                             "latent_std": z[ids].std(axis=0).tolist(),
                             **temporal_margin(data, ids, z)}
        report[str(alpha)] = result
    return report


class TemporalTraining(unittest.TestCase):
    def test_gradient_check_repeated_indices_and_disconnection(self):
        finite_differences()

        def disconnected(*args):
            loss, grad, n = info_nce(*args)
            return loss, np.zeros_like(grad), n

        with patch("aurora.info_nce", disconnected), self.assertRaisesRegex(AssertionError, "enc"):
            finite_differences()

    def test_equal_logits_zero_vectors_and_small_temperature(self):
        pairs = [(0, 1, (2, 3, 4)), (1, 2, ())]
        for z in (np.zeros((5, 2)), np.tile([1., 0.], (5, 1))):
            loss, grad, n = info_nce(z, pairs, 1e-10)
            self.assertEqual(n, 1)
            self.assertAlmostEqual(loss, np.log(4))
            np.testing.assert_allclose(grad, 0, atol=1e-10)
        z = np.array([[0., 0.], [2., 3.], [-1., 0.], [3., 7.], [0., 0.]])
        loss, grad, _ = info_nce(z, [(1, 2, (0, 3, 4)), *pairs], 1e-10)
        self.assertTrue(np.isfinite(grad).all() and np.isfinite(loss))
        self.assertGreater(loss, 1e6)
        self.assertGreater(np.linalg.norm(grad[0]), 0)
        self.assertEqual(info_nce(z, [(1, 2, ())])[0], 0)

    def test_reject_invalid_or_nonfinite_before_update(self):
        model, x, pairs = fixture()
        before = deepcopy(model)
        for argument in (dict(alpha=-1), dict(alpha=True), dict(alpha=np.nan), dict(alpha=np.inf),
                         dict(tau=-1), dict(tau=0), dict(tau=False), dict(tau=np.inf), dict(tau=np.nan)):
            with self.subTest(argument=argument), self.assertRaises(ValueError):
                model.train_batch(x, pairs=pairs, **argument)
        for bad_rate in (-1., np.inf, 1.79e308):
            model.lr = bad_rate
            with self.assertRaises(ValueError):
                model.train_batch(x, pairs=pairs, alpha=10.0)
        for key in WEIGHTS:
            np.testing.assert_array_equal(getattr(model, key), getattr(before, key))

    def test_fixed_minibatch_ablation(self):
        with TemporaryDirectory() as tmp:
            report = ablation(Path(tmp))
        zero = report["0.0"]["step_delta_vs_reconstruction"]
        joint = report["0.1"]["step_delta_vs_reconstruction"]
        for key in WEIGHTS:
            self.assertEqual(zero[key], 0)
            if "enc" in key:
                self.assertGreater(joint[key], 1e-8)
            else:
                self.assertEqual(joint[key], 0)

    def test_cli_frozen_round_trip_and_grid_contract(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            sidecar, data = collection(folder)
            path = folder / "joint.npz"
            subprocess.run([sys.executable, str(ROOT / "src/aurora.py"), "--seed", "0",
                            "--temporal", str(sidecar), "--strict-contrastive", "--alpha", "0.15",
                            "--tau", "0.2", "--epochs", "1", "--batch-size", "8", "--output", str(path)],
                           cwd=tmp, capture_output=True, check=True)
            target = AURORADescriptors(seed=0)
            expected = target.train_temporal(data, epochs=1, batch_size=8, alpha=0.15, tau=0.2)
            log = json.loads((folder / "joint_training.json").read_text())
            self.assertEqual(expected, log)
            self.assertEqual(sum(r["usable_pairs"] for r in log["batches"]), len(data.pairs))
            restored = AURORADescriptors(seed=10)
            restored.load(path)
            frozen = restored.frozen_snapshot()
            self.assertEqual(frozen.reference(), target.reference())
            encoded = frozen.ae.encode(data.X)
            np.testing.assert_array_equal(encoded, target.ae.encode(data.X))
            self.assertTrue(np.isfinite(encoded).all())
            self.assertFalse(frozen.ae.W_enc1.flags.writeable)
            grid = ZoomGridMAPElites(n_dims=6, model_path=path, seed=0, steps_per_eval=20)
            grid.run(["+.", "++."], iterations=1, verbose=False)
            grid.export_grid(folder / "run.json")
            read_archive(folder / "run.json", expected_model=target.reference())
            metadata = folder / "joint_metadata.json"
            changed = json.loads(metadata.read_text())
            changed["training"]["alpha"] = 0
            metadata.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "sha256"):
                restored.load(path)
            self.assertEqual(restored.reference(), target.reference())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if args.evidence:
        with TemporaryDirectory() as tmp:
            report = {"gradients": finite_differences(), "ablation": ablation(Path(tmp))}
        args.evidence.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    else:
        unittest.main()
