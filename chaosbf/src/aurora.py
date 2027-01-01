#!/usr/bin/env python3
"""
AURORA: Learned Behavior Descriptors for ChaosBF

Trains a tiny autoencoder on phenotype traces + state summaries to learn
2 latent behavioral dimensions. These unlock niches that hand-crafted
descriptors cannot see.

Reference: "AURORA: Autonomous Robotic Unsupervised Reinforcement Learning via Autoencoders"
"""

from chaosbf_v3 import COST_POLICY, ChaosBFv3, _COST_POLICIES
from copy import copy, deepcopy
import numpy as np
from typing import List, Tuple, Dict, Optional
import hashlib
import json
from pathlib import Path
from trajectory import add_trajectory_arguments, record_trajectories


MODEL_VERSION = 1
STATE_FEATURE_ORDER = (
    "energy", "temperature", "entropy", "branch_rate", "lambda_volatility",
    "output_complexity", "mutations", "replications", "dS_dt_ema", "dK_dt_ema",
)
WEIGHTS = ("W_enc1", "b_enc1", "W_enc2", "b_enc2", "W_dec1", "b_dec1", "W_dec2", "b_dec2")


class TinyAutoencoder:
    """
    Minimal autoencoder for learning behavioral descriptors.
    
    Architecture:
    - Input: Flattened phenotype trace + state summary
    - Encoder: input -> hidden -> latent (2D)
    - Decoder: latent -> hidden -> output
    """
    
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 2,
        hidden_dim: int = 32,
        learning_rate: float = 0.01,
        seed: Optional[int] = None
    ):
        """Initialize autoencoder."""
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.lr = learning_rate
        
        # Preserve the seeded initialization sequence without reseeding NumPy.
        self.rng = np.random.RandomState(seed)
        
        # Initialize weights (Xavier initialization)
        self.W_enc1 = self.rng.randn(input_dim, hidden_dim) * np.sqrt(2.0 / input_dim)
        self.b_enc1 = np.zeros(hidden_dim)
        
        self.W_enc2 = self.rng.randn(hidden_dim, latent_dim) * np.sqrt(2.0 / hidden_dim)
        self.b_enc2 = np.zeros(latent_dim)
        
        self.W_dec1 = self.rng.randn(latent_dim, hidden_dim) * np.sqrt(2.0 / latent_dim)
        self.b_dec1 = np.zeros(hidden_dim)
        
        self.W_dec2 = self.rng.randn(hidden_dim, input_dim) * np.sqrt(2.0 / hidden_dim)
        self.b_dec2 = np.zeros(input_dim)
        
        # Training history
        self.losses = []
    
    def relu(self, x: np.ndarray) -> np.ndarray:
        """ReLU activation."""
        return np.maximum(0, x)
    
    def relu_grad(self, x: np.ndarray) -> np.ndarray:
        """ReLU gradient."""
        return (x > 0).astype(float)
    
    def encode(self, x: np.ndarray) -> np.ndarray:
        """Encode input to latent space."""
        h1 = self.relu(x @ self.W_enc1 + self.b_enc1)
        z = h1 @ self.W_enc2 + self.b_enc2
        return z
    
    def decode(self, z: np.ndarray) -> np.ndarray:
        """Decode latent to output."""
        h1 = self.relu(z @ self.W_dec1 + self.b_dec1)
        x_recon = h1 @ self.W_dec2 + self.b_dec2
        return x_recon
    
    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Forward pass."""
        z = self.encode(x)
        x_recon = self.decode(z)
        return z, x_recon
    
    def train_step(self, x: np.ndarray) -> float:
        """Single training step with backpropagation."""
        # Forward pass
        h_enc1 = self.relu(x @ self.W_enc1 + self.b_enc1)
        z = h_enc1 @ self.W_enc2 + self.b_enc2
        h_dec1 = self.relu(z @ self.W_dec1 + self.b_dec1)
        x_recon = h_dec1 @ self.W_dec2 + self.b_dec2
        
        # Compute loss (MSE)
        loss = np.mean((x - x_recon) ** 2)
        
        # Backward pass
        # Output layer
        d_x_recon = 2 * (x_recon - x) / x.size
        d_W_dec2 = h_dec1.T @ d_x_recon
        d_b_dec2 = np.sum(d_x_recon, axis=0)
        
        # Decoder hidden layer
        d_h_dec1 = d_x_recon @ self.W_dec2.T
        d_h_dec1 *= self.relu_grad(h_dec1)
        d_W_dec1 = z.T @ d_h_dec1
        d_b_dec1 = np.sum(d_h_dec1, axis=0)
        
        # Latent layer
        d_z = d_h_dec1 @ self.W_dec1.T
        d_W_enc2 = h_enc1.T @ d_z
        d_b_enc2 = np.sum(d_z, axis=0)
        
        # Encoder hidden layer
        d_h_enc1 = d_z @ self.W_enc2.T
        d_h_enc1 *= self.relu_grad(h_enc1)
        d_W_enc1 = x.T @ d_h_enc1
        d_b_enc1 = np.sum(d_h_enc1, axis=0)
        
        # Update weights
        self.W_dec2 -= self.lr * d_W_dec2
        self.b_dec2 -= self.lr * d_b_dec2
        self.W_dec1 -= self.lr * d_W_dec1
        self.b_dec1 -= self.lr * d_b_dec1
        self.W_enc2 -= self.lr * d_W_enc2
        self.b_enc2 -= self.lr * d_b_enc2
        self.W_enc1 -= self.lr * d_W_enc1
        self.b_enc1 -= self.lr * d_b_enc1
        
        return loss
    
    def fit(self, X: np.ndarray, epochs: int = 100, batch_size: int = 32,
            verbose: bool = True, use_contrastive: bool = False,
            contrastive_weight: float = 0.1):
        """Train on reconstruction loss. Contrastive training is deferred to Phase 2."""
        if use_contrastive:
            raise ValueError("Contrastive training is unsupported until Phase 2.")
        if (X.ndim != 2 or X.shape[1] != self.input_dim or not len(X)
                or not np.isfinite(X).all()):
            raise ValueError("Expected nonempty finite training data matching the input dimension.")
        if epochs <= 0 or batch_size <= 0:
            raise ValueError("Epochs and batch size must be positive.")

        for epoch in range(epochs):
            shuffled = X[self.rng.permutation(len(X))]
            epoch_loss = 0.0
            for start in range(0, len(X), batch_size):
                batch = shuffled[start:start + batch_size]
                epoch_loss += self.train_step(batch) * len(batch)

            avg_loss = epoch_loss / len(X)
            self.losses.append(avg_loss)
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}: Loss = {avg_loss:.6f}")

    def save(self, filepath: str):
        """Save model weights."""
        np.savez(
            filepath,
            W_enc1=self.W_enc1, b_enc1=self.b_enc1,
            W_enc2=self.W_enc2, b_enc2=self.b_enc2,
            W_dec1=self.W_dec1, b_dec1=self.b_dec1,
            W_dec2=self.W_dec2, b_dec2=self.b_dec2,
            losses=np.array(self.losses)
        )
        print(f"Saved model to {filepath}")
    
    def load(self, filepath: str):
        """Load model weights."""
        archive = np.load(filepath, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("Expected an AURORA .npz weight archive.")
        with archive as data:
            weights = {name: data[name] for name in WEIGHTS}
            losses = data['losses']
        input_dim, hidden_dim = weights['W_enc1'].shape
        latent_dim = weights['b_enc2'].size
        shapes = {
            'W_enc1': (input_dim, hidden_dim), 'b_enc1': (hidden_dim,),
            'W_enc2': (hidden_dim, latent_dim), 'b_enc2': (latent_dim,),
            'W_dec1': (latent_dim, hidden_dim), 'b_dec1': (hidden_dim,),
            'W_dec2': (hidden_dim, input_dim), 'b_dec2': (input_dim,),
        }
        if (min(input_dim, latent_dim, hidden_dim) < 1 or losses.ndim != 1
                or not np.isfinite(losses).all()
                or any(w.shape != shapes[name] or w.dtype.kind != 'f'
                       or not np.isfinite(w).all() for name, w in weights.items())):
            raise ValueError("Invalid autoencoder weights or training history.")
        self.__dict__.update(weights)
        self.input_dim, self.hidden_dim, self.latent_dim = input_dim, hidden_dim, latent_dim
        self.losses = losses.tolist()


class AURORADescriptors:
    """
    AURORA-style learned behavioral descriptors for ChaosBF.
    
    Extracts phenotype traces + state summaries, trains an autoencoder,
    and uses the 2D latent space as behavioral descriptors.
    """
    
    def __init__(
        self,
        trace_length: int = 50,
        state_features: int = 10,
        latent_dim: int = 2,
        seed: Optional[int] = None
    ):
        """Initialize AURORA descriptor system."""
        self.trace_length = trace_length
        self.state_features = state_features
        self.input_dim = trace_length + state_features
        self.latent_dim = latent_dim
        self.seed = seed
        
        # Initialize autoencoder
        self.ae = TinyAutoencoder(
            input_dim=self.input_dim,
            latent_dim=latent_dim,
            hidden_dim=32,
            learning_rate=0.01,
            seed=seed
        )
        
        self.is_trained = False
        
        # Coverage tracking
        self.latent_samples = []  # Store latent coordinates for coverage analysis
    
    def extract_features(self, cbf: ChaosBFv3) -> np.ndarray:
        """
        Extract features from a ChaosBF run.
        
        Features:
        - Phenotype trace (last N bytes of output, normalized)
        - State summary (E, T, S, λ, volatility, etc.)
        """
        return self.features_from_observation(cbf.O, cbf.get_stats())

    def features_from_observation(self, output, stats):
        """Encode either a live observation or a verified trajectory row."""
        output_bytes = output.encode('latin1', errors='ignore')
        trace = np.zeros(self.trace_length)
        
        if len(output_bytes) > 0:
            for i, byte in enumerate(output_bytes[-self.trace_length:]):
                trace[i] = byte / 255.0  # Normalize to [0, 1]
        
        # State summary
        state = np.array([
            stats['energy'] / 200.0,  # Normalize by typical E0
            stats['temperature'],
            stats['entropy'] / 10.0,  # Normalize by typical max
            stats['branch_rate'] if stats['branch_count'] else -1.0,  # Missing feature
            stats['lambda_volatility'] * 10.0,  # Scale up small values
            stats['output_complexity'] / 100.0,
            stats['mutations'] / 100.0,
            stats['replications'] / 10.0,
            stats['dS_dt_ema'],
            stats['dK_dt_ema']
        ])
        
        # Concatenate
        features = np.concatenate([trace, state])
        return features
    
    def collect_training_data(
        self,
        genomes: List[str],
        E: float = 200.0,
        T: float = 0.5,
        steps: int = 2000,
        verbose: bool = True,
        cost_policy: int = COST_POLICY,
        *, recorder=None,
    ) -> np.ndarray:
        """Collect training data by running genomes."""
        if verbose:
            print(f"Collecting training data from {len(genomes)} genomes...")
        
        if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)) or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        steps = int(steps)
        if not genomes:
            raise ValueError("At least one training genome is required.")
        X = []
        if recorder is not None:
            inputs = []
            recorder.bind_collection(inputs, self.seed, cost_policy, self.trace_length)
        
        for i, genome in enumerate(genomes):
            if verbose and (i + 1) % 10 == 0:
                print(f"  Evaluating genome {i+1}/{len(genomes)}...")
            
            cbf = ChaosBFv3(
                genome,
                E=E,
                T=T,
                seed=self.seed + i if self.seed is not None else None,
                use_pid=True,
                use_variance_shaping=True,
                cost_policy=cost_policy,
                verbose=False
            )
            
            if recorder is None:
                cbf.run(steps=steps)
            else:
                inputs.append({'genome': genome, 'seed': cbf.seed, 'step_cap': steps,
                               'initial_energy': E, 'initial_temperature': T})
                cbf.run(steps, observe_tick=recorder.evaluation(i, i, steps), stride=recorder.stride)
            features = self.extract_features(cbf)
            X.append(features)
        
        X = np.array(X)
        
        if verbose:
            print(f"Collected {X.shape[0]} samples with {X.shape[1]} features")
        
        return X
    
    def train(
        self,
        genomes: List[str],
        E: float = 200.0,
        T: float = 0.5,
        steps: int = 2000,
        epochs: int = 100,
        batch_size: int = 32,
        verbose: bool = True,
        use_contrastive: bool = False,
        cost_policy: int = COST_POLICY,
        *, recorder=None,
    ):
        """Train the autoencoder on genome data."""
        if use_contrastive:
            raise ValueError("Contrastive training is unsupported until Phase 2.")
        if epochs < 1 or batch_size < 1 or not genomes:
            raise ValueError("Training requires genomes, positive epochs and a positive batch size.")
        # Collect training data
        X = self.collect_training_data(genomes, E, T, steps, verbose, cost_policy, recorder=recorder)
        
        # Train autoencoder
        if verbose:
            print(f"\nTraining autoencoder for {epochs} epochs...")
        
        self.ae.fit(X, epochs=epochs, batch_size=batch_size, verbose=verbose)
        self.is_trained = True
        
        if verbose:
            print(f"Training complete. Final loss: {self.ae.losses[-1]:.6f}")
    
    def compute_descriptors(self, cbf: ChaosBFv3, track_coverage: bool = False) -> Tuple[float, float]:
        """
        Compute learned behavioral descriptors for a ChaosBF run.
        
        Args:
            cbf: ChaosBF instance
            track_coverage: Opt in to recording this sample for coverage analysis
        
        Returns:
            (latent_dim_1, latent_dim_2)
        """
        if not self.is_trained:
            raise ValueError("Autoencoder not trained. Call train() first.")
        
        features = self.extract_features(cbf)
        latent = self.ae.encode(features.reshape(1, -1))
        
        if not np.isfinite(latent).all():
            raise ValueError("AURORA produced nonfinite latent coordinates.")

        # Track for coverage analysis
        if track_coverage:
            self.latent_samples.append(latent[0].copy())
        
        return float(latent[0, 0]), float(latent[0, 1])
    
    def compute_latent_coverage_kl(self, n_bins: int = 20) -> float:
        """
        Compute KL divergence between latent occupancy and uniform distribution.
        
        Lower KL = better coverage of latent space.
        
        Args:
            n_bins: Number of bins per dimension for histogram
        
        Returns:
            KL divergence
        """
        if len(self.latent_samples) < 10:
            return float('inf')
        
        latents = np.array(self.latent_samples)
        
        # Create 2D histogram
        hist, x_edges, y_edges = np.histogram2d(
            latents[:, 0], latents[:, 1],
            bins=n_bins,
            density=True
        )
        
        # Normalize to get empirical distribution
        p_empirical = hist.flatten()
        p_empirical = p_empirical / np.sum(p_empirical)
        
        # Uniform distribution
        p_uniform = np.ones_like(p_empirical) / len(p_empirical)
        
        # Compute KL divergence
        def kl_div(p, q, eps=1e-10):
            p = np.maximum(p, eps)
            q = np.maximum(q, eps)
            return float(np.sum(p * np.log(p / q)))
        
        kl = kl_div(p_empirical, p_uniform)
        
        return kl
    
    def plot_latent_coverage(self, output_path: str, n_bins: int = 20):
        """
        Plot latent space coverage heatmap.
        
        Args:
            output_path: Path to save plot
            n_bins: Number of bins per dimension
        """
        if len(self.latent_samples) < 10:
            print("Not enough samples for coverage plot")
            return
        
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
        
        latents = np.array(self.latent_samples)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle('AURORA Latent Space Coverage', fontsize=14, fontweight='bold')
        
        # Heatmap
        hist, x_edges, y_edges = np.histogram2d(
            latents[:, 0], latents[:, 1],
            bins=n_bins
        )
        
        im = axes[0].imshow(
            hist.T, origin='lower',
            extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
            cmap='hot', aspect='auto'
        )
        axes[0].set_xlabel('Latent Dimension 1')
        axes[0].set_ylabel('Latent Dimension 2')
        axes[0].set_title('Occupancy Heatmap')
        plt.colorbar(im, ax=axes[0], label='Count')
        
        # Scatter plot
        axes[1].scatter(latents[:, 0], latents[:, 1], alpha=0.3, s=10)
        axes[1].set_xlabel('Latent Dimension 1')
        axes[1].set_ylabel('Latent Dimension 2')
        axes[1].set_title(f'Scatter Plot (n={len(latents)})')
        axes[1].grid(True, alpha=0.3)
        
        # Add KL divergence
        kl = self.compute_latent_coverage_kl(n_bins)
        fig.text(0.5, 0.02, f'KL(empirical || uniform) = {kl:.4f}', 
                ha='center', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved latent coverage plot to {output_path}")
        plt.close()
    
    def reference(self):
        """Identify the weights and the exact preprocessing used for inference."""
        metadata = {
            'version': MODEL_VERSION,
            'trace_length': self.trace_length,
            'state_features': self.state_features,
            'input_dim': self.input_dim,
            'hidden_dim': self.ae.hidden_dim,
            'latent_dim': self.latent_dim,
            'is_trained': self.is_trained,
            'training': 'reconstruction',
            'architecture': 'dense_relu_dense',
            'feature_order': ['output_tail_bytes', *STATE_FEATURE_ORDER],
            'transform': 'aurora_raw_v1',
        }
        digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
        for name in WEIGHTS:
            weight = np.asarray(getattr(self.ae, name))
            canonical = weight.astype(weight.dtype.newbyteorder('<'), copy=False)
            digest.update(json.dumps([name, canonical.dtype.str, canonical.shape]).encode())
            digest.update(canonical.tobytes())
        return {**metadata, 'sha256': digest.hexdigest()}

    @staticmethod
    def _model_paths(filepath):
        path = Path(filepath)
        if path.suffix != '.npz':
            raise ValueError("Expected an AURORA .npz model path.")
        return path, path.with_name(path.stem + '_metadata.json')

    def save(self, filepath: str):
        """Save weights with their mandatory versioned metadata sidecar."""
        weights, sidecar = self._model_paths(filepath)
        weights.parent.mkdir(parents=True, exist_ok=True)
        metadata = self.reference()
        self.ae.save(weights)
        sidecar.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')

    def load(self, filepath: str):
        """Load a matching model and feature contract before changing live state."""
        weights, sidecar = self._model_paths(filepath)
        metadata = json.loads(sidecar.read_text(encoding='utf-8'))
        if not isinstance(metadata, dict) or type(metadata.get('version')) is not int or metadata['version'] != MODEL_VERSION:
            raise ValueError("Missing or unsupported AURORA model metadata version; train and export a versioned model.")

        model = TinyAutoencoder(1, seed=0)
        model.load(weights)
        trace_length = metadata.get('trace_length')
        state_features = metadata.get('state_features')
        latent_dim = metadata.get('latent_dim')
        is_trained = metadata.get('is_trained')
        if (type(trace_length) is not int or trace_length < 1
                or type(state_features) is not int or state_features != len(STATE_FEATURE_ORDER)
                or trace_length + state_features != model.input_dim
                or type(latent_dim) is not int or latent_dim != model.latent_dim
                or type(is_trained) is not bool or is_trained != bool(model.losses)):
            raise ValueError("Model metadata does not match the AURORA feature layout or training history.")

        candidate = copy(self)
        candidate.trace_length = trace_length
        candidate.state_features = state_features
        candidate.latent_dim = latent_dim
        candidate.input_dim = model.input_dim
        candidate.is_trained = is_trained
        candidate.ae = model
        for field, value in candidate.reference().items():
            if metadata.get(field) != value:
                raise ValueError(f"Incompatible AURORA model metadata: {field}.")
        candidate.latent_samples = []
        self.__dict__.update(vars(candidate))

    def frozen_snapshot(self):
        """Take a private inference snapshot of a trained two-axis descriptor model."""
        model = self.ae
        weights = {
            'W_enc1': (self.input_dim, model.hidden_dim), 'b_enc1': (model.hidden_dim,),
            'W_enc2': (model.hidden_dim, 2), 'b_enc2': (2,),
        }
        if (self.is_trained is not True or self.latent_dim != 2 or model.latent_dim != 2
                or self.trace_length < 1 or self.state_features != 10
                or self.trace_length + self.state_features != self.input_dim
                or not model.losses or not np.isfinite(model.losses).all()
                or not all(getattr(model, name).shape == shape
                           and np.isfinite(getattr(model, name)).all()
                           for name, shape in weights.items())):
            raise ValueError("6D mode requires a valid trained two-axis AURORA model.")

        snapshot = copy(self)
        snapshot.ae = deepcopy(model)
        snapshot.latent_samples = []
        for name in weights:
            getattr(snapshot.ae, name).flags.writeable = False
        return snapshot


def main():
    """Train AURORA descriptors."""
    import argparse
    
    parser = argparse.ArgumentParser(description='AURORA Learned Descriptors for ChaosBF')
    parser.add_argument('--genomes', nargs='+', help='Genomes to train on')
    parser.add_argument('--genome-file', help='File with one genome per line')
    parser.add_argument('--epochs', type=int, default=100, help='Training epochs')
    parser.add_argument('--steps', type=int, default=2000, help='Steps per evaluation')
    parser.add_argument('--cost-policy', type=int, choices=sorted(_COST_POLICIES), default=COST_POLICY)
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--output', default='aurora_model.npz',
                       help='Output model file')
    
    add_trajectory_arguments(parser)
    args = parser.parse_args()
    
    if args.steps < 0:
        parser.error("--steps must be nonnegative")

    # Get genomes
    if args.genome_file:
        with open(args.genome_file, 'r') as f:
            genomes = [line.strip() for line in f if line.strip()]
    elif args.genomes:
        genomes = args.genomes
    else:
        # Default seed genomes
        genomes = [
            '++[>+<-].:{;}{?}^*=@=.#%',
            ':+[>+<-];.#',
            '{?}{?}{?}^=v=.#',
            '*=@=:{;}#%',
            '+++[>+++<-]>{?}*=@.#%',
            '++[>+<-]^v^v:{;}#.%',
            '{+}{?}^{-}{?}v*=@:{;}#%',
            '++[>++<--].#',
            '{+}*@{-}=.#',
            ':;:;{?}^v.#'
        ]
    
    print(f"Training AURORA on {len(genomes)} genomes")
    
    # Initialize AURORA
    aurora = AURORADescriptors(
        trace_length=50,
        state_features=10,
        latent_dim=2,
        seed=args.seed
    )
    
    # Train
    if args.trajectory and Path(args.trajectory).resolve() == aurora._model_paths(args.output)[1].resolve():
        parser.error('Use distinct paths for the trajectory and AURORA metadata.')
    with record_trajectories(args.trajectory, stride=args.trajectory_stride,
                             output=args.output) as recorder:
        aurora.train(
            genomes=genomes,
            steps=args.steps,
            epochs=args.epochs,
            cost_policy=args.cost_policy, recorder=recorder,
            verbose=True
        )

        # Save
        aurora.save(args.output)
    
    print(f"\nAURORA model saved to {args.output}")


if __name__ == '__main__':
    main()

