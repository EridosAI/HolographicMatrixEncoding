"""
K-Rotation-Axis Cylindrical BPM.

Generalises the 2-rotation BPM to K independent angular dimensions.
Volume shape: V[N_r, N_θ1, N_θ2, ..., N_θK, N_z]  — a (K+2)-dimensional tensor.

Channel address is a tuple (m_2, m_3, ..., m_K). θ_1 is the readout dimension.
Readout slices at θ_2=0, θ_3=0, ..., θ_K=0 → (r, θ_1) plane.

K=1 reduces to the single-rotation BPM.
K=2 reproduces the 2-rotation BPM.
"""

import torch
import math
from config import (
    DEVICE, DTYPE_COMPLEX, DTYPE_REAL,
    N0, WAVELENGTH, VOXEL_SIZE,
)

R_EFF = WAVELENGTH * 2.0  # ~1 μm — significant mode-dependent phase
R_MIN_FRAC = 0.02

_H_cache_krot: dict[tuple, torch.Tensor] = {}


def make_radial_grid(n_r: int, r_max: float, device=DEVICE) -> torch.Tensor:
    r_min = r_max * R_MIN_FRAC
    return torch.linspace(r_min, r_max, n_r, dtype=DTYPE_REAL, device=device)


def make_theta_grid(n_theta: int, device=DEVICE) -> torch.Tensor:
    return torch.linspace(0, 2 * math.pi, n_theta + 1, dtype=DTYPE_REAL,
                          device=device)[:-1]


def make_input_field(n_r: int, n_thetas: list[int], mode_tuple: tuple[int, ...],
                     r_max: float, device=DEVICE) -> torch.Tensor:
    """Create input field exciting angular modes (m_1, m_2, ..., m_K).

    For K rotational axes, n_thetas = [N_θ1, N_θ2, ..., N_θK].
    mode_tuple = (m_1, m_2, ..., m_K) where m_1 is the readout-axis mode
    and (m_2, ..., m_K) is the channel address.

    For encoding, m_1=0 (no angular structure on readout axis) and the
    channel address is (m_2, ..., m_K).

    Returns: complex tensor [N_r, N_θ1, N_θ2, ..., N_θK]
    """
    K = len(n_thetas)
    assert len(mode_tuple) == K, f"mode_tuple length {len(mode_tuple)} != K={K}"

    r = make_radial_grid(n_r, r_max, device)
    sigma = r_max / 3.0
    r_centre = r_max / 2.0
    envelope = torch.exp(-((r - r_centre) ** 2) / (2 * sigma ** 2))

    # Start with radial envelope: shape [N_r, 1, 1, ..., 1] (K trailing dims)
    E = envelope.to(DTYPE_COMPLEX)
    for _ in range(K):
        E = E.unsqueeze(-1)

    # Multiply by each angular mode
    for j in range(K):
        theta_j = make_theta_grid(n_thetas[j], device)
        angular_j = torch.exp(1j * mode_tuple[j] * theta_j)
        # Shape angular_j to broadcast: [1, ..., 1, N_θj, 1, ..., 1]
        shape = [1] * (K + 1)  # +1 for radial dim
        shape[j + 1] = n_thetas[j]
        angular_j = angular_j.reshape(shape)
        E = E * angular_j

    return E


def _build_transfer_function(n_r: int, n_thetas: list[int],
                              dz: float, dr: float,
                              device=DEVICE) -> torch.Tensor:
    """Build (K+1)-D transfer function H(k_r, m_1, m_2, ..., m_K).

    H = exp(i * dz * (-k_r^2/(2k) - sum_j m_j^2/(2k*R_eff^2)))
    """
    K = len(n_thetas)
    k = 2 * math.pi * N0 / WAVELENGTH

    kr_vals = torch.fft.fftfreq(n_r, d=dr, device=device) * 2 * math.pi
    m_vals_list = [
        torch.fft.fftfreq(n_thetas[j], d=1.0 / n_thetas[j], device=device)
        for j in range(K)
    ]

    # Build meshgrid: (k_r, m_1, m_2, ..., m_K)
    all_vals = [kr_vals] + m_vals_list
    grids = torch.meshgrid(*all_vals, indexing='ij')

    kr_grid = grids[0]
    phase = -kr_grid ** 2 / (2 * k)
    for j in range(K):
        phase = phase - grids[j + 1] ** 2 / (2 * k * R_EFF ** 2)

    phase = dz * phase
    H = torch.exp(1j * phase.to(DTYPE_REAL)).to(DTYPE_COMPLEX)
    return H


def get_transfer_function(n_r: int, n_thetas: list[int],
                          dz: float, dr: float,
                          device=DEVICE) -> torch.Tensor:
    key = (n_r, tuple(n_thetas), dz, dr, str(device))
    if key not in _H_cache_krot:
        _H_cache_krot[key] = _build_transfer_function(
            n_r, n_thetas, dz, dr, device)
    return _H_cache_krot[key]


def propagate_slice(E: torch.Tensor, H: torch.Tensor, K: int) -> torch.Tensor:
    """Propagate field one slice using (K+1)-D FFT over (r, θ_1, ..., θ_K).

    Args:
        E: complex field [N_r, N_θ1, ..., N_θK]
        H: transfer function [N_r, N_θ1, ..., N_θK]
        K: number of angular dimensions
    """
    dims = list(range(K + 1))  # [0, 1, 2, ..., K]
    E_k = torch.fft.fftn(E, dim=dims)
    E_k = E_k * H
    E_out = torch.fft.ifftn(E_k, dim=dims)
    return E_out


def bpm_forward(volume: torch.Tensor, E_in: torch.Tensor,
                r_max: float) -> torch.Tensor:
    """Propagate field through (K+2)-D voxel volume V[N_r, N_θ1, ..., N_θK, N_z].

    Args:
        volume: Refractive index [N_r, N_θ1, ..., N_θK, N_z], requires_grad=True.
        E_in: Input complex field [N_r, N_θ1, ..., N_θK].
        r_max: Outer radius.

    Returns:
        E_out: Complex output field [N_r, N_θ1, ..., N_θK].
    """
    shape = volume.shape
    n_dims = len(shape)
    K = n_dims - 2  # number of angular dimensions
    n_r = shape[0]
    n_thetas = list(shape[1:K + 1])
    n_z = shape[-1]
    device = volume.device
    dz = VOXEL_SIZE
    dr = r_max / n_r

    H = get_transfer_function(n_r, n_thetas, dz, dr, device)
    E = E_in

    for iz in range(n_z):
        # Phase modulation from refractive index slice
        # Slice along last dim (z): volume[..., iz]
        n_slice = volume[..., iz]
        phase = 2 * math.pi * n_slice * dz / WAVELENGTH

        cos_p = torch.cos(phase)
        sin_p = torch.sin(phase)
        E_real = E.real * cos_p - E.imag * sin_p
        E_imag = E.real * sin_p + E.imag * cos_p
        E = torch.complex(E_real, E_imag)

        # Free-space propagation
        E = propagate_slice(E, H, K)

    return E


def compute_region_means(E_out: torch.Tensor, rows: int, cols: int,
                         K: int, r_min_frac: float = 0.1,
                         mode_tuple: tuple = None) -> torch.Tensor:
    """Compute mean intensity per readout region on (r, θ_1) plane.

    fix3 modal-FFT readout: FFT over the addressing axes θ_2..θ_K, index the
    channel's mode tuple (m_2..m_K), and normalize by the product of the
    addressing-axis sizes (unnormalized fftn overshoots by ∏N_θ). This is the
    readout that produced the K>=3 Table 2/3 numbers (recovered 2026-03-27).

    For K=1 (no addressing axes) or mode_tuple=None, falls back to the original
    spatial slice at index 0 — K=1 behaviour is unchanged.

    Args:
        E_out: complex field [N_r, N_θ1, N_θ2, ..., N_θK]
        rows, cols: readout grid dimensions
        K: number of angular dimensions
        r_min_frac: fraction of radial extent to skip
        mode_tuple: channel address (m_2, ..., m_K); enables the modal readout

    Returns:
        region_means: [rows, cols] tensor of mean intensities.
    """
    if K >= 2 and mode_tuple is not None:
        # fix3 modal readout: FFT over addressing axes, index the mode tuple
        addressing_axes = tuple(range(2, K + 1))          # θ_2 .. θ_K
        E_modes = torch.fft.fftn(E_out, dim=addressing_axes)
        idx = (slice(None), slice(None)) + tuple(int(m) for m in mode_tuple)
        E_slice = E_modes[idx]                            # complex [N_r, N_θ1]
        n_addr = 1
        for d in addressing_axes:
            n_addr *= E_out.shape[d]
        E_slice = E_slice / n_addr
    else:
        # K=1 / unaddressed: original spatial slice at index 0 in θ_2..θ_K
        E_slice = E_out
        for dim_idx in range(K - 1):
            # Always slice dimension 2 (after r and θ_1) since previous slices
            # collapse earlier dims
            E_slice = E_slice[:, :, 0]
    # Now E_slice is [N_r, N_θ1]

    intensity = E_slice.real ** 2 + E_slice.imag ** 2
    n_r, n_theta1 = intensity.shape

    r_min_idx = max(1, int(n_r * r_min_frac))
    usable_r = n_r - r_min_idx

    crop_r = (usable_r // rows) * rows
    crop_theta = (n_theta1 // cols) * cols

    region = intensity[r_min_idx:r_min_idx + crop_r, :crop_theta]
    region_h = crop_r // rows
    region_w = crop_theta // cols
    region = region.reshape(rows, region_h, cols, region_w)
    return region.mean(dim=(1, 3))


def readout_weights(E_out: torch.Tensor, readout_bias: torch.Tensor,
                    readout_scale: torch.Tensor,
                    rows: int, cols: int, K: int,
                    mode_tuple: tuple = None) -> torch.Tensor:
    """Extract weight matrix from output field.

    W = tanh((I - bias) * scale)

    mode_tuple (m_2..m_K) selects the fix3 modal-FFT readout for that channel.
    """
    region_means = compute_region_means(E_out, rows, cols, K,
                                         mode_tuple=mode_tuple)
    W = torch.tanh((region_means - readout_bias) * readout_scale)
    return W


def compute_total_intensity(E: torch.Tensor) -> float:
    return (E.real ** 2 + E.imag ** 2).sum().item()


# ── Encoding functions (generalized for K-rot) ─────────────────────────────

def create_volume(shape: tuple, device=DEVICE) -> torch.Tensor:
    """Create uniform refractive index volume at N0.

    shape: (N_r, N_θ1, ..., N_θK, N_z)
    """
    V = torch.full(shape, N0, dtype=DTYPE_REAL, device=device,
                   requires_grad=True)
    return V


def create_readout_params(device=DEVICE) -> tuple[torch.Tensor, torch.Tensor]:
    readout_bias = torch.tensor(1.0, dtype=DTYPE_REAL, device=device, requires_grad=True)
    readout_scale = torch.tensor(5.0, dtype=DTYPE_REAL, device=device, requires_grad=True)
    return readout_bias, readout_scale


def encode_multi_matrix_krot(W_targets: list[torch.Tensor],
                              mode_tuples: list[tuple[int, ...]],
                              volume: torch.Tensor,
                              r_max: float,
                              lr: float = 1e-3,
                              max_iter: int = 3000,
                              convergence_mae: float = 0.01,
                              patience: int = 800,
                              dn_max: float = 0.1,
                              verbose: bool = True,
                              chunk_size: int = 0) -> dict:
    """Encode N matrices at different mode tuples simultaneously.

    Joint optimisation: single volume, all modes at once.
    For N >= chunk_size (if chunk_size > 0), uses gradient accumulation.

    Args:
        W_targets: list of [rows, cols] target matrices
        mode_tuples: list of (m_2, m_3, ..., m_K) channel addresses
        volume: [N_r, N_θ1, ..., N_θK, N_z] requires_grad=True
        r_max: outer radius
        chunk_size: if > 0, accumulate gradients in chunks of this size
    """
    shape = volume.shape
    n_dims = len(shape)
    K = n_dims - 2
    n_r = shape[0]
    n_thetas = list(shape[1:K + 1])
    device = volume.device
    N = len(W_targets)
    rows, cols = W_targets[0].shape

    W_targets_dev = [W.to(device) for W in W_targets]

    # Build input fields: mode_tuples are (m_2, ..., m_K) addressing dims.
    # Full mode tuple is (0, m_2, ..., m_K) — m_1=0 for readout axis.
    E_ins = []
    for mt in mode_tuples:
        full_mode = (0,) + tuple(mt)
        E_ins.append(make_input_field(n_r, n_thetas, full_mode, r_max, device))

    # Per-mode readout params
    biases = [torch.tensor(1.0, dtype=DTYPE_REAL, device=device, requires_grad=True)
              for _ in range(N)]
    scales = [torch.tensor(5.0, dtype=DTYPE_REAL, device=device, requires_grad=True)
              for _ in range(N)]

    optimiser = torch.optim.Adam([
        {"params": [volume], "lr": lr},
        {"params": biases + scales, "lr": lr * 10},
    ])

    import time as _time
    use_chunks = chunk_size > 0 and N > chunk_size
    best_worst_mae = float("inf")
    best_mean_mae = float("inf")
    best_maes = None
    best_volume = None
    best_biases = None
    best_scales = None
    no_improve = 0
    iters_completed = 0
    _iter_start = _time.time()

    for step in range(max_iter):
        optimiser.zero_grad()

        if use_chunks:
            # Gradient accumulation for large N
            total_loss_val = 0.0
            maes = []
            for chunk_start in range(0, N, chunk_size):
                chunk_end = min(chunk_start + chunk_size, N)
                chunk_loss = torch.tensor(0.0, device=device)
                for i in range(chunk_start, chunk_end):
                    E_out = bpm_forward(volume, E_ins[i], r_max)
                    W_rec = readout_weights(E_out, biases[i], scales[i], rows, cols, K,
                                            mode_tuple=mode_tuples[i])
                    loss_i = torch.nn.functional.mse_loss(W_rec, W_targets_dev[i])
                    chunk_loss = chunk_loss + loss_i
                    with torch.no_grad():
                        maes.append((W_rec - W_targets_dev[i]).abs().mean().item())
                chunk_loss.backward()
                total_loss_val += chunk_loss.item()
        else:
            total_loss = torch.tensor(0.0, device=device)
            maes = []
            for i in range(N):
                E_out = bpm_forward(volume, E_ins[i], r_max)
                W_rec = readout_weights(E_out, biases[i], scales[i], rows, cols, K,
                                        mode_tuple=mode_tuples[i])
                loss_i = torch.nn.functional.mse_loss(W_rec, W_targets_dev[i])
                total_loss = total_loss + loss_i
                with torch.no_grad():
                    maes.append((W_rec - W_targets_dev[i]).abs().mean().item())
            total_loss.backward()
            total_loss_val = total_loss.item()

        worst_mae = max(maes)
        mean_mae = sum(maes) / N
        iters_completed = step + 1

        # Best-volume snapshot: capture BEFORE the step so the saved volume and
        # calibration correspond to the maes that set best_worst_mae (no
        # post-step off-by-one). Lets the checkpoint reload-reproduce the metric.
        is_best = worst_mae < best_worst_mae
        if is_best:
            best_volume = volume.detach().clone()
            best_biases = [b.detach().clone() for b in biases]
            best_scales = [s.detach().clone() for s in scales]

        optimiser.step()

        with torch.no_grad():
            volume.clamp_(N0 - dn_max, N0 + dn_max)

        if is_best:
            best_worst_mae = worst_mae
            best_mean_mae = mean_mae
            best_maes = list(maes)
            no_improve = 0
        else:
            no_improve += 1

        if verbose and step == 0:
            t1 = _time.time() - _iter_start
            print(f"  [TIMING] Single iter: {t1:.2f}s, estimated total for {max_iter} iters: {t1*max_iter/3600:.1f}h")

        if verbose and (step % 200 == 0 or step == max_iter - 1):
            print(f"  step {step:5d} | loss {total_loss_val:.6f} | "
                  f"mean_MAE {mean_mae:.4f} | worst_MAE {worst_mae:.4f}")

        if worst_mae < convergence_mae:
            if verbose:
                print(f"  Converged at step {step}")
            break

        if no_improve >= patience:
            if verbose:
                print(f"  Early stop at step {step} (best worst_MAE {best_worst_mae:.4f})")
            break

    return {
        "final_maes": maes,
        "best_worst_mae": best_worst_mae,
        "best_mean_mae": best_mean_mae,
        "best_maes": best_maes,
        "best_volume": best_volume,
        "best_biases": best_biases,
        "best_scales": best_scales,
        "iters_completed": iters_completed,
    }
