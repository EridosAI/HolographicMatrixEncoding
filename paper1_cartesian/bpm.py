"""
Differentiable Beam Propagation Method (BPM) forward model.

Propagates a 2D complex field slice-by-slice through a 3D refractive index
volume using the angular spectrum method. Fully differentiable via PyTorch autograd.
"""

import torch
import torch.nn.functional as F
import math
from config import (
    DEVICE, DTYPE_COMPLEX, DTYPE_REAL,
    NX, NY, NZ, N0, WAVELENGTH, DZ, VOXEL_SIZE,
    WEIGHT_ROWS, WEIGHT_COLS, REFERENCE_ANGLE,
)


def make_input_field(nx: int = NX, ny: int = NY, angle: float = REFERENCE_ANGLE,
                     device=DEVICE) -> torch.Tensor:
    """Create a coherent plane-wave input field at z=0.

    For Phase 1, angle=0 gives a uniform on-axis plane wave with amplitude 1.
    """
    E = torch.ones(nx, ny, dtype=DTYPE_COMPLEX, device=device)

    if angle != 0.0:
        # Tilted plane wave: phase gradient along x
        x = torch.arange(nx, dtype=DTYPE_REAL, device=device) * VOXEL_SIZE
        kx = (2 * math.pi / WAVELENGTH) * N0 * math.sin(angle)
        phase = torch.exp(1j * kx * x)
        E = E * phase.unsqueeze(1)

    return E


def _build_transfer_function(nx: int, ny: int, dz: float, device=DEVICE) -> torch.Tensor:
    """Build the free-space angular spectrum transfer function H(kx, ky).

    H(kx, ky) = exp(i * kz * dz)
    where kz = sqrt((2π n₀/λ)² - kx² - ky²)
    """
    k0 = 2 * math.pi * N0 / WAVELENGTH  # wavenumber in medium

    # Spatial frequency grids (shifted so DC is at center, then ifftshifted for torch.fft)
    freq_x = torch.fft.fftfreq(nx, d=VOXEL_SIZE, device=device)
    freq_y = torch.fft.fftfreq(ny, d=VOXEL_SIZE, device=device)
    KX, KY = torch.meshgrid(2 * math.pi * freq_x, 2 * math.pi * freq_y, indexing="ij")

    kz_sq = k0**2 - KX**2 - KY**2

    # Evanescent waves: set kz to 0 (they decay, effectively filtered out)
    propagating = kz_sq > 0
    kz = torch.sqrt(torch.clamp(kz_sq, min=0.0))

    H = torch.zeros(nx, ny, dtype=DTYPE_COMPLEX, device=device)
    H[propagating] = torch.exp(1j * kz[propagating] * dz)
    # Evanescent components get H=0 (absorbed)

    return H


# Cache the transfer function (it's constant for a given geometry)
_H_cache: dict[tuple, torch.Tensor] = {}


def get_transfer_function(nx: int = NX, ny: int = NY, dz: float = DZ,
                          device=DEVICE) -> torch.Tensor:
    key = (nx, ny, dz, str(device))
    if key not in _H_cache:
        _H_cache[key] = _build_transfer_function(nx, ny, dz, device)
    return _H_cache[key]


def bpm_forward(volume: torch.Tensor, E_in: torch.Tensor | None = None) -> torch.Tensor:
    """Propagate field through the voxel volume using BPM.

    Args:
        volume: Refractive index volume, shape [nx, ny, nz]. Must have requires_grad=True.
        E_in: Input complex field [nx, ny]. If None, uses default plane wave.

    Returns:
        E_out: Complex output field [nx, ny] at the exit face.
    """
    nx, ny, nz = volume.shape
    device = volume.device

    if E_in is None:
        E_in = make_input_field(nx, ny, device=device)

    H = get_transfer_function(nx, ny, DZ, device)
    E = E_in

    for iz in range(nz):
        # 1. Phase accumulation from refractive index at this slice
        n_slice = volume[:, :, iz]  # [nx, ny]
        phase = (2 * math.pi * n_slice * DZ / WAVELENGTH)
        # Use explicit trig to keep real-valued autograd path
        cos_p = torch.cos(phase)
        sin_p = torch.sin(phase)
        E_real = E.real * cos_p - E.imag * sin_p
        E_imag = E.real * sin_p + E.imag * cos_p
        E = torch.complex(E_real, E_imag)

        # 2. Free-space propagation via angular spectrum
        E_freq = torch.fft.fft2(E)
        E_freq = E_freq * H
        E = torch.fft.ifft2(E_freq)

    return E


def compute_region_means(E_out: torch.Tensor, rows: int = WEIGHT_ROWS,
                         cols: int = WEIGHT_COLS) -> torch.Tensor:
    """Compute mean intensity per readout region from the output field.

    Returns:
        region_means: [rows, cols] tensor of mean intensities per region.
    """
    intensity = E_out.real**2 + E_out.imag**2  # |E|²

    nx, ny = intensity.shape
    crop_x = (nx // rows) * rows
    crop_y = (ny // cols) * cols
    intensity = intensity[:crop_x, :crop_y]

    region_h = crop_x // rows
    region_w = crop_y // cols
    intensity = intensity.reshape(rows, region_h, cols, region_w)
    return intensity.mean(dim=(1, 3))  # [rows, cols]


def readout_weights(E_out: torch.Tensor, readout_bias: torch.Tensor | None = None,
                    readout_scale: torch.Tensor | None = None,
                    rows: int = WEIGHT_ROWS,
                    cols: int = WEIGHT_COLS) -> torch.Tensor:
    """Extract weight matrix from output field via intensity readout.

    Uses a learnable affine mapping: W = (I - bias) * scale, then tanh.
    If bias/scale are None, falls back to min/max normalisation.

    Args:
        E_out: Complex output field [nx, ny].
        readout_bias: Scalar reference intensity (learnable).
        readout_scale: Scalar intensity-to-weight scale (learnable).
        rows, cols: Weight matrix dimensions.

    Returns:
        W_recovered: Real weight matrix [rows, cols] in [-1, 1].
    """
    region_means = compute_region_means(E_out, rows, cols)

    if readout_bias is not None and readout_scale is not None:
        # Learnable affine readout: (I - bias) * scale → tanh → [-1, 1]
        W_recovered = torch.tanh((region_means - readout_bias) * readout_scale)
    else:
        # Fallback: min/max normalisation
        I_min = region_means.min()
        I_max = region_means.max()
        span = I_max - I_min + 1e-8
        W_recovered = 2.0 * (region_means - I_min) / span - 1.0

    return W_recovered


def compute_total_intensity(E: torch.Tensor) -> float:
    """Compute total intensity (energy proxy) of a field. For sanity checks."""
    return (E.real**2 + E.imag**2).sum().item()
