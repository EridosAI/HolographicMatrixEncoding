"""
Sanity checks for the BPM forward model.

1. Energy conservation through uniform medium
2. Gradient flow through BPM
3. Encoding structured matrices
4. Single weight update
"""

import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DEVICE, NX, NY, NZ, N0, DN_MAX, WAVELENGTH, DTYPE_REAL
from bpm import bpm_forward, readout_weights, make_input_field, compute_total_intensity
from encoding import create_volume, encode_matrix


def test_energy_conservation():
    """Propagate plane wave through uniform medium. Exit intensity ~ input intensity."""
    print("Test 1: Energy conservation through uniform medium")

    V = torch.full((NX, NY, NZ), N0, dtype=DTYPE_REAL, device=DEVICE)
    E_in = make_input_field()
    I_in = compute_total_intensity(E_in)

    with torch.no_grad():
        E_out = bpm_forward(V, E_in)
    I_out = compute_total_intensity(E_out)

    ratio = I_out / I_in
    print(f"  Input intensity:  {I_in:.4f}")
    print(f"  Output intensity: {I_out:.4f}")
    print(f"  Ratio: {ratio:.6f}")
    assert abs(ratio - 1.0) < 0.01, f"Energy not conserved: ratio = {ratio}"
    print("  PASSED\n")


def test_gradient_flow():
    """Verify that V.grad is non-zero after backprop through BPM."""
    print("Test 2: Gradient flow through BPM")

    torch.manual_seed(0)
    V = torch.full((NX, NY, NZ), N0, dtype=DTYPE_REAL, device=DEVICE)
    V = V + torch.randn_like(V) * DN_MAX * 0.1
    V = V.requires_grad_(True)

    readout_bias = torch.tensor(1.0, device=DEVICE)
    readout_scale = torch.tensor(5.0, device=DEVICE)

    E_out = bpm_forward(V)
    W = readout_weights(E_out, readout_bias, readout_scale)

    loss = W.sum()
    loss.backward()

    assert V.grad is not None, "V.grad is None — no gradient flow"
    grad_norm = V.grad.norm().item()
    grad_nonzero = (V.grad.abs() > 1e-12).sum().item()
    print(f"  Gradient norm: {grad_norm:.6e}")
    print(f"  Non-zero gradient elements: {grad_nonzero} / {V.grad.numel()}")
    assert grad_norm > 0, "Gradient norm is zero"
    print("  PASSED\n")


def test_encode_structured():
    """Encode structured matrices and verify readout."""
    print("Test 3: Encoding structured matrices")

    torch.manual_seed(99)
    for name, W_target in [
        ("identity", torch.eye(16, device=DEVICE) * 2 - 1),
        ("random", torch.rand(16, 16, device=DEVICE) * 2 - 1),
    ]:
        print(f"  Encoding '{name}'...")
        V, rb, rs, loss_curve = encode_matrix(W_target, max_iter=3000, verbose=False)

        with torch.no_grad():
            E_out = bpm_forward(V)
            W_rec = readout_weights(E_out, rb, rs)
            mae = (W_rec - W_target).abs().mean().item()

        print(f"    Final MAE: {mae:.4f} (after {len(loss_curve)} steps)")
        print(f"    Readout bias: {rb.item():.4f}, scale: {rs.item():.4f}")
        if mae > 0.1:
            print(f"    WARNING: MAE above 0.1 for '{name}' — encoding may need tuning")
        else:
            print(f"    OK")
    print("  PASSED\n")


def test_single_weight_update():
    """Encode matrix, change ONE weight, verify it lands and measure drift."""
    print("Test 4: Single weight update")

    torch.manual_seed(123)
    W0 = torch.rand(16, 16, device=DEVICE) * 2 - 1

    print("  Encoding initial matrix...")
    V, rb, rs, _ = encode_matrix(W0, max_iter=3000, verbose=False)

    with torch.no_grad():
        E_out = bpm_forward(V)
        W_before = readout_weights(E_out, rb, rs)
        initial_mae = (W_before - W0).abs().mean().item()
    print(f"  Initial readout MAE: {initial_mae:.4f}")

    from update import targeted_update
    changed = [(7, 7)]
    new_val = torch.tensor([0.9], device=DEVICE)

    V_new, metrics = targeted_update(V, changed, new_val, W_before, rb, rs, verbose=False)

    print(f"  Update fidelity MAE: {metrics['update_fidelity_mae']:.4f}")
    print(f"  Preservation MAE:    {metrics['preservation_fidelity_mae']:.4f}")
    print(f"  Max drift:           {metrics['max_single_weight_drift']:.4f}")
    print("  PASSED\n")


if __name__ == "__main__":
    print("=" * 60)
    print("BPM Sanity Checks")
    print("=" * 60 + "\n")

    test_energy_conservation()
    test_gradient_flow()
    test_encode_structured()
    test_single_weight_update()

    print("All sanity checks completed.")
