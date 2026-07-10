# Theoretical DLW Positive-Chirp Example

This folder is a standalone theoretical DLW positive-chirp example. The public
API is matrix based: input `p` has rows `x, x', y, y', z, delta`, and the output
is the wake-modulated matrix with the same shape.

```python
import dlw_theory as dlw

geometry = {
    "eps_r": 3.75,
    "a_outer_m": 0.00028,
    "b_inner_m": 0.00024,
    "length_m": 0.3,
}

initial_beam = dlw.make_synthetic_gaussian_beam_data(
    n_particle=6000,
    sigma_z_m=20e-6,
    sigma_delta=1e-6,
    initial_center_energy_eV=1.52e9,
    charge_C=500e-12,
)
p = initial_beam["p"]

p_out, diag = dlw.apply_dlw_wake_to_matrix(
    p,
    geometry,
    initial_center_energy_eV=initial_beam["initial_center_energy_eV"],
    charge_C=initial_beam["charge_C"],
    return_diag=True,
)
```

Internally, `dlw_theory.py` computes the line-density profile directly from the
matrix, solves the Ng cylindrical DLW modes, performs the causal convolution,
and applies the resulting energy modulation to row 5 of the matrix.

`initial_center_energy_eV` and `charge_C` are physical beam scales that cannot
be inferred from a relative-delta matrix alone. They are part of the initial
beam data and are passed explicitly into the wake calculation.

Files:

- `dlw_theory.py`: reusable Python functions for 6D matrices, Ng-DLW wake, and
  chirp fitting.
- `dlw_theory_positive_chirp_example.ipynb`: runnable standalone notebook.

The notebook does not run any numerical wake runner or downstream dogleg
tracking. It only uses the standalone theoretical Ng modal convolution route.
