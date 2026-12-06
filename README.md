# Surrogate Modeling for Nonlinear Chemical Process Optimization: Multi-Seed ReLU MLP Ensembles vs. Lightweight KANs

This repository is a self-contained proof-of-concept inspired by Dr. Artur M. Schweidtmann's **Process Intelligence Research (PI Research)** group at **TU Delft**, specifically their 2025 work on *Kolmogorov-Arnold Networks (KANs) as surrogate models for global process optimization* and `ReLU_ANN_MILP`.

## Hypothesis
For nonlinear chemical process surrogates (e.g., non-isothermal CSTR yield optimization), a **lightweight KAN** with learnable RBF basis activations can achieve comparable global optimization quality to a **multi-seed ReLU MLP ensemble** while using an order of magnitude fewer parameters.

## Setup & Usage
```bash
pip install numpy scipy scikit-learn torch
python benchmark.py
```

## Benchmark Results (Non-Isothermal CSTR, 1,200 samples, 75/25 split)
True CSTR Optimum: $Y_B = 0.2734$ at $T = 312.32\text{ K}, \tau = 10.00\text{ min}, C_{A0} = 0.50\text{ mol/L}$.

| Model | Params | Test $R^2$ | RMSE | Opt Gap | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Single ReLU MLP (32-32) | 1,217 | 0.99837 | 0.00343 | 0.01334 | 6.42 |
| 5-Seed ReLU MLP Ensemble | 6,085 | 0.99902 | 0.00266 | 0.01334 | 5.09 |
| Lightweight KAN (8-hidden, 8-basis) | 297 | 0.99526 | 0.00586 | 0.01334 | 1.82 |

## Key Takeaway
- The **5-Seed ReLU MLP Ensemble** achieves the lowest test RMSE (`0.00266`, a 22.4% reduction over the single MLP).
- The **Lightweight KAN** achieves the exact same surrogate optimization gap (`0.01334`) with **297 parameters** (~20.5× fewer than the ensemble) and trains in **1.82s**.
