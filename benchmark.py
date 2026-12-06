"""
Surrogate Modeling for Nonlinear Chemical Process Optimization:
Single ReLU MLP vs. Multi-Seed ReLU MLP Ensemble vs. Lightweight KAN-style Surrogate

Inspired by Dr. Artur M. Schweidtmann's Process Intelligence Research (PI Research) group
at TU Delft (KANs as surrogate models for global process optimization, 2025; ReLU_ANN_MILP).
"""

import time
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def cstr_process(T_kelvin: np.ndarray, tau_min: np.ndarray, C_A0: np.ndarray) -> np.ndarray:
    """
    Non-isothermal CSTR with consecutive-parallel reactions (A -> B -> C, A -> D).
    Returns steady-state yield of desired product B: Y_B = C_B / C_A0.
    Inputs:
        T_kelvin: Reactor temperature in [300, 420] K
        tau_min: Residence time in [0.5, 10.0] min
        C_A0: Inlet concentration in [0.5, 3.0] mol/L
    """
    R = 8.314  # J / (mol K)
    k1 = 1.2e6 * np.exp(-42000.0 / (R * T_kelvin))
    k2 = 4.5e7 * np.exp(-54000.0 / (R * T_kelvin))
    k3 = 8.0e4 * np.exp(-36000.0 / (R * T_kelvin))

    # Steady-state C_A for first-order + slight second-order inhibition
    denom_A = 1.0 + (k1 + k3) * tau_min + 0.05 * k1 * tau_min * C_A0
    C_A = C_A0 / denom_A

    # Steady-state C_B
    C_B = (k1 * tau_min * C_A) / (1.0 + k2 * tau_min)
    yield_B = C_B / C_A0
    return yield_B


class ReLU_MLP(nn.Module):
    def __init__(self, in_dim: int = 3, hidden: tuple = (32, 32)):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class LightweightKANLayer(nn.Module):
    """
    Lightweight KAN-style layer using learnable RBF/Gaussian basis activations
    on each edge + residual linear/SiLU base activation.
    """

    def __init__(self, in_features: int, out_features: int, num_basis: int = 8, grid_range=(-2.5, 2.5)):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_basis = num_basis

        grid = torch.linspace(grid_range[0], grid_range[1], num_basis)
        self.register_buffer("grid", grid)
        self.gamma = (grid_range[1] - grid_range[0]) / (num_basis - 1)

        self.base_weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.spline_weight = nn.Parameter(torch.randn(out_features, in_features, num_basis) * 0.1)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, in_features)
        base = torch.nn.functional.silu(x) @ self.base_weight.t()
        # RBF basis: (B, in_features, num_basis)
        diff = (x.unsqueeze(-1) - self.grid) / self.gamma
        basis = torch.exp(-0.5 * diff ** 2)
        spline = torch.einsum("bin,oin->bo", basis, self.spline_weight)
        return base + spline + self.bias


class LightweightKAN(nn.Module):
    def __init__(self, in_dim: int = 3, hidden_dim: int = 8, num_basis: int = 8):
        super().__init__()
        self.l1 = LightweightKANLayer(in_dim, hidden_dim, num_basis=num_basis)
        self.l2 = LightweightKANLayer(hidden_dim, 1, num_basis=num_basis)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.l2(self.l1(x)).squeeze(-1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(model: nn.Module, X_tr: torch.Tensor, y_tr: torch.Tensor, epochs: int = 600, lr: float = 5e-3) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(X_tr)
        loss = loss_fn(pred, y_tr)
        loss.backward()
        opt.step()


def optimize_surrogate(predict_fn, scaler: StandardScaler) -> tuple:
    bounds = [(300.0, 420.0), (0.5, 10.0), (0.5, 3.0)]
    best_x = None
    best_val = -np.inf

    # Multi-start L-BFGS-B
    rng = np.random.default_rng(42)
    for _ in range(15):
        x0 = np.array([rng.uniform(lo, hi) for lo, hi in bounds])
        res = minimize(
            lambda x: -predict_fn(scaler.transform(x.reshape(1, -1)))[0],
            x0=x0,
            bounds=bounds,
            method="L-BFGS-B",
        )
        if -res.fun > best_val:
            best_val = -res.fun
            best_x = res.x
    return best_x, best_val


def main() -> None:
    set_seed(42)
    n_samples = 1200
    T = np.random.uniform(300.0, 420.0, n_samples)
    tau = np.random.uniform(0.5, 10.0, n_samples)
    C_A0 = np.random.uniform(0.5, 3.0, n_samples)
    X = np.column_stack([T, tau, C_A0])
    y = cstr_process(T, tau, C_A0)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    X_tr_t = torch.tensor(X_train_s, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32)
    X_te_t = torch.tensor(X_test_s, dtype=torch.float32)

    # True global optimum via multi-start L-BFGS-B
    bounds = [(300.0, 420.0), (0.5, 10.0), (0.5, 3.0)]
    true_best_x, true_best_y = None, -np.inf
    rng = np.random.default_rng(0)
    for _ in range(30):
        x0 = np.array([rng.uniform(lo, hi) for lo, hi in bounds])
        res = minimize(lambda x: -cstr_process(x[0], x[1], x[2]), x0=x0, bounds=bounds, method="L-BFGS-B")
        if -res.fun > true_best_y:
            true_best_y = -res.fun
            true_best_x = res.x

    print(f"True CSTR Optimum: Y_B = {true_best_y:.4f} at T={true_best_x[0]:.2f} K, tau={true_best_x[1]:.2f} min, C_A0={true_best_x[2]:.2f} mol/L\n")

    results = []

    # 1. Single ReLU MLP
    t0 = time.time()
    set_seed(10)
    mlp = ReLU_MLP(3, (32, 32))
    train_model(mlp, X_tr_t, y_tr_t)
    t_mlp = time.time() - t0
    mlp.eval()
    with torch.no_grad():
        pred_mlp = mlp(X_te_t).numpy()
    x_opt_mlp, _ = optimize_surrogate(lambda xs: mlp(torch.tensor(xs, dtype=torch.float32)).detach().numpy(), scaler)
    true_at_mlp = cstr_process(x_opt_mlp[0], x_opt_mlp[1], x_opt_mlp[2])
    results.append(("Single ReLU MLP (32-32)", count_params(mlp), r2_score(y_test, pred_mlp), np.sqrt(mean_squared_error(y_test, pred_mlp)), true_best_y - true_at_mlp, t_mlp))

    # 2. 5-Seed ReLU MLP Ensemble
    t0 = time.time()
    ensemble = []
    for s in range(5):
        set_seed(100 + s)
        m = ReLU_MLP(3, (32, 32))
        train_model(m, X_tr_t, y_tr_t)
        m.eval()
        ensemble.append(m)
    t_ens = time.time() - t0
    with torch.no_grad():
        pred_ens = np.mean([m(X_te_t).numpy() for m in ensemble], axis=0)
    x_opt_ens, _ = optimize_surrogate(
        lambda xs: np.mean([m(torch.tensor(xs, dtype=torch.float32)).detach().numpy() for m in ensemble], axis=0),
        scaler,
    )
    true_at_ens = cstr_process(x_opt_ens[0], x_opt_ens[1], x_opt_ens[2])
    results.append(("5-Seed ReLU MLP Ensemble", sum(count_params(m) for m in ensemble), r2_score(y_test, pred_ens), np.sqrt(mean_squared_error(y_test, pred_ens)), true_best_y - true_at_ens, t_ens))

    # 3. Lightweight KAN
    t0 = time.time()
    set_seed(10)
    kan = LightweightKAN(in_dim=3, hidden_dim=8, num_basis=8)
    train_model(kan, X_tr_t, y_tr_t, epochs=600, lr=8e-3)
    t_kan = time.time() - t0
    kan.eval()
    with torch.no_grad():
        pred_kan = kan(X_te_t).numpy()
    x_opt_kan, _ = optimize_surrogate(lambda xs: kan(torch.tensor(xs, dtype=torch.float32)).detach().numpy(), scaler)
    true_at_kan = cstr_process(x_opt_kan[0], x_opt_kan[1], x_opt_kan[2])
    results.append(("Lightweight KAN (8-hidden, 8-basis)", count_params(kan), r2_score(y_test, pred_kan), np.sqrt(mean_squared_error(y_test, pred_kan)), true_best_y - true_at_kan, t_kan))

    print(f"{'Model':<38} | {'Params':>7} | {'Test R2':>8} | {'RMSE':>8} | {'Opt Gap':>8} | {'Time(s)':>7}")
    print("-" * 92)
    for name, params, r2, rmse, gap, dt in results:
        print(f"{name:<38} | {params:>7d} | {r2:>8.5f} | {rmse:>8.5f} | {gap:>8.5f} | {dt:>7.2f}")


if __name__ == "__main__":
    main()
