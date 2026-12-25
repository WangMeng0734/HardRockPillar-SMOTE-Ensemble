import math
import numpy as np


def _initialization(n_agents, dim, ub, lb):
    ub = np.asarray(ub, dtype=float)
    lb = np.asarray(lb, dtype=float)
    if ub.ndim == 0 or (ub.ndim == 1 and ub.size == 1):
        return np.random.rand(n_agents, dim) * (ub - lb) + lb
    positions = np.zeros((n_agents, dim))
    for i in range(dim):
        positions[:, i] = np.random.rand(n_agents) * (ub[i] - lb[i]) + lb[i]
    return positions


def _levy(d, beta=1.5):
    sigma = (
        math.gamma(1 + beta)
        * math.sin(math.pi * beta / 2)
        / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)) ** (1 / beta)
    )
    u = np.random.randn(d) * sigma
    v = np.random.randn(d)
    return u / np.abs(v) ** (1 / beta)


def PLO(n_agents, max_iter, lb, ub, dim, fobj, callback=None):
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)

    X = _initialization(n_agents, dim, ub, lb)
    V = np.ones((n_agents, dim))
    X_new = np.zeros((n_agents, dim))
    fitness = np.array([fobj(X[i, :]) for i in range(n_agents)], dtype=float)

    order = np.argsort(fitness)
    fitness = fitness[order]
    X = X[order, :]
    best_pos = X[0, :].copy()
    best_score = float(fitness[0])

    if callback is not None:
        callback(0, best_pos.copy(), best_score)

    for it in range(1, max_iter + 1):
        X_mean = np.mean(X, axis=0)
        w1 = np.tanh((it / max_iter) ** 4)
        w2 = np.exp(-((2 * it / max_iter) ** 3))

        for i in range(n_agents):
            a = np.random.rand() / 2 + 1
            V[i, :] = np.exp((1 - a) / 100 * it)
            ls = V[i, :]
            gs = _levy(dim) * (X_mean - X[i, :] + (lb + np.random.rand(dim) * (ub - lb)) / 2)
            X_new[i, :] = X[i, :] + (w1 * ls + w2 * gs) * np.random.rand(dim)

        E = np.sqrt(it / max_iter)
        perm = np.random.permutation(n_agents)

        for i in range(n_agents):
            for j in range(dim):
                if np.random.rand() < 0.05 and np.random.rand() < E:
                    X_new[i, j] = X[i, j] + np.sin(np.random.rand() * np.pi) * (X[i, j] - X[perm[i], j])
            X_new[i, :] = np.clip(X_new[i, :], lb, ub)
            fit_new = float(fobj(X_new[i, :]))
            if fit_new < fitness[i]:
                X[i, :] = X_new[i, :]
                fitness[i] = fit_new

        order = np.argsort(fitness)
        fitness = fitness[order]
        X = X[order, :]
        if fitness[0] < best_score:
            best_pos = X[0, :].copy()
            best_score = float(fitness[0])

        if callback is not None:
            callback(it, best_pos.copy(), best_score)

    return best_pos.copy(), best_score
