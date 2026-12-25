import math
import numpy as np


def _initialization(n, dim, ub, lb):
    if len(lb) == 1:
        lb = np.tile(lb, (1, dim))
    if len(ub) == 1:
        ub = np.tile(ub, (1, dim))
    return np.random.rand(n, dim) * (ub - lb) + lb


def TornadoOptimizer(n, max_it, lb, ub, dim, fobj, callback=None):
    nto = 4
    nt = 3

    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim
    lb = np.array(lb, dtype=float)
    ub = np.array(ub, dtype=float)

    pop = _initialization(n, dim, ub, lb)
    fit = np.array([fobj(pop[i]) for i in range(n)], dtype=float)

    order = np.argsort(fit)
    sorted_pop = pop[order]
    sorted_fit = fit[order]

    n_to = nto - nt
    nw = n - nto

    tornado_pos = sorted_pop[:n_to]
    tornado_cost = sorted_fit[:n_to]
    windstorm_pos = sorted_pop[nto : nto + nw]
    windstorm_cost = sorted_fit[nto : nto + nw]

    best_windstorm_pos = windstorm_pos.copy()
    best_windstorm_cost = windstorm_cost.copy()
    vel_storm = 0.1 * windstorm_pos.copy()

    nwindstorms = np.sort(np.random.permutation(nw)[:nto])
    n_wt = np.diff(nwindstorms)
    n_wt = np.append(n_wt, nw - np.sum(n_wt))
    n_wt1 = n_wt[0]

    b_r = 100000
    fdelta = np.array([-1, 1])
    chi = 4.10
    eta = 2 / abs(2 - chi - math.sqrt(chi ** 2 - 4 * chi))
    omega = 7.292115e-5

    if callback is not None:
        callback(0, tornado_pos[0].copy(), float(tornado_cost[0]))

    for t in range(max_it):
        mu = 0.5 + np.random.rand() / 2
        ay = (max_it - (t ** 2 / max_it)) / max_it
        rl = 2 / (1 + math.exp((-t + max_it / 2) / 2))
        rr_val = -2 / (1 + math.exp((-t + max_it / 2) / 2))

        phi = np.zeros((nw, dim))
        for i in range(nw):
            for j in range(dim):
                delta1 = fdelta[np.random.randint(0, 2)]
                zeta = np.random.randint(0, n_to)
                r_scale = 1 + np.random.rand() * 3
                wr = (2 * np.random.rand() - (np.random.rand() + np.random.rand())) / r_scale
                c = b_r * delta1 * wr
                f_cor = 2 * omega * np.sin(-1 + 2 * np.random.rand())
                phi[i, j] = tornado_pos[zeta, j] - windstorm_pos[i, j]

                if np.random.rand() > 0.5:
                    if rl >= 0 and phi[i, j] >= 0:
                        phi[i, j] = -phi[i, j]
                    cf = abs(((f_cor ** 2 * rl ** 2) / 4) - rl * phi[i, j])
                    vel_storm[i, j] = eta * (mu * vel_storm[i, j] - c * (f_cor * rl) / 2 + math.sqrt(cf))
                else:
                    if rr_val <= 0 and phi[i, j] <= 0:
                        phi[i, j] = -phi[i, j]
                    cf = abs(((f_cor ** 2 * rr_val ** 2) / 4) - rr_val * phi[i, j])
                    vel_storm[i, j] = eta * (mu * vel_storm[i, j] - c * (f_cor * rr_val) / 2 + math.sqrt(cf))

        for i in range(n_wt1):
            rand_index = np.random.randint(0, n_wt1)
            alpha = abs(2 * ay * np.random.rand() - ay)
            windstorm_pos[i] = np.clip(
                windstorm_pos[i]
                + 2 * alpha * (tornado_pos[0] - windstorm_pos[rand_index])
                + vel_storm[i],
                lb,
                ub,
            )
            windstorm_cost[i] = fobj(windstorm_pos[i])
            if windstorm_cost[i] < best_windstorm_cost[i]:
                best_windstorm_pos[i] = windstorm_pos[i].copy()
                best_windstorm_cost[i] = windstorm_cost[i]

        min_idx = int(np.argmin(best_windstorm_cost[:n_wt1]))
        if best_windstorm_cost[min_idx] < tornado_cost[0]:
            tornado_cost[0] = best_windstorm_cost[min_idx]
            tornado_pos[0] = best_windstorm_pos[min_idx].copy()

        if callback is not None:
            callback(t + 1, tornado_pos[0].copy(), float(tornado_cost[0]))

    return tornado_pos[0].copy(), float(tornado_cost[0])
