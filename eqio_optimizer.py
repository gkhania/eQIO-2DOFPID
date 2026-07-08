"""
Reference implementation of the Enhanced Quadratic Interpolation Optimization
(eQIO) algorithm used in:

Optimal Control of a Heat Flow System via Novel Enhanced Quadratic
Interpolation Optimization Tuned 2DOF-PID Controller.
"""
def Quadratic_Interpolation_optimization_enhanced(
        obj_func, lb, ub,
        population_size=30,
        max_iter=100,
        seed=None,
        return_history=False):

    if seed is not None:
        np.random.seed(seed)

    lb = np.array(lb, dtype=float).ravel()
    ub = np.array(ub, dtype=float).ravel()
    if lb.size == 1 and ub.size > 1:
        lb = np.full_like(ub, lb.item())
    if ub.size == 1 and lb.size > 1:
        ub = np.full_like(lb, ub.item())
    dim = lb.size
    assert ub.shape == lb.shape, "lb and ub must have the same shape"
    eps = 1e-12

    def space_bound(x):
        x = x.copy()
        over = x > ub
        under = x < lb
        mask = over | under
        if np.any(mask):
            x[mask] = lb[mask] + np.random.rand(np.count_nonzero(mask)) * (ub[mask] - lb[mask])
        return x

    def interpolation_scalar(xi, xj, xk, fi, fj, fk, l, u):
        a = (xj**2 - xk**2) * fi + (xk**2 - xi**2) * fj + (xi**2 - xj**2) * fk
        b = 2.0 * ((xj - xk) * fi + (xk - xi) * fj + (xi - xj) * fk)
        xmin = a / (b + eps)
        if not np.isfinite(xmin) or xmin < l or xmin > u:
            xmin = np.random.rand() * (u - l) + l
        return xmin

    def gqi_guarded(x1, x2, x3, f1, f2, f3, l, u):
        fabc = np.array([f1, f2, f3])
        order = np.argsort(fabc)
        fi_, fj_, fk_ = fabc[order]
        xs = np.array([x1, x2, x3])
        xi_ = xs[order[0]]; xj_ = xs[order[1]]; xk_ = xs[order[2]]

        if (xk_ >= xi_ >= xj_) or (xj_ >= xi_ >= xk_):
            return interpolation_scalar(xi_, xj_, xk_, fi_, fj_, fk_, l, u)
        elif (xk_ >= xj_ >= xi_):
            I = interpolation_scalar(xi_, xj_, xk_, fi_, fj_, fk_, l, u)
            if I < xj_:
                return I
            else:
                return interpolation_scalar(xi_, xj_, 3*xi_ - 2*xj_, fi_, fj_, fk_, l, u)
        elif (xi_ >= xj_ >= xk_):
            I = interpolation_scalar(xi_, xj_, xk_, fi_, fj_, fk_, l, u)
            if I > xj_:
                return I
            else:
                return interpolation_scalar(xi_, xj_, 3*xi_ - 2*xj_, fi_, fj_, fk_, l, u)
        elif (xj_ >= xk_ >= xi_):
            return interpolation_scalar(xi_, 2*xi_ - xk_, xk_, fi_, fj_, fk_, l, u)
        elif (xi_ >= xk_ >= xj_):
            return interpolation_scalar(xi_, 2*xi_ - xk_, xk_, fi_, fj_, fk_, l, u)
        return interpolation_scalar(xi_, xj_, xk_, fi_, fj_, fk_, l, u)

    def parabolic_local_search(x_best, f_best, it):

        x_cur = x_best.copy()
        f_cur = float(f_best)

        alpha0 = 0.25
        alphaT = 0.05
        tau = it / max_iter
        alpha = alpha0 * (1 - tau) + alphaT * tau
        radius = alpha * (ub - lb + eps)

        for j in range(dim):
            rj = radius[j]
            if rj <= 0:
                continue

            x_left = x_cur.copy()
            x_left[j] = x_cur[j] - rj
            x_left = space_bound(x_left)
            f_left = float(obj_func(x_left))

            x_mid = x_cur.copy()
            f_mid = float(f_cur)

            x_right = x_cur.copy()
            x_right[j] = x_cur[j] + rj
            x_right = space_bound(x_right)
            f_right = float(obj_func(x_right))

            num = (f_left - f_right)
            den = 2.0 * (f_left - 2.0 * f_mid + f_right) + eps
            t_star = num / den

            if not np.isfinite(t_star):
                continue
            t_star = np.clip(t_star, -2.0, 2.0)

            x_new = x_cur.copy()
            x_new[j] = x_cur[j] + t_star * rj
            x_new = space_bound(x_new)
            f_new = float(obj_func(x_new))

            if f_new < f_cur:
                x_cur = x_new
                f_cur = f_new

        return x_cur, f_cur

    X = lb + np.random.rand(population_size, dim) * (ub - lb)
    F = np.array([obj_func(X[i]) for i in range(population_size)], dtype=float)

    best_idx = int(np.argmin(F))
    BestX = X[best_idx].copy()
    BestF = float(F[best_idx])

    history = np.zeros(max_iter, dtype=float) if return_history else None

    no_improv = 0
    stall_limit = max(5, max_iter // 10)       
    worst_replace_frac = 0.25                  

    ls_period = max(3, max_iter // 20)

    for It in range(1, max_iter + 1):
        prev_bestF = BestF

        for i in range(population_size):
            new_x = np.zeros(dim, dtype=float)

            if np.random.rand() > 0.5:
                others = np.delete(np.arange(population_size), i)
                if others.size < 3:
                    K1 = int(np.random.choice(others))
                    K2 = int(np.random.choice(others))
                    K3 = int(np.random.choice(others))
                else:
                    K1, K2, K3 = np.random.choice(others, size=3, replace=False)

                f1 = F[i]; f2 = F[K1]; f3 = F[K2]
                for j in range(dim):
                    new_x[j] = gqi_guarded(X[i, j], X[K1, j], X[K2, j],
                                           f1, f2, f3, lb[j], ub[j])

                a = np.cos(np.pi / 2.0 * It / max_iter)
                b = 0.7 * a + 0.15 * a * (np.cos(5.0 * np.pi * It / max_iter) + 1.0)
                w1 = 0.3 * b * np.random.randn()

                r1 = np.random.rand(); r2 = np.random.rand()
                logkick = np.log((r1 + eps) / (r2 + eps))
                toggle = np.round(0.5 * (0.05 + np.random.rand()))

                new_x = new_x + w1 * (X[K3] - new_x) + toggle * logkick

            else:
                others = np.delete(np.arange(population_size), i)
                if others.size < 2:
                    K1 = int(np.random.choice(others))
                    K2 = int(np.random.choice(others))
                else:
                    K1, K2 = np.random.choice(others, size=2, replace=False)

                f1 = F[K1]; f2 = F[K2]; f3 = BestF
                for j in range(dim):
                    new_x[j] = gqi_guarded(X[K1, j], X[K2, j], BestX[j],
                                           f1, f2, f3, lb[j], ub[j])

                w2 = 0.3 * (1.0 - (It - 1) / max_iter) * np.random.randn()
                rD = np.random.randint(0, dim)
                denom = (ub[rD] - lb[rD]) if (ub[rD] - lb[rD]) != 0 else 1.0
                factor_vec = (ub - lb) / denom * X[i, rD]
                new_x = new_x + w2 * (BestX - np.round(1 + np.random.rand()) * factor_vec)

            new_x = space_bound(new_x)
            new_f = float(obj_func(new_x))
            if new_f < F[i]:
                X[i] = new_x
                F[i] = new_f

        cur = int(np.argmin(F))
        if F[cur] < BestF:
            BestF = float(F[cur])
            BestX = X[cur].copy()

        if It % ls_period == 0:
            BestX_local, BestF_local = parabolic_local_search(BestX, BestF, It)
            if BestF_local < BestF:
                BestX, BestF = BestX_local, BestF_local

        if BestF < prev_bestF - 1e-12:
            no_improv = 0
        else:
            no_improv += 1

        if no_improv >= stall_limit:
            k_worst = max(1, int(worst_replace_frac * population_size))
            worst_idx = np.argsort(F)[-k_worst:]
            alpha_div0 = 0.5
            alpha_divT = 0.1
            tau = It / max_iter
            alpha_div = alpha_div0 * (1 - tau) + alpha_divT * tau
            scale = alpha_div * (ub - lb + eps)
            for idx in worst_idx:
                X[idx] = space_bound(
                    BestX + np.random.randn(dim) * scale
                )
                F[idx] = float(obj_func(X[idx]))
            no_improv = 0 

        if return_history:
            history[It - 1] = BestF

    if return_history:
        return BestX.copy(), float(BestF), history
    return BestX.copy(), float(BestF)
