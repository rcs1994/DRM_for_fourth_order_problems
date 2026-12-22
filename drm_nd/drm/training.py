"""
Training: an Adam phase, then L-BFGS with a continuation in lambda (as in the 3D codes for P2-P4).

  Adam   : adam_epochs full-batch steps at lambda = adam_lambda (default: the first stage's lambda),
           learning rate adam_lr, optionally ReduceLROnPlateau (adam_scheduler = 'plateau').
  L-BFGS : for each stage (lambda, steps): a FRESH L-BFGS optimizer (its curvature history belongs to one
           lambda), then `steps` calls of optimizer.step(); each call does up to lbfgs_max_iter inner
           iterations.  This is how 'iterations' are counted in the current 3D text (e.g. "50 at lambda=200").
           With stop_on_stall, a stage ends early once a step leaves the parameters unchanged.
           With lbfgs_converge_tol > 0, the LAST stage ends once the loss changed by less than
           tol * max(1, |loss|) over the previous 20 steps (the rule in the old P2/P3 code, there with tol = 1e-9);
           give the last stage a large step budget and let this rule end it.
Weight bound: with weight_bound = R > 0, every weight and bias is clipped to [-R, R] after each optimizer step,
so the network stays in the class N_rho(L, n_L, R) of the analysis (bounded weights and biases).  For L-BFGS this
is a projection after each step() call (a heuristic: L-BFGS itself does not know about the bound).
The model reported is the FINAL one.  (No 'best' model is chosen by its error: that would use the exact
solution to pick the result.)
"""
import time

import torch

from .metrics import quick_l2_rel


def train(net, problem, cfg, log, monitor_pts, exact):
    history = []
    params = list(net.parameters())
    R = cfg.get('weight_bound') or 0.0

    def project():
        if R > 0:
            with torch.no_grad():
                for p in params:
                    p.clamp_(-R, R)

    project()                                       # start inside the class too
    stages = cfg['lbfgs_stages']
    adam_lam = cfg['adam_lambda'] if cfg.get('adam_lambda') is not None else stages[0][0]
    t0 = time.time()

    def record(phase, step, lam, loss, parts):
        row = {'phase': phase, 'step': step, 'lambda': lam, 'time_s': round(time.time() - t0, 2),
               'loss': float(loss), **{k: float(v) for k, v in parts.items()},
               'l2_rel': quick_l2_rel(net, exact, monitor_pts)}
        history.append(row)
        log(f"{phase:5s} step {step:6d} | lambda {lam:9.1f} | loss {row['loss']:.6e} | "
            f"rel L2 {row['l2_rel']:.3e} | {row['time_s']:.0f}s")

    # ---------------- Adam ----------------
    if cfg['adam_epochs'] > 0:
        opt = torch.optim.Adam(params, lr=cfg['adam_lr'], betas=(0.9, 0.999), eps=1e-8)
        sched = None
        if cfg['adam_scheduler'] == 'plateau':
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode='min', factor=cfg['plateau_factor'], patience=cfg['plateau_patience'])
        for epoch in range(cfg['adam_epochs']):
            opt.zero_grad()
            loss, parts = problem.loss(net, adam_lam)
            loss.backward()
            opt.step()
            project()
            if sched is not None:
                sched.step(loss.item())
            if epoch % cfg['log_every'] == 0 or epoch == cfg['adam_epochs'] - 1:
                record('adam', epoch, adam_lam, loss.detach(), {k: v.detach() for k, v in parts.items()})

    # ---------------- L-BFGS with lambda continuation ----------------
    step = 0
    for k_stage, (lam, n_steps) in enumerate(stages):
        final_stage = k_stage == len(stages) - 1
        stage_losses = []
        opt = torch.optim.LBFGS(params, lr=1.0, line_search_fn='strong_wolfe', max_iter=cfg['lbfgs_max_iter'],
                                history_size=cfg['lbfgs_history'], tolerance_grad=cfg['lbfgs_tol_grad'],
                                tolerance_change=cfg['lbfgs_tol_change'])
        last = {}

        def closure():
            opt.zero_grad()
            loss, parts = problem.loss(net, lam)
            loss.backward()
            last['loss'], last['parts'] = loss.detach(), {k: v.detach() for k, v in parts.items()}
            return loss

        for i in range(n_steps):
            before = torch.cat([p.detach().reshape(-1) for p in params]).clone()
            opt.step(closure)
            project()
            step += 1
            stage_losses.append(float(last['loss']))
            converged = (final_stage and cfg.get('lbfgs_converge_tol', 0) > 0 and len(stage_losses) > 20 and
                         abs(stage_losses[-21] - stage_losses[-1])
                         < cfg['lbfgs_converge_tol'] * max(1.0, abs(stage_losses[-1])))
            stalled = torch.equal(before, torch.cat([p.detach().reshape(-1) for p in params]))
            if i % cfg['log_every_lbfgs'] == 0 or i == n_steps - 1 or stalled or converged:
                record('lbfgs', step, lam, last['loss'], last['parts'])
            if not torch.isfinite(last['loss']):
                log('loss is not finite: stopping')
                return history, 'nonfinite'
            if stalled and cfg['stop_on_stall']:
                log(f'  stage lambda={lam}: parameters unchanged after step {i + 1}, moving on')
                break
            if converged:
                log(f'  final stage: loss changed < {cfg["lbfgs_converge_tol"]:g} (relative) over 20 steps; '
                    f'stopping after step {i + 1}')
                break
    return history, 'ok'
