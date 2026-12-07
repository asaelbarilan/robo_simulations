"""Explicit candidate-planner reconstruction of Butler et al. arXiv:2608.28409.

This is NOT the authors' implementation or a reproduction of their figures.
Uses equations 4, 6, 16--23 with declared conventions. Includes finite candidate
search and numerical projected ascent. All plans/history are shared; no sampled
failures, learning, collision avoidance or UAV dynamics are included here.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ExplorationConfig:
    values: tuple = (40., 40., 15., 15.)
    grid_size: int = 40
    horizon: int = 4
    step: float = .2
    sensing_sigma: float = .1
    alpha: float = .1  # reconstruction choice, not a reported experiment value
    beta: float = .1   # reconstruction choice, not a reported experiment value
    self_overlap: bool = True  # literal equation 4


class ExplorationModel:
    def __init__(self, config=ExplorationConfig()):
        self.config = config
        self.values = np.asarray(config.values, dtype=float)
        if np.any(self.values <= 0) or config.grid_size < 2 or config.horizon < 2:
            raise ValueError('Positive values, grid >=2 and horizon >=2 required')
        self.low, self.high = np.array([-1.5, -1.]), np.array([1.5, 1.])
        # Midpoint quadrature: exactly domain area / number of cells.
        xs = -1.5 + (np.arange(config.grid_size)+.5)*3/config.grid_size
        ys = -1 + (np.arange(config.grid_size)+.5)*2/config.grid_size
        self.grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
        self.cell_area = 6 / len(self.grid)

    def kernel(self, query, samples):
        diff = np.asarray(query)[:, None, :] - np.asarray(samples)[None, :, :]
        return np.exp(-np.sum(diff*diff, axis=-1)/(2*self.config.sensing_sigma**2))

    @staticmethod
    def hazard(query):
        centers = np.array([[.5, .5], [-.5, -.3]])
        sigma = np.array([.3, .5])
        d = np.asarray(query)[:, None, :] - centers[None, :, :]
        return np.exp(-np.sum(d*d, axis=-1)/(2*sigma**2)).sum(axis=1)

    def components(self, plans, history):
        """Plans [agent, waypoint, xy]; history contains executed samples only.

        Past samples of ALL robots remain in rho_-i. Only future plans of i
        are removed. Current pose is first planned waypoint, not also in
        history. Risk uses full past+planned coverage, including own plan.
        """
        plans = np.asarray(plans)
        n, t, _ = plans.shape
        if n != len(self.values):
            raise ValueError('One plan per configured agent required')
        flat = plans.reshape(-1, 2)
        history = np.asarray(history).reshape(-1, 2)
        coverage = self.kernel(self.grid, flat).reshape(len(self.grid), n, t).sum(axis=2)
        past = self.kernel(self.grid, history).sum(axis=1)
        others = past[:, None] + coverage.sum(axis=1)[:, None] - coverage
        kappa = (1-others)*np.exp(-others)  # literal signed surrogate
        information = (kappa*coverage).sum(axis=0)*self.cell_area
        overlaps = self.kernel(flat, flat).reshape(n, t, n, t)
        redundancy = overlaps.sum(axis=(1, 2, 3))
        if not self.config.self_overlap:
            redundancy -= np.array([overlaps[i, :, i, :].sum() for i in range(n)])
        rho_at_plan = self.kernel(flat, history).sum(axis=1) + overlaps.reshape(n*t, n*t).sum(axis=1)
        exposure = (self.hazard(flat)+self.config.beta*np.exp(-rho_at_plan)).reshape(n,t).sum(axis=1)
        private = information-self.config.alpha*redundancy-self.values*exposure
        return dict(information=information, redundancy=redundancy, exposure=exposure, private=private)

    def utilities(self, plans, history):
        u = self.components(plans, history)['private']
        # Compute social utilities directly, independently of the potential.
        social = (self.values[None, :]/self.values[:, None]) @ u
        return u, social, float(self.values @ u)

    def candidates(self, position, angle):
        angles = angle+np.arange(8)*np.pi/4
        directions = np.vstack([np.zeros(2), np.stack([np.cos(angles), np.sin(angles)], axis=1)])
        plans = position[None,None,:] + directions[:,None,:]*np.arange(self.config.horizon)[None,:,None]*self.config.step
        return np.clip(plans, self.low, self.high)

    def plan_round(self, positions, history, mode, angles):
        """One sequential exact best-response sweep over nine candidates/agent.

        Candidate sets and initialization are identical in all modes. This is
        exact only within the finite library, not over all feasible paths.
        """
        if mode not in ('private', 'social', 'welfare'):
            raise ValueError(mode)
        plans = np.repeat(np.asarray(positions)[:,None,:], self.config.horizon, axis=1)
        choices = []
        for i in range(len(positions)):
            candidates = self.candidates(positions[i], angles[i])
            scores = []
            for candidate in candidates:
                trial = plans.copy()
                trial[i] = candidate
                private, social, potential = self.utilities(trial, history)
                scores.append(private[i] if mode=='private' else social[i] if mode=='social' else potential)
            # Stable first-candidate tie rule. Relative tolerance is scale aware.
            scores = np.asarray(scores)
            tolerance = 1e-12*max(1., float(np.max(np.abs(scores))))
            choice = int(np.flatnonzero(scores >= scores.max()-tolerance)[0])
            plans[i] = candidates[choice]
            choices.append(choice)
        return plans, choices

    def project(self, path, position, tolerance=1e-10, max_iterations=20000):
        """Euclidean projection by Dykstra onto box, fixed start and step balls.

        A one-pass forward clamp is feasible but is generally not the Euclidean
        projection required by a projected-gradient update. Corrections below
        account for the intersections. Algorithm/tolerance are our choices.
        """
        x=np.asarray(path,dtype=float).copy()
        corrections=[np.zeros_like(x) for _ in range(self.config.horizon+1)]
        for _ in range(max_iterations):
            old=x.copy()
            for k in range(len(corrections)):
                y=x+corrections[k]
                z=y.copy()
                if k==0: z=np.clip(y,self.low,self.high)
                elif k==1: z[0]=position
                else:
                    j=k-2
                    delta=y[j+1]-y[j]
                    length=np.linalg.norm(delta)
                    if length>self.config.step:
                        adjustment=.5*(1-self.config.step/length)*delta
                        z[j]+=adjustment
                        z[j+1]-=adjustment
                corrections[k]=y-z
                x=z
            feasible=(np.max(np.abs(x[0]-position))<tolerance and
                      np.all(x>=self.low-tolerance) and np.all(x<=self.high+tolerance) and
                      np.max(np.linalg.norm(np.diff(x,axis=0),axis=1))<=self.config.step+tolerance)
            if feasible and np.max(np.abs(x-old))<tolerance:
                x[0]=position
                return x
        from .projection import project_with_certificate
        projected, _ = project_with_certificate(path, position, self.config.step, self.low, self.high)
        return projected

    def warm_plan(self, previous, positions, rng, noise_std=0.):
        """Shift a prior plan, repeat its tail, perturb and project.

        This is a declared reconstruction convention. The paper mentions
        warm-start perturbations but does not specify this shift/tail rule or
        a noise distribution. Gaussian noise here is not an author parameter.
        """
        previous = np.asarray(previous, dtype=float)
        positions = np.asarray(positions, dtype=float)
        if previous.shape != (len(self.values), self.config.horizon, 2):
            raise ValueError('Previous plan shape does not match configuration')
        if positions.shape != (len(self.values), 2) or not np.isfinite(previous).all():
            raise ValueError('Invalid positions or previous plan')
        if not np.isfinite(positions).all() or not np.isfinite(noise_std) or noise_std < 0:
            raise ValueError('Finite positions and nonnegative noise required')
        shifted = np.concatenate([previous[:, 1:], previous[:, -1:]], axis=1)
        shifted[:, 0] = positions
        if noise_std:
            shifted[:, 1:] += rng.normal(0, noise_std, shifted[:, 1:].shape)
        return np.array([self.project(path, pos) for path, pos in zip(shifted, positions)])

    def projected_round(self, positions, history, mode, angles, iterations=4, initial_plans=None):
        """Sequential projected ascent on the declared utility, with backtracking.

        Central differences avoid silently reusing inconsistent printed analytic
        gradients. Welfare gradients are divided by lambda_i, so numerical step
        scales match social utility. Parameters are not recovered author values.
        """
        if mode not in ('private','social','welfare'): raise ValueError(mode)
        if initial_plans is None:
            plans=np.array([self.candidates(p,a)[1] for p,a in zip(positions,angles)])
        else:
            plans=np.asarray(initial_plans,dtype=float).copy()
            if plans.shape != (len(self.values),self.config.horizon,2) or not np.isfinite(plans).all():
                raise ValueError('Invalid initial plans')
            plans=np.array([self.project(path,pos) for path,pos in zip(plans,positions)])
        diagnostics=[]
        for i in range(len(positions)):
            def score(path):
                trial=plans.copy()
                trial[i]=path
                u,v,potential=self.utilities(trial,history)
                return float(u[i] if mode=='private' else v[i] if mode=='social' else potential/self.values[i])
            before=score(plans[i])
            accepted=0
            for _ in range(iterations):
                gradient=np.zeros_like(plans[i])
                eps=1e-5
                for t in range(1,self.config.horizon):
                    for axis in range(2):
                        plus,minus=plans[i].copy(),plans[i].copy()
                        plus[t,axis]+=eps
                        minus[t,axis]-=eps
                        gradient[t,axis]=(score(plus)-score(minus))/(2*eps)
                current=score(plans[i])
                rate=.05
                for _ in range(15):
                    candidate=self.project(plans[i]+rate*gradient,positions[i])
                    delta=candidate-plans[i]
                    if np.max(np.abs(delta))<1e-10: break
                    if score(candidate)>=current+1e-4*np.sum(gradient*delta)-1e-12:
                        plans[i]=candidate
                        accepted+=1
                        break
                    rate*=.5
                else: break
            diagnostics.append(dict(agent=i,initial_score=before,final_score=score(plans[i]),accepted=accepted))
        return plans, diagnostics

    def rollout(self, mode, seed=0, steps=15, optimizer='candidate', iterations=4,
                warm_start=False, warm_noise_std=0.):
        if optimizer not in ('candidate','projected'): raise ValueError(optimizer)
        if warm_start and optimizer != 'projected':
            raise ValueError('Warm starts require projected optimization')
        if not np.isfinite(warm_noise_std) or warm_noise_std < 0:
            raise ValueError('Nonnegative finite warm-start noise required')
        if warm_noise_std and not warm_start:
            raise ValueError('Warm-start noise requires warm_start=True')
        if len(self.values) != 4:
            raise ValueError('This published-position demonstration uses four agents')
        rng = np.random.default_rng(seed)
        positions = np.array([[-1.,0.],[1.,0.],[0.,.5],[0.,-.5]])
        history = np.empty((0,2))
        paths, choices = [positions.copy()], []
        exposures = np.zeros(4)
        previous = None
        for _ in range(steps):
            angles=rng.uniform(0,2*np.pi,4)
            if optimizer=='candidate':
                plans, selected = self.plan_round(positions, history, mode, angles)
            else:
                initial = self.warm_plan(previous, positions, rng, warm_noise_std) if warm_start and previous is not None else None
                plans, selected = self.projected_round(positions, history, mode, angles, iterations, initial)
            previous = plans.copy()
            history = np.vstack([history, positions])
            positions = plans[:,1].copy()
            # Measured executed exposure uses executed history, never future plans.
            uncertainty = np.exp(-self.kernel(positions, history).sum(axis=1))
            exposures += self.hazard(positions)+self.config.beta*uncertainty
            paths.append(positions.copy())
            choices.append(selected)
        coverage = self.kernel(self.grid, np.vstack([history,positions])).sum(axis=1)
        result = dict(mode=mode, seed=seed, steps=steps, optimizer=optimizer, paths=np.asarray(paths).tolist(),
                    choices=choices, mean_uncertainty=float(np.exp(-coverage).mean()),
                    exposure=exposures.tolist(), value_weighted_exposure=float(self.values@exposures))
        if warm_start:
            result['warm_start'] = dict(noise_std=warm_noise_std,
                convention='Shift previous path; repeat last waypoint; Gaussian perturbation after first round; Euclidean projection. First round retains random-direction initialization. Not recovered author settings.')
        return result
