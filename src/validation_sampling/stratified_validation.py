"""Fixed-cost, mean-preserving validation allocation.

A plan is fixed BEFORE observing its candidate. Within each stratum, a simple
random sample of items receives one execution, or every item receives balanced
repetitions. Measured residuals receive inverse-inclusion weights; skipped cells
keep their predictable baseline. Every item retains weight 1/N in the host's
mean. Corrected subscores may be outside [0,1]; clipping would introduce bias.

Allocation minimizes a learned variance surrogate in this restricted family,
not arbitrary adaptive-search regret. No confidence-certificate or new host
selection rule is imposed. Unit cost means one actual fresh rollout.
"""
from __future__ import annotations
from dataclasses import dataclass
import heapq
import numpy as np

@dataclass(frozen=True)
class Plan:
    counts: np.ndarray
    inclusion: np.ndarray
    baseline: np.ndarray
    stratum_budgets: tuple[int, ...]
    predicted_variance: float

    @property
    def cost(self):
        return int(self.counts.sum())

    @property
    def expanded_items(self):
        return np.repeat(np.arange(len(self.counts)), self.counts)

    def estimate(self, outcomes):
        """Full corrected vector; outcomes must follow expanded_items exactly."""
        y=np.asarray(outcomes,dtype=float)
        if y.ndim!=1 or len(y)!=self.cost or not np.all(np.isfinite(y)) or np.any((y<0)|(y>1)):
            raise ValueError('Expected one finite [0,1] outcome per planned rollout')
        sums=np.bincount(self.expanded_items,weights=y,minlength=len(self.counts))
        full=self.baseline.copy()
        measured=self.counts>0
        means=sums[measured]/self.counts[measured]
        full[measured]+=(means-self.baseline[measured])/self.inclusion[measured]
        return full


def stratum_variance(size: int,budget: int,noise: float,residual: float):
    """N^2 times expected score variance; known-parameter formula.

    residual is the finite-population sample variance (ddof=1) of p_i-m_i
    within this stratum; noise is mean p_i(1-p_i). Budget is actual rollouts.
    """
    if not 1<=budget or size<1 or noise<0 or residual<0:
        raise ValueError('Invalid variance design')
    if budget<size:
        return size*size*(noise+(1-budget/size)*residual)/budget
    r,t=divmod(budget,size)
    return noise*((size-t)/r+t/(r+1))


class StratifiedValidation:
    def __init__(self,baseline,groups,noise,residual,global_residual=None):
        self.baseline=np.asarray(baseline,dtype=float).copy()
        self.groups=tuple(np.asarray(g,dtype=int).copy() for g in groups)
        self.noise=np.asarray(noise,dtype=float).copy()
        self.residual=np.asarray(residual,dtype=float).copy()
        self.N=len(self.baseline)
        self.global_residual=global_residual
        if self.N<1 or not np.all(np.isfinite(self.baseline)) or np.any((self.baseline<0)|(self.baseline>1)):
            raise ValueError('Baseline must be a nonempty finite [0,1] vector')
        if not self.groups or any(len(g)==0 for g in self.groups):raise ValueError('Empty group')
        if not np.array_equal(np.sort(np.concatenate(self.groups)),np.arange(self.N)):
            raise ValueError('Groups must partition the validation items')
        if len(self.noise)!=len(self.groups) or len(self.residual)!=len(self.groups):raise ValueError('Wrong moments')
        if np.any(self.noise<0) or np.any(self.residual<0) or not np.all(np.isfinite(self.noise+self.residual)):
            raise ValueError('Invalid moments')

    @classmethod
    def fit(cls,calibration,noise_bins=4,residual_bins=2):
        """Calibration is C x N x R fresh observations of PRIOR candidates.

        No evaluation/audit candidate is used in the fit. This calibration is a
        learned predictive model, not an oracle. The estimator remains unbiased
        conditional on calibration even if these moments transfer poorly.
        """
        y=np.asarray(calibration,dtype=float)
        if y.ndim!=3 or y.shape[0]<2 or y.shape[2]<2 or not np.all(np.isfinite(y)) or np.any((y<0)|(y>1)):
            raise ValueError('Need at least two prior candidates and two repeats in [0,1]')
        C,N,R=y.shape
        p=y.mean(axis=2);m=p.mean(axis=0)
        within=y.var(axis=2,ddof=1)
        v=within.mean(axis=0)
        # Mild shrinkage prevents an all-equal finite pilot declaring zero noise.
        v=(C*(R-1)*v+2*m*(1-m))/(C*(R-1)+2)
        item_u=np.maximum(0.,p.var(axis=0,ddof=1)-within.mean(axis=0)/R)
        groups=[]
        for block in np.array_split(np.argsort(v,kind='stable'),min(noise_bins,N)):
            order=block[np.argsort(item_u[block],kind='stable')]
            groups.extend(g for g in np.array_split(order,min(residual_bins,len(order))) if len(g))
        noise=[];residual=[]
        for g in groups:
            noise.append(float(v[g].mean()))
            if len(g)==1:residual.append(0.);continue
            # Correct the observed within-stratum residual variance for finite
            # calibration executions, then predict a new candidate vs its pooled
            # baseline. This moment model assumes an exchangeable candidate pool.
            raw=float(np.var(p[:,g]-m[g],axis=1,ddof=1).mean())
            estimation_noise=float((within[:,g]/R).mean())
            latent=max(0.,raw-(1-1/C)*estimation_noise)
            residual.append((C+1)/(C-1)*latent+estimation_noise/C)
        raw=float(np.var(p-m,axis=1,ddof=1).mean()) if N>1 else 0.
        estimation_noise=float((within/R).mean())
        global_residual=((C+1)/(C-1)*max(0.,raw-(1-1/C)*estimation_noise)+estimation_noise/C) if N>1 else 0.
        return cls(m,groups,noise,residual,global_residual=global_residual)

    def allocate(self,budget,repeat_only=False,max_reps=None,min_inclusion=0.):
        if int(budget)!=budget:raise ValueError('Budget must be integer rollouts')
        if not 0<=min_inclusion<=1:raise ValueError('Invalid inclusion floor')
        sizes=np.array([len(g) for g in self.groups])
        b=sizes.copy() if repeat_only else np.maximum(1,np.ceil(min_inclusion*sizes).astype(int))
        if budget<int(b.sum()):raise ValueError('Budget below minimum design cost')
        caps=sizes*int(max_reps) if max_reps is not None else np.full(len(sizes),int(budget))
        if max_reps is not None and (int(max_reps)!=max_reps or max_reps<1):raise ValueError('Invalid repeat cap')
        if budget>int(caps.sum()):raise ValueError('Budget exceeds archive/rollout capacity')
        def marginal(h):
            return (stratum_variance(int(sizes[h]),int(b[h]),self.noise[h],self.residual[h])-
                    stratum_variance(int(sizes[h]),int(b[h]+1),self.noise[h],self.residual[h]))
        heap=[(-marginal(h),h) for h in range(len(b)) if b[h]<caps[h]]
        heapq.heapify(heap)
        for _ in range(int(budget-b.sum())):
            _,h=heapq.heappop(heap);b[h]+=1
            if b[h]<caps[h]:heapq.heappush(heap,(-marginal(h),h))
        return b

    def plan(self,budget,rng,*,repeat_only=False,max_reps=None,group_budgets=None,twin=False,min_inclusion=0.):
        if group_budgets is not None and not np.all(np.asarray(group_budgets)==np.asarray(group_budgets,dtype=int)):
            raise ValueError('Group budgets must be integers')
        b=self.allocate(budget,repeat_only,max_reps,min_inclusion) if group_budgets is None else np.asarray(group_budgets,dtype=int)
        if len(b)!=len(self.groups) or b.sum()!=budget or np.any(b<1):raise ValueError('Invalid group budgets')
        sizes=np.array([len(g) for g in self.groups])
        if repeat_only and np.any(b<sizes):raise ValueError('Repeat-only plan cannot skip')
        if not 0<=min_inclusion<=1 or np.any(np.minimum(1,b/sizes)<min_inclusion):raise ValueError('Inclusion floor violated')
        if max_reps is not None and (max_reps<1 or int(max_reps)!=max_reps or np.any(b>sizes*max_reps)):raise ValueError('Repeat cap violated')
        groups=self.groups
        if twin:
            perm=rng.permutation(self.N);groups=tuple(perm[g] for g in groups)
        counts=np.zeros(self.N,dtype=int);pi=np.zeros(self.N)
        for g,B in zip(groups,b):
            n=len(g)
            if B<n:
                counts[rng.choice(g,size=int(B),replace=False)]=1
                pi[g]=B/n
            else:
                r,t=divmod(int(B),n);counts[g]=r
                if t:counts[rng.choice(g,size=t,replace=False)]+=1
                pi[g]=1.
        pred=sum(stratum_variance(len(g),int(B),v,u) for g,B,v,u in zip(self.groups,b,self.noise,self.residual))/self.N**2
        # The original learned moments no longer describe permuted groups.
        if twin:pred=float('nan')
        return Plan(counts,pi,self.baseline.copy(),tuple(int(x) for x in b),float(pred))

    def uniform(self,budget,rng,max_reps=None):
        model=StratifiedValidation(self.baseline,[np.arange(self.N)],
            [float(np.average(self.noise,weights=[len(g) for g in self.groups]))],
            [self.global_residual or 0.])
        plan=model.plan(budget,rng,max_reps=max_reps)
        if budget<self.N and self.global_residual is None:
            return Plan(plan.counts,plan.inclusion,plan.baseline,plan.stratum_budgets,float('nan'))
        return plan


def exact_variance(probabilities,baseline,groups,budgets):
    """Known-parameter scalar-score variance over fresh masks and executions."""
    p=np.asarray(probabilities);m=np.asarray(baseline);N=len(p)
    return sum(stratum_variance(len(g),int(B),float(np.mean(p[g]*(1-p[g]))),
                   float(np.var(p[g]-m[g],ddof=1)) if len(g)>1 else 0.)
               for g,B in zip(groups,budgets))/N**2
