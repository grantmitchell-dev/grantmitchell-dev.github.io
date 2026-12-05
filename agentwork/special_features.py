import math
import os
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Protocol

import gpytorch
import torch
from gpytorch.constraints import Interval
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch.quasirandom import SobolEngine


from botorch.acquisition import qExpectedImprovement, qLogExpectedImprovement
from botorch.exceptions import BadInitialCandidatesWarning
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.test_functions import Ackley
from botorch.utils.transforms import unnormalize
from gpytorch.module import Module

from collections.abc import Callable

warnings.filterwarnings("ignore", category=BadInitialCandidatesWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.double
SMOKE_TEST = os.environ.get("SMOKE_TEST")

def eval_objective(function: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """This is a helper function we use to unnormalize and evalaute a point."""
    return function(unnormalize(x, function.bounds))

### Maintain the TuRBO state
#TuRBO needs to maintain a state, which includes the length of the trust region, success and failure counters, success and failure tolerance, etc. 
#In this tutorial we store the state in a dataclass and update the state of TuRBO after each batch evaluation. 
#**Note**: These settings assume that the domain has been scaled to $[0, 1]^d$ and that the same batch size is used for each iteration.


class HasCovarModule(Protocol):
    covar_module: Module

def compute_tr_bounds(
    x_center: torch.Tensor,
    model: HasCovarModule,
    length: float,
    dim: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tenspr]:
    """Compute this TR's box, scaled to be proportional to its own model's
    lengthscales. covar_module is a ScaleKernel(base_kernel) in some botorch
    configs, and a bare RBFKernel (no base_kernel) in others -- handle both.

    Used by both generate_candidates_for_TR (to sample candidates inside the
    box) and filter_points_in_tr (to check which observed points fall inside
    it) -- both need the identical box, since "in the trust region" must mean
    the same anisotropic region the candidates are drawn from.
    """
    assert x_center.shape == (dim,), f"x_center shape {x_center.shape} != ({dim},)"

    kernel = getattr(model.covar_module, "base_kernel", model.covar_module)
    if not hasattr(kernel, "lengthscale") or kernel.lengthscale is None:
        raise TypeError(
            f"{type(kernel).__name__} has no usable `lengthscale` -- this function "
            "assumes a single stationary kernel (optionally wrapped in ScaleKernel), "
            "not a composite kernel (e.g. AdditiveKernel/ProductKernel) or a kernel type "
            "without a lengthscale."
        )
    weights = kernel.lengthscale.squeeze().detach()
    if weights.shape != (dim,):
        raise ValueError(
            f"lengthscale shape {tuple(kernel.lengthscale.shape)} squeezes to "
            f"{tuple(weights.shape)}, expected ({dim},) -- kernel likely was not "
            f"constructed with ard_num_dims={dim} (a shared, non-ARD lengthscale "
            "can't be used to weight the trust region per-dimension)."
        )
    weights = weights / weights.mean()
    weights = weights / torch.prod(weights.pow(1.0 / len(weights)))
    tr_lb = torch.clamp(x_center - weights * length / 2.0, 0.0, 1.0)
    tr_ub = torch.clamp(x_center + weights * length / 2.0, 0.0, 1.0)
    return tr_lb, tr_ub, weights

@dataclass
class TurboState:
    """Turbo state used to track the recent history of the trust region."""
    tr_id: int
    dim: int
    batch_size: int
    center: Optional[torch.Tensor] = None  # this TR's current best point, in [0, 1]^dim
    length: float = 0.8
    length_min: float = 0.5**7
    length_max: float = 1.6
    failure_counter: int = 0
    failure_tolerance: int = float("nan")  # Note: Post-initialized
    success_counter: int = 0
    success_tolerance: int = 3  # Note: The original paper uses 3 (was OG 10)
    best_value: float = -float("inf")
    restart_triggered: bool = False
    total_inputs: Optional[torch.Tensor] = None
    total_outputs: Optional[torch.Tensor] = None
    active_in_region_inputs: Optional[torch.Tensor] = None
    active_in_region_outputs: Optional[torch.Tensor] = None

    def __post_init__(self):
        """Post-initialize the state of the trust region."""
        self.failure_tolerance = math.ceil(
            #max([4.0 / self.batch_size, float(self.dim) / self.batch_size])
            max(5, self.dim)
        )

#SEE THIS FOR SHAPES
def update_state(
    state: TurboState,
    Y_next: torch.Tensor,
    failure_charge: Optional[int] = None,   # CHANGE (D9): override the failure increment
) -> Tuple[TurboState, torch.Tensor, torch.Tensor]:
    """Update the state of the trust region based on the new function values.

    Y_next may be empty (shape (0,)) for a STARVED TR — one that won zero slots
    in this round's joint Thompson pool. In that case there is no improvement by
    definition, and `failure_charge` sets how many failures to charge (the D9
    knob). When Y_next is non-empty, failure_charge is normally left None and the
    natural batch size q_l is charged, exactly as before.
    """
    q_l = Y_next.shape[0]

    # A starved TR (empty Y_next) never improves; guard max() against empty input.
    improved = (q_l > 0) and (max(Y_next) > state.best_value + 1e-3 * math.fabs(state.best_value))

    if improved:
        state.success_counter += 1
        state.failure_counter = 0
    else:
        state.success_counter = 0
        # CHANGE (D9): charge the override if given, else the natural batch size.
        state.failure_counter += failure_charge if failure_charge is not None else q_l

    if state.success_counter == state.success_tolerance:      # Expand
        state.length = min(2.0 * state.length, state.length_max)
        state.success_counter = 0
    elif state.failure_counter >= state.failure_tolerance:    # Shrink
        state.length /= 2.0
        state.failure_counter = 0

    # CHANGE: only fold a real observation into best_value. On the starved path
    # there's nothing to fold, and max() on empty Y_next would throw.
    if q_l > 0:
        state.best_value = max(state.best_value, max(Y_next).item())

    if state.length < state.length_min:
        state.restart_triggered = True

    return state, state.length, state.best_value

#log the points the model has used
def filter_for_points_in_tr(state: TurboState, X: torch.Tensor, Y: torch.Tensor, model: HasCovarModule):
    state.total_inputs = X
    state.total_outputs = Y

    x_center = state.center
    tr_lb, tr_ub, _ = compute_tr_bounds(x_center, model, state.length, state.dim)

    in_tr = ((X >= tr_lb) & (X <= tr_ub)).all(dim=-1)  # bool tensor, shape (n,)
    X_in_tr = X[in_tr]
    Y_in_tr = Y[in_tr]

    if X_in_tr.shape[0] > 0:
        state.active_in_region_inputs = X_in_tr
        state.active_in_region_outputs = Y_in_tr
    else:
        # No owned points currently fall inside the box (e.g. a TR that just
        # shrank hard) -- fall back to the full owned set rather than handing
        # callers an empty training set.
        state.active_in_region_inputs = X
        state.active_in_region_outputs = Y

    return

#Generate initial points
def get_initial_points(dim: int, n_pts: int, TR_num: int, seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate initial points using Sobol sequence, tagged by trust region.

    Draws n_pts * TR_num points from a single Sobol sequence, then assigns each
    point to a trust region by interleaving (point i -> TR i % TR_num). Interleaving
    keeps each TR's subset spread evenly across the sequence, rather than each TR
    getting a contiguous chunk that may be locally clustered.
    """
    sobol = SobolEngine(dimension=dim, scramble=True, seed=seed)
    TR_scaled_sample = n_pts * TR_num
    X_init = sobol.draw(n=TR_scaled_sample).to(dtype=dtype, device=device)
    tr_labels = torch.arange(TR_scaled_sample, device=device) % TR_num
    return X_init, tr_labels

def restart_initialization(dim: int, n_pts: int, seed: int = 0) -> torch.Tensor:
    """Generate restarted initial points for a killed TR using Sobol sequence."""


    'ADDING: In the Restart Placement Design: Coverage-Aware Gaussian Bump Field'


    sobol = SobolEngine(dimension=dim, scramble=True, seed=seed)
    return sobol.draw(n=n_pts).to(dtype=dtype, device=device)

def restart_region(
    tr_id: int,
    X_new: torch.Tensor,
    Y_new: torch.Tensor,
    dim: int,
    batch_size: int,
) -> TurboState:
    """Re-seed a killed trust region from a fresh, already-evaluated Sobol batch
    (X_new/Y_new from restart_initialization + eval_objective). Builds a brand new
    TurboState — length/counters/best_value/center all reset — rather than updating
    the old one, since a restart abandons the old local optimum entirely.

    Caller is responsible for: swapping this into states[tr_id], refitting that TR's
    GP on only X_new/Y_new (not its pre-restart history), and still appending
    X_new/Y_new/tr_id to the global X_all/Y_all/tr_labels_all bookkeeping."""
    best_idx = Y_new.argmax()
    return TurboState(
        tr_id=tr_id,
        dim=dim,
        batch_size=batch_size,
        center=X_new[best_idx].clone(),
        best_value=Y_new[best_idx].item(),
    )

def initalizers_to_regions(
        X_init: torch.Tensor,
        Y_init: torch.Tensor,
        tr_labels: torch.Tensor,
        TR_num: int,
        dim: int,
        batch_size: int,
        X_all: torch.Tensor,
        Y_all: torch.Tensor,
        tr_labels_all: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[TurboState]]:
    """Build one TurboState per trust region, seeded from its own slice of the
    initial Sobol points. Each state owns its tr_id and its current center,
    so it's the single source of truth for everything about that TR."""

    states = []
    for i in range(TR_num):
        label = tr_labels == i
        X_i = X_init[label]
        Y_i = Y_init[label]
        best_idx_i = Y_i.argmax()

        state_i = TurboState(
            tr_id=i,
            dim=dim,
            batch_size=batch_size,
            center=X_i[best_idx_i].clone(),
            best_value=Y_i[best_idx_i].item(),
        )
        X_all = torch.cat([X_all, X_i], dim=0)
        Y_all = torch.cat([Y_all, Y_i], dim=0)
        # FIX: tr_labels_all is a torch.Tensor (no .append method), and `label` was
        # a full-length boolean mask, not an integer tr_id aligned with X_i/Y_i.
        # Concatenate a properly tr_id-tagged, correctly-sized tensor instead.
        tr_labels_all = torch.cat(
            [tr_labels_all, torch.full((X_i.shape[0],), i, dtype=torch.long)], dim=0
        )
        states.append(state_i)

    return X_all, Y_all, tr_labels_all, states

#Generate a local candidate pool for one trust region
def generate_candidates_for_TR(
    state_i: TurboState,
    model: SingleTaskGP,  # this TR's own GP, fit only on its own observed data
    n_candidates: int,
) -> torch.Tensor:
    """Draw a local Sobol candidate pool inside one trust region's box, perturbed
    around its own center. Selection happens later, jointly across all TRs, in
    generate_batch — this only produces the pool."""
    x_center = state_i.center
    dim = x_center.shape[-1]

    tr_lb, tr_ub, _ = compute_tr_bounds(x_center, model, state_i.length, dim)

    sobol = SobolEngine(dim, scramble=True)
    pert = sobol.draw(n_candidates).to(dtype=dtype, device=device)
    pert = tr_lb + (tr_ub - tr_lb) * pert

    # Perturbation mask: only swap in the drawn value on a subset of coordinates,
    # so candidates stay a local variation on the center instead of resampling
    # every dimension at once (which would land near a box corner in high-D).
    prob_perturb = min(20.0 / dim, 1.0)
    mask = torch.rand(n_candidates, dim, dtype=dtype, device=device) <= prob_perturb
    ind = torch.where(mask.sum(dim=1) == 0)[0]
    # FIX: was `torch.randint(0, dim - 1, ...)`, whose exclusive upper bound meant
    # dimension index `dim - 1` could never be chosen for the forced perturbation.
    mask[ind, torch.randint(0, dim, size=(len(ind),), device=device)] = 1

    X_cand = x_center.expand(n_candidates, dim).clone()
    X_cand[mask] = pert[mask]
    return X_cand


NUM_RESTARTS = 10 if not SMOKE_TEST else 2
RAW_SAMPLES = 512 if not SMOKE_TEST else 4


def generate_batch(
    states: List[TurboState],
    models: List[SingleTaskGP],  # models[i] is the GP fit only on states[i]'s own data
    batch_size: int,
    n_candidates: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pool every trust region's candidates and jointly Thompson-sample a batch.

    Each TR's candidates are scored under its own GP (models is index-aligned with
    states — models[i] must be fit only on states[i]'s own observed data). For each
    of the batch_size draws, every TR contributes one posterior sample path over its
    own candidates; those paths are pooled across TRs and the argmax is taken without
    replacement, so a batch can mix points from different TRs based on where each
    TR's own posterior is largest. Returns (X_next, tr_ids_next): X_next is
    (batch_size, dim); tr_ids_next[j] is the tr_id that contributed X_next[j], for
    routing the evaluations back to their trust regions once the true objective is run.
    """

    "Should be already adjusted for TuRBO-m"
    
    dim = states[0].center.shape[-1]
    if n_candidates is None:
        n_candidates = min(5000, max(2000, 200 * dim))

    X_cand_parts = []
    tr_id_parts = []
    sample_parts = []
    for state_i, model_i in zip(states, models):
        X_cand_i = generate_candidates_for_TR(state_i, model_i, n_candidates)
        X_cand_parts.append(X_cand_i)
        tr_id_parts.append(
            torch.full((n_candidates,), state_i.tr_id, dtype=torch.long, device=device)
        )
        with torch.no_grad():
            posterior_i = model_i.posterior(X_cand_i) #CHECK THAT THIS IS ACTUALLY THOMPSON-samplin
            sample_parts.append(posterior_i.rsample(torch.Size([batch_size])).squeeze(-1))  # (batch_size, n_candidates)

    X_cand = torch.cat(X_cand_parts, dim=0)
    cand_tr_ids = torch.cat(tr_id_parts, dim=0)
    samples = torch.cat(sample_parts, dim=1)  # (batch_size, n_total_cand)

    chosen = set()
    next_idx = []
    for b in range(batch_size):
        vals = samples[b].clone()
        if chosen:
            vals[list(chosen)] = -float("inf")
        idx = int(vals.argmax().item())
        chosen.add(idx)
        next_idx.append(idx)
    next_idx = torch.tensor(next_idx, device=device)

    X_next = X_cand[next_idx]
    tr_ids_next = cand_tr_ids[next_idx]
    return X_next, tr_ids_next

# def route_batch_to_regions(
#     states: List[TurboState],
#     X_all: torch.Tensor,
#     Y_all: torch.Tensor,
#     tr_labels_all: torch.Tensor,
#     X_next: torch.Tensor,
#     Y_next: torch.Tensor,
#     tr_ids_next: torch.Tensor,
# ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.tensor, torch.tensor]:
#     """After evaluating a batch on the true objective, append it to the pooled
#     bookkeeping arrays (X_all/Y_all/tr_labels_all — a record of every point ever
#     evaluated and which TR it belongs to) and update each trust region's own
#     state/center using only the points that were routed to it this round.

#     Note: X_all/Y_all are pooled bookkeeping only, not shared training data — each
#     TR's own GP must be refit on just its own slice, e.g.:
#         mask = tr_labels_all == state_i.tr_id
#         refit model_i on X_all[mask], Y_all[mask]
#     """
#     X_all = torch.cat([X_all, X_next], dim=0)
#     Y_all = torch.cat([Y_all, Y_next], dim=0)
#     tr_labels_all = torch.cat([tr_labels_all, tr_ids_next], dim=0)

#     lengths = torch.tensor([], dtype=torch.double)   # (n, d)
#     centers = torch.tensor([], dtype=torch.double)   # (n, d)

#     for state_i in states:
#         own_mask = tr_ids_next == state_i.tr_id
#         if not own_mask.any():
#             continue
#         state_i, state_i.length, state_i.best_value = update_state(state_i, Y_next[own_mask], )

#         state_i.center
    
#         lengths = torch.cat([lengths, state_i.length], dim=0)
#         centers = torch.cat([centers, state_i.center], dim=0)
        
#     return X_all, Y_all, tr_labels_all, lengths, centers

def route_batch_to_regions(
    states: List["TurboState"],
    X_all: torch.Tensor,
    Y_all: torch.Tensor,
    tr_labels_all: torch.Tensor,
    X_next: torch.Tensor,
    Y_next: torch.Tensor,
    tr_ids_next: torch.Tensor,
    history: Optional[Dict[int, List[dict]]] = None,   # accumulates persistently across calls
    iteration: Optional[int] = None,                   # CHANGE (grp 1): explicit round index for each record
    lengthscales_by_tr: Optional[Dict[int, torch.Tensor]] = None,  # CHANGE (grp 3): per-TR fitted GP lengthscales (dim,), unit-cube scale
    starvation_penalty: str = "single",                # CHANGE (grp 4 / D9): "single" | "batch" | "none", "batch" is the original harsh 
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Routes a freshly evaluated batch back to the trust regions that own it,
    updates each active TR's state, and (optionally) appends a full per-round
    record to `history`.

    NOTE (grp 2): this function no longer unnormalizes anything. Every logged
    value is in unit-cube [0,1]^d scale. Convert to original units at plot time
    with a single unnormalize() call. This keeps center and length in ONE
    coordinate system instead of mixing normalized length with unnormalized
    center.

    lengthscales_by_tr (grp 3): if provided, each record gets an anisotropic
    per-dimension side-length vector L_i = lambda_i * L / (prod lambda_j)^(1/d).
    If omitted, records fall back to the scalar length and the phase-4 coverage
    bumps will be round. Pass this in from the caller that holds each TR's
    fitted GP.

    starvation_penalty (grp 4 / D9): controls what happens to a TR that won
    ZERO slots this round (its posterior draws lost the joint Thompson pool).
    Both the sampled and starved paths now go through update_state — the starved
    path just calls it with an empty batch and a chosen failure_charge, so there
    is no parallel copy of the counter/shrink/restart logic to drift.
      "batch"  = charge batch_size failures (original behavior; at low d this
                 halves the TR almost every starved round and kills it fast).
      "single" = charge one failure per starved round (gentler; default).
      "none"   = charge 0; starvation never shrinks or kills the TR on its own.
                 TR freezes in place but stays alive.

    Returns:
      X_all, Y_all, tr_labels_all : the pooled arrays with this batch appended
      lengths : (n_active,) scalar base length per active TR this round
      centers : (n_active, dim) updated center per active TR this round
    """
    X_all = torch.cat([X_all, X_next], dim=0)
    Y_all = torch.cat([Y_all, Y_next], dim=0)
    tr_labels_all = torch.cat([tr_labels_all, tr_ids_next], dim=0)

    lengths_list = []
    centers_list = []

    for state_i in states:
        own_mask = tr_ids_next == state_i.tr_id
        slots_won = int(own_mask.sum())          # CHANGE (grp 1): raw material for wasted-budget metric
        trigger = None                           # CHANGE (grp 1): filled in per branch below

        prev_length = state_i.length             # capture BEFORE update to classify expand/shrink
        prev_best_value = state_i.best_value      # capture BEFORE update_state mutates it

        if own_mask.any():
            own_X = X_next[own_mask]
            own_Y = Y_next[own_mask]

            state_i, state_i.length, state_i.best_value = update_state(state_i, own_Y)

            # Only move the center if THIS batch actually produced the new best —
            # otherwise the old best point (already in state_i.center) still stands.
            if state_i.best_value > prev_best_value:
                best_idx_local = own_Y.argmax()
                state_i.center = own_X[best_idx_local].clone()
                trigger = "recenter"             # CHANGE (grp 1)
            elif state_i.length > prev_length:
                trigger = "expand"               # CHANGE (grp 1)
            elif state_i.length < prev_length:
                trigger = "shrink"               # CHANGE (grp 1)
            else:
                trigger = "hold"                 # CHANGE (grp 1)
        else:
            # Zero-slot / starved TR. Stock TuRBO skips these entirely, so their
            # counters freeze and restart can never fire — a box stuck forever.
            # CHANGE (grp 4 / D9): route through update_state with an EMPTY batch
            # so the counter/shrink/restart logic is literally the same code as
            # the sampled path. The knob only picks the failure charge; the size
            # matters because at low d a batch_size charge halves the TR almost
            # every starved round and is very likely what produces the swarm of
            # dead edge-boxes.
            trigger = "starved"                  # CHANGE (grp 1)

            if starvation_penalty == "none":
                charge = 0
            elif starvation_penalty == "batch":
                charge = state_i.batch_size
            else:                                 # "single" (default)
                charge = 1

            empty_Y = Y_next[own_mask]           # shape (0,) — own_mask all False here
            state_i, state_i.length, state_i.best_value = update_state(
                state_i, empty_Y, failure_charge=charge,
            )

        lengths_list.append(state_i.length)   # python float, scalar base length per TR
        centers_list.append(state_i.center)    # (dim,) tensor, UNIT-CUBE scale

        if history is not None:
            # CHANGE (grp 2): log in normalized space only — no unnormalize here.
            center_for_log = state_i.center.detach().clone()

            # CHANGE (grp 3): compute anisotropic per-dim side lengths if we were
            # handed this TR's fitted lengthscales; else fall back to scalar.
            side_lengths = None
            if lengthscales_by_tr is not None and state_i.tr_id in lengthscales_by_tr:
                lam = lengthscales_by_tr[state_i.tr_id].detach().clone()  # (dim,)
                d = lam.numel()
                geo_mean = lam.prod() ** (1.0 / d)
                side_lengths = (lam / geo_mean) * state_i.length          # (dim,)

            history.setdefault(state_i.tr_id, []).append({
                "iteration": iteration,          # CHANGE (grp 1)
                "center": center_for_log,        # unit-cube (dim,)
                "length": state_i.length,        # scalar base length, unit-cube
                "side_lengths": side_lengths,    # CHANGE (grp 3): (dim,) or None
                "trigger": trigger,              # CHANGE (grp 1)
                "slots_won": slots_won,          # CHANGE (grp 1)
                "restarted": False,              # restarts logged separately at restart_region call site
            })

    lengths = torch.tensor(lengths_list, dtype=torch.double)  # (n_active,)
    centers = (torch.stack(centers_list, dim=0) if centers_list
               else torch.empty(0, X_next.shape[-1], dtype=torch.double))  # (n_active, dim)

    return X_all, Y_all, tr_labels_all, lengths, centers

def unnormalize(x_unit, bounds):
    lowers, uppers = bounds[0], bounds[1]
    return lowers + x_unit * (uppers - lowers)

def log_tr_state(history, state: TurboState, bounds, restarted: bool = False):
    center_raw = unnormalize(state.center.detach().clone(), bounds)
    entry = {
        "center": center_raw,
        "length": state.length,       # plain float, no .detach() needed
        "restarted": restarted,        # passed explicitly, not read from state
    }
    history.setdefault(state.tr_id, []).append(entry)


def process_restarts(
    states: List[TurboState],
    function: Callable[[torch.Tensor], torch.Tensor],  # must carry .bounds, like eval_objective expects
    dim: int,
    n_init: int,
    batch_size: int,
    X_all: torch.Tensor,
    Y_all: torch.Tensor,
    tr_labels_all: torch.Tensor,
    history: Optional[Dict[int, List[dict]]] = None,
    bounds: Optional[torch.Tensor] = None,
    verbose: bool = True,
) -> Tuple[List[TurboState], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Re-seed every TR whose restart_triggered flag is set (raised by update_state /
    route_batch_to_regions once its length collapses below length_min). For each
    triggered TR: draw a fresh Sobol batch (restart_initialization), evaluate it on
    the true objective, build a brand-new TurboState from it (restart_region), swap
    that state into `states` in place, and fold the new points into the global
    bookkeeping (X_all/Y_all/tr_labels_all) and plotting history.

    `states` is mutated in place (triggered entries are replaced); the tensors are
    rebound, not mutated, so the updated X_all/Y_all/tr_labels_all must be taken
    from the return value.
    """
    for i, state_i in enumerate(states):
        if not state_i.restart_triggered:
            continue

        if verbose:
            print(f"  [RESTART] TR {state_i.tr_id + 1} length={state_i.length:.2e} < "
                  f"length_min={state_i.length_min:.2e} -> re-seeding")

        X_new = restart_initialization(dim, n_init)
        Y_new = eval_objective(function=function, x=X_new)

        new_state = restart_region(
            tr_id=state_i.tr_id, X_new=X_new, Y_new=Y_new,
            dim=dim, batch_size=batch_size,
        )
        states[i] = new_state

        new_labels = torch.full((X_new.shape[0],), state_i.tr_id, dtype=torch.long)
        X_all = torch.cat([X_all, X_new], dim=0)
        Y_all = torch.cat([Y_all, Y_new], dim=0)
        tr_labels_all = torch.cat([tr_labels_all, new_labels], dim=0)

        if history is not None:
            log_tr_state(history, new_state, bounds, restarted=True)

    return states, X_all, Y_all, tr_labels_all

