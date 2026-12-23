"""
Tidepool -- simulation engine (no rendering).

An open-ended artificial-life / cellular-automaton experiment with
neural-network agents. This module contains ONLY neutral physics and
evolution. There are no authored goals, no scripted higher-level
behaviors, no named structures, and no win state. Anything higher-level
(paths, barriers, enclosures, water-crossings, territories, coordination)
must emerge from evolution and the deposit/physics rules -- or not appear.

Design priorities, in strict order:
  (1) correct emergent / evolutionary mechanics
  (2) honest instrumentation
  (3) visual clarity  (handled in the UI layer, tidepool.py)

The engine is deliberately kept separate from pygame so it can be run
headlessly for testing and batch experiments.
"""

from __future__ import annotations
import uuid
import numpy as np
from dataclasses import dataclass, field, asdict


# --------------------------------------------------------------------------
# Parameters. Everything an experimenter can turn is here. Defaults are
# chosen only for ecological VIABILITY (a population that neither instantly
# dies nor explodes) -- NOT to bias the system toward any hoped-for
# emergent outcome.
# --------------------------------------------------------------------------
@dataclass
class Params:
    grid: int = 120
    seed: int = 1

    # --- food / fish (regrowth is linear per tick up to a cap) ---
    food_cap: float = 1.0
    fish_cap: float = 1.0
    food_regrow: float = 0.004      # land food regrow per tick
    fish_regrow: float = 0.010      # fish regrow per tick (faster than land)
    food_energy: float = 42.0       # energy gained per unit consumed
    max_intake: float = 0.6         # max food units eaten per consume action

    # --- energy budget ---
    start_energy: float = 110.0
    base_metabolism: float = 0.55   # energy lost per tick just by existing
    water_upkeep: float = 1.2       # EXTRA per-tick upkeep while standing on water
    move_base_cost: float = 0.35    # energy to step into a normal land cell
    water_cross_cost: float = 3.0   # EXTRA energy to step into a water cell
    move_cost_floor: float = 0.05   # a step can never cost less than this

    # --- deposits (two types with OPPOSITE movement effects) ---
    # Type LOWER reduces the cost of moving through a cell.
    # Type RAISE increases it. They are just deposit types; not road/wall.
    deposit_lower_mag: float = 0.30  # how much a LOWER deposit reduces move cost
    deposit_raise_mag: float = 2.20  # how much a RAISE deposit increases move cost
    deposit_cost: float = 1.5        # energy cost of an add/remove deposit action

    # --- shelter physics (general local enclosure rule) ---
    # A cell is "sheltered" if the proportion of cells within shelter_radius
    # whose movement cost exceeds barrier_threshold is >= shelter_frac.
    shelter_radius: int = 2
    shelter_frac: float = 0.45
    shelter_bonus: float = 0.5       # fraction of base metabolism waived when sheltered

    # --- crowding interference (neutral density physics) ---
    # Co-located / adjacent agents impose an energy cost on one another.
    # This is the ONLY agent-agent interaction and it is symmetric physics,
    # not scripted aggression. It is what "harmed by nearby agent" senses.
    crowd_free: int = 1              # this many neighbors are free
    crowd_cost: float = 0.6          # energy per neighbor above crowd_free
    harm_threshold: float = 0.9      # crowd loss above this trips the harmed flag
    harm_hold: int = 20              # ticks the harmed flag lingers

    # --- reproduction / mutation / lineage ---
    repro_threshold: float = 190.0   # min energy to reproduce
    repro_cost: float = 95.0         # energy parent spends to reproduce
    offspring_energy: float = 72.0   # energy the newborn starts with
    mutation_rate: float = 0.05      # std-dev of gaussian weight perturbation
    lineage_split: float = 0.9       # accumulated mutation magnitude for a new shade

    # --- population bounds ---
    start_pop: int = 100
    max_pop: int = 4000              # hard cap so arrays stay bounded

    # --- run control ---
    end_tick: int = 0                # tick at which a driver should pause; 0 = indefinite

    # --- misc physics ---
    death_return_frac: float = 0.6   # fraction of corpse value returned to local food
    body_value: float = 60.0         # nominal corpse value (energy at death is ~0)
    loss_threshold: float = 2.0      # single-tick energy drop that counts as "significant"

    # --- action thresholds (network outputs are tanh in [-1, 1]) ---
    consume_thr: float = 0.0
    reproduce_thr: float = 0.2
    deposit_thr: float = 0.5         # |deposit_op| above this triggers add/remove
    move_deadzone: float = 0.25      # |move output| below this = no motion on that axis

    # --- network shape ---
    hidden: int = 12

    # --- instrumentation ---
    record_interval: int = 5         # ticks between time-series records
    cluster_sample: int = 250        # max agents sampled for behavioral clustering
    cluster_threshold: float = 0.32  # distance threshold for greedy clustering

    def copy(self) -> "Params":
        return Params(**asdict(self))


# Deposit type codes stored in the deposit layer.
DEP_NONE = 0
DEP_LOWER = 1
DEP_RAISE = 2

# Number of network inputs / outputs (see Sim._sense for the layout).
# inputs: energy(1) + food3x3(9) + fish3x3(9) + deposit3x3(9)
#         + area_agent_count(1) + local_neighbors(1) + is_water(1) + bias(1)
#         + mem_vec_food(2) + mem_vec_loss(2) + mem_harmed(1)
N_INPUTS = 37
MEM_SLICE = slice(32, 37)   # the 5 memory inputs (gated by MEMORY_ENABLED)
# outputs: move_x, move_y, consume, reproduce, deposit_op, deposit_type
N_OUTPUTS = 6
OUT_MVX, OUT_MVY, OUT_CONSUME, OUT_REPRO, OUT_DEP_OP, OUT_DEP_TYPE = range(6)


def _hsv_to_rgb(h, s, v):
    """Vectorized HSV->RGB. h,s,v are arrays in [0,1]. Returns (N,3) uint8."""
    h = np.asarray(h, dtype=np.float64) % 1.0
    s = np.asarray(s, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    i = np.floor(h * 6.0).astype(int)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i = i % 6
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _integral(mask):
    """Summed-area table with a zero top/left border. mask: (H,W) numeric."""
    ii = np.pad(mask.astype(np.float64), ((1, 0), (1, 0)))
    return ii.cumsum(0).cumsum(1)


def _box_sum(mask, r):
    """Sum over a (2r+1)x(2r+1) window at every cell, edge-clamped. -> (H,W)."""
    H, W = mask.shape
    ii = _integral(mask)
    ys = np.arange(H)
    xs = np.arange(W)
    r0 = np.clip(ys - r, 0, H)[:, None]
    r1 = np.clip(ys + r + 1, 0, H)[:, None]
    c0 = np.clip(xs - r, 0, W)[None, :]
    c1 = np.clip(xs + r + 1, 0, W)[None, :]
    return ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]


def _label_components(mask):
    """Count 4-connected components of a boolean map. Returns (n, label_grid)."""
    H, W = mask.shape
    labels = np.zeros((H, W), dtype=np.int32)
    n = 0
    stack = []
    ys, xs = np.nonzero(mask)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if labels[sy, sx]:
            continue
        n += 1
        labels[sy, sx] = n
        stack.append((sy, sx))
        while stack:
            y, x = stack.pop()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = n
                    stack.append((ny, nx))
    return n, labels


class Sim:
    """The Tidepool world + agent population + instrumentation.

    MEMORY_ENABLED is a public attribute. When False the five memory inputs
    are zeroed every tick (the slots remain, the signal is null); everything
    else is identical, so the same seed can be run with and without memory
    for a direct comparison. Mid-run flips are recorded and disclosed in
    exports.

    The Sim is the single source of truth for a run's identity: `run_seed`
    (the exact value both RNGs were seeded with at reset), `run_id` (a short
    label shared by every export of the run), and the live MEMORY_ENABLED
    gate. export_csv() reads these directly, so file labels can never drift
    from what the simulation actually ran.
    """

    def __init__(self, params: Params | None = None, memory_enabled: bool = True):
        self.p = params.copy() if params else Params()
        self._memory_enabled = bool(memory_enabled)
        self._build_probe_battery()
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self, params: Params | None = None, memory_enabled: bool | None = None):
        if params is not None:
            self.p = params.copy()
        if memory_enabled is not None:
            # direct write: this defines the NEW run's baseline state, it is
            # not a mid-run toggle, so it must not be recorded as one.
            self._memory_enabled = bool(memory_enabled)
        p = self.p
        # run_seed is THE single source of truth for this run's stochasticity.
        # Both RNGs are seeded from it, and exports (filename AND header) read
        # it back -- never the params panel, never a copy made at export time.
        self.run_seed = int(p.seed)
        self.rng = np.random.default_rng(self.run_seed)
        # a SEPARATE rng for instrumentation, so measuring (e.g. sampling
        # agents for behavioral clustering) never perturbs the dynamics.
        self.meas_rng = np.random.default_rng(self.run_seed ^ 0x5EED)
        # short id shared by every export of this run (two exports of the same
        # run carry the same run_id). Uses uuid, NOT the sim RNGs, so labeling
        # can never perturb dynamics or instrumentation.
        self.run_id = uuid.uuid4().hex[:6]
        # ticks at which MEMORY_ENABLED was flipped mid-run (disclosed in
        # exports, since a single mem/nomem label can't describe a mixed run).
        self._mem_changed_at: list[int] = []
        self.tick = 0
        self.next_id = 0
        self._gen_world()
        self._spawn_founders()
        # instrumentation history (raw values, no smoothing)
        self.hist = {k: [] for k in
                     ("tick", "population", "clusters", "deposits",
                      "deposit_lower", "deposit_raise", "shelters",
                      "sheltered_cells", "mean_energy", "births", "deaths")}
        self._births_since = 0
        self._deaths_since = 0
        self.last_clusters = 0
        self.last_shelters = 0
        # derived fields depend on deposits; compute once
        self._recompute_fields()

    def _gen_world(self):
        """Procedural island: land in the centre, water around it. Deterministic."""
        p = self.p
        N = p.grid
        rng = self.rng
        yy, xx = np.mgrid[0:N, 0:N]
        cy = cx = (N - 1) / 2.0
        # radial falloff -> 1 at centre, 0 at the rim
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / (N * 0.5)
        radial = np.clip(1.0 - dist, 0.0, 1.0)
        # low-frequency value noise so the coastline is irregular
        noise = self._value_noise(N, cells=8, rng=rng) * 0.5
        height = radial + noise - 0.25
        self.is_water = height < 0.18
        self.is_land = ~self.is_water
        # food starts partly grown on land; fish partly grown on water
        self.food = np.where(self.is_land,
                             rng.uniform(0.3, 1.0, (N, N)) * p.food_cap, 0.0)
        self.fish = np.where(self.is_water,
                             rng.uniform(0.3, 1.0, (N, N)) * p.fish_cap, 0.0)
        self.deposit = np.zeros((N, N), dtype=np.int8)

    def _value_noise(self, N, cells, rng):
        """Smooth value noise in [0,1] by bilinear-upsampling a coarse grid."""
        g = rng.random((cells + 1, cells + 1))
        ys = np.linspace(0, cells, N)
        xs = np.linspace(0, cells, N)
        y0 = np.floor(ys).astype(int); x0 = np.floor(xs).astype(int)
        y0 = np.clip(y0, 0, cells - 1); x0 = np.clip(x0, 0, cells - 1)
        fy = (ys - y0)[:, None]; fx = (xs - x0)[None, :]
        g00 = g[y0][:, x0]; g01 = g[y0][:, x0 + 1]
        g10 = g[y0 + 1][:, x0]; g11 = g[y0 + 1][:, x0 + 1]
        top = g00 * (1 - fx) + g01 * fx
        bot = g10 * (1 - fx) + g11 * fx
        return top * (1 - fy) + bot * fy

    def _spawn_founders(self):
        p = self.p
        land_ys, land_xs = np.nonzero(self.is_land)
        k = min(p.start_pop, land_ys.size)
        idx = self.rng.choice(land_ys.size, size=k, replace=False)
        pos = np.stack([land_ys[idx], land_xs[idx]], axis=1).astype(np.int32)
        n = k
        H, I, O = p.hidden, N_INPUTS, N_OUTPUTS
        self.pos = pos
        self.energy = np.full(n, p.start_energy, dtype=np.float64)
        self.ids = np.arange(n, dtype=np.int64)
        self.next_id = n
        # evolvable weights, small random init
        self.W1 = self.rng.normal(0, 0.5, (n, H, I))
        self.b1 = self.rng.normal(0, 0.2, (n, H))
        self.W2 = self.rng.normal(0, 0.5, (n, O, H))
        self.b2 = self.rng.normal(0, 0.2, (n, O))
        # lineage: evenly spaced founder hues
        self.hue = np.linspace(0, 1, n, endpoint=False)
        self.sat = np.full(n, 0.85)
        self.val = np.full(n, 1.0)
        self.lineage = np.arange(n, dtype=np.int64)
        self.next_lineage = n
        self.drift = np.zeros(n)          # accumulated mutation since last shade
        # memory state
        self.mem_food = np.full((n, 2), -1, dtype=np.int32)   # cell of last food, -1 = none
        self.mem_loss = np.full((n, 2), -1, dtype=np.int32)   # cell of last big loss
        self.harm_timer = np.zeros(n, dtype=np.int32)
        # last computed outputs (for the inspector)
        self.last_out = np.zeros((n, N_OUTPUTS))
        self.last_in = np.zeros((n, N_INPUTS))

    # ------------------------------------------------------------- properties
    @property
    def population(self) -> int:
        return int(self.energy.size)

    @property
    def MEMORY_ENABLED(self) -> bool:
        return self._memory_enabled

    @MEMORY_ENABLED.setter
    def MEMORY_ENABLED(self, value):
        """Settable live, as before -- but mid-run flips are recorded so an
        export can disclose that the file mixes mem and nomem ticks."""
        value = bool(value)
        if value != getattr(self, "_memory_enabled", value) and \
                getattr(self, "tick", 0) > 0:
            self._mem_changed_at.append(self.tick)
        self._memory_enabled = value

    @property
    def finished(self) -> bool:
        """True once tick has reached p.end_tick (0 = never). The engine
        itself never reads this -- dynamics are identical whatever the
        end tick -- it only tells a driver (UI or batch script) to stop."""
        return self.p.end_tick > 0 and self.tick >= self.p.end_tick

    # ----------------------------------------------------- derived cell fields
    def _recompute_fields(self):
        """Movement-cost field, barrier mask, enclosure & sheltered maps.

        Cheap (O(cells)) so we just recompute every tick after deposits change.
        """
        p = self.p
        # per-cell movement cost to ENTER the cell
        cost = np.full((p.grid, p.grid), p.move_base_cost, dtype=np.float64)
        cost[self.is_water] += p.water_cross_cost
        cost[self.deposit == DEP_LOWER] -= p.deposit_lower_mag
        cost[self.deposit == DEP_RAISE] += p.deposit_raise_mag
        self.move_cost = np.maximum(cost, p.move_cost_floor)
        # a cell is a "barrier" if its move cost exceeds the threshold implied
        # by a RAISE deposit -- i.e. the general high-cost rule, not a shape.
        barrier_threshold = p.move_base_cost + p.deposit_raise_mag * 0.5
        self.barrier = self.move_cost >= barrier_threshold
        # enclosure fraction via integral images (general local rule)
        r = p.shelter_radius
        bcount = _box_sum(self.barrier, r)
        total = _box_sum(np.ones_like(self.barrier, dtype=np.float64), r)
        self.enclosure = bcount / np.maximum(total, 1.0)
        self.sheltered = (self.enclosure >= p.shelter_frac) & (~self.barrier)

    def _occupancy(self):
        occ = np.zeros((self.p.grid, self.p.grid), dtype=np.float64)
        np.add.at(occ, (self.pos[:, 0], self.pos[:, 1]), 1.0)
        return occ

    # ------------------------------------------------------------- sensing
    def _sense(self):
        """Build the (N, N_INPUTS) input matrix for every agent."""
        p = self.p
        n = self.population
        r_, c_ = self.pos[:, 0], self.pos[:, 1]

        def patch(field):
            fp = np.pad(field.astype(np.float64), 1)
            rows = r_[:, None, None] + np.array([0, 1, 2])[None, :, None]
            cols = c_[:, None, None] + np.array([0, 1, 2])[None, None, :]
            return fp[rows, cols].reshape(n, 9)

        food_p = patch(self.food) / p.food_cap
        fish_p = patch(self.fish) / p.fish_cap
        # signed deposit effect in [-1,1]-ish
        dep_signed = np.zeros_like(self.deposit, dtype=np.float64)
        dep_signed[self.deposit == DEP_LOWER] = -1.0
        dep_signed[self.deposit == DEP_RAISE] = 1.0
        dep_p = patch(dep_signed)

        occ = self._occupancy()
        area = _box_sum(occ, 4)
        near = _box_sum(occ, 1)
        area_count = (area[r_, c_] - 1.0) / 40.0          # exclude self, normalize
        local_neigh = (near[r_, c_] - 1.0) / 8.0
        is_w = self.is_water[r_, c_].astype(np.float64)

        X = np.zeros((n, N_INPUTS), dtype=np.float64)
        X[:, 0] = np.tanh(self.energy / p.repro_threshold)
        X[:, 1:10] = food_p
        X[:, 10:19] = fish_p
        X[:, 19:28] = dep_p
        X[:, 28] = np.clip(area_count, 0, 3)
        X[:, 29] = np.clip(local_neigh, 0, 1)
        X[:, 30] = is_w
        X[:, 31] = 1.0                                     # bias

        # --- memory inputs (gated by MEMORY_ENABLED) ---
        def vec_to(cell):
            has = cell[:, 0] >= 0
            v = np.zeros((n, 2))
            d = (cell - self.pos).astype(np.float64) / p.grid
            v[has] = np.clip(d[has], -1, 1)
            return v
        X[:, 32:34] = vec_to(self.mem_food)
        X[:, 34:36] = vec_to(self.mem_loss)
        X[:, 36] = np.clip(self.harm_timer / max(p.harm_hold, 1), 0, 1)
        if not self.MEMORY_ENABLED:
            X[:, MEM_SLICE] = 0.0
        return X

    def _forward(self, X):
        """Batched per-agent forward pass. Each agent has its own weights."""
        if X.shape[0] == 0:
            return np.zeros((0, N_OUTPUTS))
        h = np.tanh(np.einsum('nhi,ni->nh', self.W1, X) + self.b1)
        o = np.tanh(np.einsum('noh,nh->no', self.W2, h) + self.b2)
        return o

    # ------------------------------------------------------------- one tick
    def step(self):
        p = self.p
        n = self.population
        if n == 0:
            self.tick += 1
            self._regrow()
            self._maybe_record()
            return

        energy_before = self.energy.copy()
        X = self._sense()
        out = self._forward(X)
        self.last_out = out
        self.last_in = X

        # ---- movement ----
        mvx = out[:, OUT_MVX]; mvy = out[:, OUT_MVY]
        dz = p.move_deadzone
        step_x = np.where(mvx > dz, 1, np.where(mvx < -dz, -1, 0))
        step_y = np.where(mvy > dz, 1, np.where(mvy < -dz, -1, 0))
        new_r = np.clip(self.pos[:, 0] + step_y, 0, p.grid - 1)
        new_c = np.clip(self.pos[:, 1] + step_x, 0, p.grid - 1)
        moved = (new_r != self.pos[:, 0]) | (new_c != self.pos[:, 1])
        # pay the cost of the destination cell for those that actually moved
        self.energy -= np.where(moved, self.move_cost[new_r, new_c], 0.0)
        self.pos[:, 0] = new_r
        self.pos[:, 1] = new_c
        r_, c_ = self.pos[:, 0], self.pos[:, 1]

        # ---- metabolism (+ water upkeep, - shelter bonus) ----
        upkeep = np.full(n, p.base_metabolism)
        upkeep[self.sheltered[r_, c_]] *= (1.0 - p.shelter_bonus)
        upkeep[self.is_water[r_, c_]] += p.water_upkeep
        self.energy -= upkeep

        # ---- crowding interference (neutral density physics) ----
        occ = self._occupancy()
        near = _box_sum(occ, 1)
        neighbors = np.maximum(near[r_, c_] - 1.0, 0.0)     # others in the 3x3
        crowd_loss = p.crowd_cost * np.maximum(neighbors - p.crowd_free, 0.0)
        self.energy -= crowd_loss
        harmed = crowd_loss >= p.harm_threshold
        self.harm_timer[harmed] = p.harm_hold
        self.harm_timer[~harmed] = np.maximum(self.harm_timer[~harmed] - 1, 0)

        # ---- consume ----
        do_consume = out[:, OUT_CONSUME] > p.consume_thr
        on_water = self.is_water[r_, c_]
        # land food
        cl = do_consume & (~on_water)
        if cl.any():
            take = np.minimum(self.food[r_[cl], c_[cl]], p.max_intake)
            self.food[r_[cl], c_[cl]] -= take
            gained = np.zeros(n); gained[cl] = take * p.food_energy
            self.energy += gained
            got_food = np.zeros(n, bool); got_food[cl] = take > 1e-6
        else:
            got_food = np.zeros(n, bool)
        # fish
        cw = do_consume & on_water
        if cw.any():
            take = np.minimum(self.fish[r_[cw], c_[cw]], p.max_intake)
            self.fish[r_[cw], c_[cw]] -= take
            gained = np.zeros(n); gained[cw] = take * p.food_energy
            self.energy += gained
            gf = np.zeros(n, bool); gf[cw] = take > 1e-6
            got_food |= gf
        # remember where food was found
        self.mem_food[got_food] = self.pos[got_food]

        # ---- deposit add / remove ----
        dep_op = out[:, OUT_DEP_OP]
        want_add = dep_op > p.deposit_thr
        want_rem = dep_op < -p.deposit_thr
        can_pay = self.energy > p.deposit_cost
        add = want_add & can_pay
        # type chosen by a separate output: >0 -> RAISE, else LOWER
        add_raise = add & (out[:, OUT_DEP_TYPE] > 0)
        add_lower = add & (out[:, OUT_DEP_TYPE] <= 0)
        deposits_changed = False
        if add_raise.any():
            self.deposit[r_[add_raise], c_[add_raise]] = DEP_RAISE
            deposits_changed = True
        if add_lower.any():
            self.deposit[r_[add_lower], c_[add_lower]] = DEP_LOWER
            deposits_changed = True
        rem = want_rem & can_pay & (self.deposit[r_, c_] != DEP_NONE)
        if rem.any():
            self.deposit[r_[rem], c_[rem]] = DEP_NONE
            deposits_changed = True
        self.energy -= (add | rem) * p.deposit_cost

        # ---- significant-loss memory ----
        delta = self.energy - energy_before
        big_loss = delta <= -p.loss_threshold
        self.mem_loss[big_loss] = self.pos[big_loss]

        # ---- reproduction ----
        do_repro = (out[:, OUT_REPRO] > p.reproduce_thr) & \
                   (self.energy >= p.repro_threshold) & \
                   (self.population + self._pending_room() > 0)
        if do_repro.any() and self.population < p.max_pop:
            self._reproduce(np.nonzero(do_repro)[0])

        # ---- death ----
        dead = self.energy <= 0.0
        if dead.any():
            self._die(np.nonzero(dead)[0])

        if deposits_changed:
            self._recompute_fields()

        self.tick += 1
        self._regrow()
        self._maybe_record()

    def _pending_room(self):
        return self.p.max_pop - self.population

    def _regrow(self):
        p = self.p
        self.food[self.is_land] = np.minimum(
            self.food[self.is_land] + p.food_regrow, p.food_cap)
        self.fish[self.is_water] = np.minimum(
            self.fish[self.is_water] + p.fish_regrow, p.fish_cap)

    # ------------------------------------------------------- birth & death
    def _reproduce(self, parents):
        p = self.p
        room = max(self.p.max_pop - self.population, 0)
        if room <= 0:
            return
        if parents.size > room:
            parents = parents[:room]
        k = parents.size
        self.energy[parents] -= p.repro_cost
        # mutated copies of the parents' genomes
        mr = p.mutation_rate
        W1 = self.W1[parents] + self.rng.normal(0, mr, self.W1[parents].shape)
        b1 = self.b1[parents] + self.rng.normal(0, mr, self.b1[parents].shape)
        W2 = self.W2[parents] + self.rng.normal(0, mr, self.W2[parents].shape)
        b2 = self.b2[parents] + self.rng.normal(0, mr, self.b2[parents].shape)
        # magnitude of change -> lineage drift
        mut_mag = (np.abs(W1 - self.W1[parents]).reshape(k, -1).mean(1) +
                   np.abs(W2 - self.W2[parents]).reshape(k, -1).mean(1))
        new_drift = self.drift[parents] + mut_mag
        hue = self.hue[parents].copy()
        lineage = self.lineage[parents].copy()
        split = new_drift >= p.lineage_split
        if split.any():
            si = np.nonzero(split)[0]
            hue[si] = (hue[si] + self.rng.normal(0, 0.03, si.size)) % 1.0
            for j in si:
                lineage[j] = self.next_lineage
                self.next_lineage += 1
            new_drift[split] = 0.0
        # newborn positions: parent cell (agents may stack)
        pos = self.pos[parents].copy()
        energy = np.full(k, p.offspring_energy)
        ids = np.arange(self.next_id, self.next_id + k, dtype=np.int64)
        self.next_id += k
        sat = self.sat[parents].copy()
        val = self.val[parents].copy()
        mem_food = np.full((k, 2), -1, dtype=np.int32)
        mem_loss = np.full((k, 2), -1, dtype=np.int32)
        harm = np.zeros(k, dtype=np.int32)
        last_out = np.zeros((k, N_OUTPUTS))
        last_in = np.zeros((k, N_INPUTS))

        # append
        self.pos = np.vstack([self.pos, pos])
        self.energy = np.concatenate([self.energy, energy])
        self.ids = np.concatenate([self.ids, ids])
        self.W1 = np.concatenate([self.W1, W1]); self.b1 = np.concatenate([self.b1, b1])
        self.W2 = np.concatenate([self.W2, W2]); self.b2 = np.concatenate([self.b2, b2])
        self.hue = np.concatenate([self.hue, hue])
        self.sat = np.concatenate([self.sat, sat])
        self.val = np.concatenate([self.val, val])
        self.lineage = np.concatenate([self.lineage, lineage])
        self.drift = np.concatenate([self.drift, new_drift])
        self.mem_food = np.vstack([self.mem_food, mem_food])
        self.mem_loss = np.vstack([self.mem_loss, mem_loss])
        self.harm_timer = np.concatenate([self.harm_timer, harm])
        self.last_out = np.vstack([self.last_out, last_out])
        self.last_in = np.vstack([self.last_in, last_in])
        self._births_since += k

    def _die(self, dead):
        p = self.p
        # return a fraction of corpse value to local food / fish
        ret = p.death_return_frac * p.body_value / p.food_energy
        for i in dead.tolist():
            y, x = int(self.pos[i, 0]), int(self.pos[i, 1])
            if self.is_water[y, x]:
                self.fish[y, x] = min(p.fish_cap, self.fish[y, x] + ret)
            else:
                self.food[y, x] = min(p.food_cap, self.food[y, x] + ret)
        keep = np.ones(self.population, dtype=bool)
        keep[dead] = False
        self._compact(keep)
        self._deaths_since += int(dead.size)

    def _compact(self, keep):
        self.pos = self.pos[keep]
        self.energy = self.energy[keep]
        self.ids = self.ids[keep]
        self.W1 = self.W1[keep]; self.b1 = self.b1[keep]
        self.W2 = self.W2[keep]; self.b2 = self.b2[keep]
        self.hue = self.hue[keep]; self.sat = self.sat[keep]; self.val = self.val[keep]
        self.lineage = self.lineage[keep]; self.drift = self.drift[keep]
        self.mem_food = self.mem_food[keep]; self.mem_loss = self.mem_loss[keep]
        self.harm_timer = self.harm_timer[keep]
        self.last_out = self.last_out[keep]; self.last_in = self.last_in[keep]

    # ------------------------------------------------------- instrumentation
    def _build_probe_battery(self):
        """A FIXED battery of synthetic sensory situations. Every sampled
        agent is run over the identical battery so its input->output policy
        can be fingerprinted and compared over time. Seed is independent of
        the simulation so the battery never changes between runs."""
        r = np.random.default_rng(12345)
        P = 16
        B = r.normal(0, 0.6, (P, N_INPUTS))
        B[:, 31] = 1.0                     # bias input is always 1
        B[:, 0] = r.uniform(-1, 1, P)      # energy in tanh range
        self._battery = B
        self._battery_P = P

    def _behavioral_clusters(self):
        """Count distinct behavioral clusters among a sample of agents.

        Fingerprint = the agent's outputs over the fixed probe battery,
        flattened. Cluster greedily by a distance threshold so the CLUSTER
        COUNT is emergent (not a fixed k). Honest: raw count, no smoothing.
        The memory columns of the battery are gated exactly as in live play,
        so memory-using policies are distinguished consistently.
        """
        n = self.population
        if n == 0:
            return 0
        p = self.p
        m = min(n, p.cluster_sample)
        idx = self.meas_rng.choice(n, size=m, replace=False) if n > m else np.arange(n)
        B = self._battery.copy()
        if not self.MEMORY_ENABLED:
            B[:, MEM_SLICE] = 0.0
        P = self._battery_P
        # run each sampled agent's net over all P probes:
        # h: (m, P, H), o: (m, P, O)
        W1 = self.W1[idx]; b1 = self.b1[idx]
        W2 = self.W2[idx]; b2 = self.b2[idx]
        h = np.tanh(np.einsum('mhi,pi->mph', W1, B) + b1[:, None, :])
        o = np.tanh(np.einsum('moh,mph->mpo', W2, h) + b2[:, None, :])
        fp = o.reshape(m, P * N_OUTPUTS)
        fp /= np.sqrt(fp.shape[1])          # so threshold is scale-stable
        # greedy distance-threshold clustering
        centers = []
        thr = p.cluster_threshold
        for i in range(m):
            v = fp[i]
            if not centers:
                centers.append(v); continue
            C = np.stack(centers)
            d = np.sqrt(((C - v) ** 2).sum(1))
            if d.min() > thr:
                centers.append(v)
        return len(centers)

    def _maybe_record(self):
        p = self.p
        if self.tick % p.record_interval != 0:
            return
        clusters = self._behavioral_clusters()
        n_shelter, _ = _label_components(self.sheltered)
        dep_lower = int((self.deposit == DEP_LOWER).sum())
        dep_raise = int((self.deposit == DEP_RAISE).sum())
        self.last_clusters = clusters
        self.last_shelters = n_shelter
        h = self.hist
        h["tick"].append(self.tick)
        h["population"].append(self.population)
        h["clusters"].append(clusters)
        h["deposits"].append(dep_lower + dep_raise)
        h["deposit_lower"].append(dep_lower)
        h["deposit_raise"].append(dep_raise)
        h["shelters"].append(n_shelter)
        h["sheltered_cells"].append(int(self.sheltered.sum()))
        h["mean_energy"].append(float(self.energy.mean()) if self.population else 0.0)
        h["births"].append(self._births_since)
        h["deaths"].append(self._deaths_since)
        self._births_since = 0
        self._deaths_since = 0

    def export_csv(self, out_dir, batch_subfolder: bool = True):
        """Write the raw time series as a CSV and return its full path.

        `out_dir` is a DIRECTORY. The filename is built HERE, in the engine,
        from the very same live values the header records: run_seed (the
        exact value the dynamics RNG was seeded with at reset) and the
        current MEMORY_ENABLED gate. One source of truth, read at the moment
        of export, used for both label and header -- the UI never labels
        anything. Files land in out_dir/runs/batch_YYYYMMDD/ (auto-created)
        unless batch_subfolder=False.

        The header also embeds the COMPLETE Params set, one parseable
        "# param key=value" line per dataclass field, so every CSV is
        self-describing and the exact run can be reproduced from the file
        alone (seed is written as run_seed, the value the dynamics RNG was
        actually seeded with).
        """
        import csv, os, datetime
        # --- the run's identity, read LIVE from this Sim, exactly once ---
        seed = self.run_seed              # what actually seeded self.rng
        mem = bool(self.MEMORY_ENABLED)   # the live gate, not a UI copy
        tick = self.tick
        run_id = self.run_id
        now = datetime.datetime.now()
        name = "tidepool_%s_seed%d_r%s_%s_t%d.csv" % (
            "mem" if mem else "nomem", seed, run_id,
            now.strftime("%Y%m%d_%H%M%S"), tick)
        dest = os.path.join(out_dir, "runs", "batch_" + now.strftime("%Y%m%d")) \
            if batch_subfolder else out_dir
        os.makedirs(dest, exist_ok=True)
        path = os.path.join(dest, name)

        cols = ["tick", "population", "clusters", "deposits", "deposit_lower",
                "deposit_raise", "shelters", "sheltered_cells", "mean_energy",
                "births", "deaths"]
        rows = zip(*[self.hist[c] for c in cols])
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["# Tidepool export -- raw values, no smoothing"])
            w.writerow(["# MEMORY_ENABLED=%s seed=%d run_id=%s exported_tick=%d"
                        " exported_at=%s"
                        % (mem, seed, run_id, tick,
                           now.strftime("%Y-%m-%dT%H:%M:%S"))])
            if self._mem_changed_at:
                w.writerow(["# NOTE: MEMORY_ENABLED toggled mid-run at tick(s) %s"
                            " -- this file mixes mem and nomem ticks"
                            % " ".join(map(str, self._mem_changed_at))])
            # full provenance: every Params field, auto-derived from the
            # dataclass so new fields can never be forgotten. %r values
            # round-trip exactly (repr of Python ints/floats is lossless).
            prm = asdict(self.p)
            prm["seed"] = seed          # the seed the RNGs REALLY got
            for k, v in prm.items():
                w.writerow(["# param %s=%r" % (k, v)])
            w.writerow(cols)
            for row in rows:
                w.writerow(row)
        return path

    # ------------------------------------------------------------- inspector
    def agent_index_by_id(self, agent_id):
        hit = np.nonzero(self.ids == agent_id)[0]
        return int(hit[0]) if hit.size else None

    def agent_at(self, y, x):
        """Return the id of an agent at cell (y,x), or None. Picks the
        highest-energy agent if several are stacked."""
        hit = np.nonzero((self.pos[:, 0] == y) & (self.pos[:, 1] == x))[0]
        if hit.size == 0:
            return None
        best = hit[np.argmax(self.energy[hit])]
        return int(self.ids[best])

    def agent_info(self, agent_id):
        i = self.agent_index_by_id(agent_id)
        if i is None:
            return None
        mem = self.last_in[i, MEM_SLICE] if self.MEMORY_ENABLED else np.zeros(5)
        return {
            "id": int(agent_id),
            "pos": (int(self.pos[i, 0]), int(self.pos[i, 1])),
            "energy": float(self.energy[i]),
            "lineage": int(self.lineage[i]),
            "hue": float(self.hue[i]),
            "on_water": bool(self.is_water[self.pos[i, 0], self.pos[i, 1]]),
            "sheltered": bool(self.sheltered[self.pos[i, 0], self.pos[i, 1]]),
            "mem_vec_food": (float(mem[0]), float(mem[1])),
            "mem_vec_loss": (float(mem[2]), float(mem[3])),
            "mem_harmed": float(mem[4]),
            "outputs": {
                "move_x": float(self.last_out[i, OUT_MVX]),
                "move_y": float(self.last_out[i, OUT_MVY]),
                "consume": float(self.last_out[i, OUT_CONSUME]),
                "reproduce": float(self.last_out[i, OUT_REPRO]),
                "deposit_op": float(self.last_out[i, OUT_DEP_OP]),
                "deposit_type": float(self.last_out[i, OUT_DEP_TYPE]),
            },
        }

    # ------------------------------------------------------------- rendering
    def render_rgb(self):
        """Return an (grid, grid, 3) uint8 image of the world + agents.

        Terrain uses green for land food, blue for water/fish. Deposits are a
        distinct colour channel (RAISE -> red, LOWER -> yellow). Sheltered
        cells get a faint glow. Agents are drawn as their lineage colour.
        """
        p = self.p
        N = p.grid
        img = np.zeros((N, N, 3), dtype=np.float64)
        # land: dark base + green by food
        land = self.is_land
        img[land, 1] = 25 + (self.food[land] / p.food_cap) * 130
        img[land, 0] = 12
        # water: blue base + brightness by fish
        wat = self.is_water
        img[wat, 2] = 45 + (self.fish[wat] / p.fish_cap) * 120
        img[wat, 1] = 18
        # deposits (distinct channel)
        raise_m = self.deposit == DEP_RAISE
        lower_m = self.deposit == DEP_LOWER
        img[raise_m, 0] = 170; img[raise_m, 1] = 40; img[raise_m, 2] = 40
        img[lower_m, 0] = 150; img[lower_m, 1] = 150; img[lower_m, 2] = 30
        # sheltered glow
        img[self.sheltered] += np.array([18, 18, 30])
        # agents on top
        if self.population:
            rgb = _hsv_to_rgb(self.hue, self.sat, self.val).astype(np.float64)
            img[self.pos[:, 0], self.pos[:, 1]] = rgb
        return np.clip(img, 0, 255).astype(np.uint8)
