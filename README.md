# Tidepool

An open-ended evolution experiment with neural-network agents on a 2-D
cellular grid, built for memory research. It is **not a game**: there are no
authored goals, no scripted behaviors, no named structures, and no win state.
The program provides neutral physics and evolution; any higher-level pattern
you see — paths, barriers, enclosures, water-crossings, territories,
coordination — either **emerges** or does not appear at all.

![The world on the left, the live measurements on the right](docs/screenshot.png)

Design priorities, in strict order:

1. correct emergent / evolutionary mechanics
2. honest instrumentation
3. visual clarity

## Run it

Requires Python 3.9+ with `numpy` and `pygame`:

```
pip install -r requirements.txt
python tidepool.py
```

`tidepool.py` is the runnable app (the resizable window). `tidepool_sim.py`
is the pure simulation engine — no rendering — so it can also be driven
headlessly for batch experiments (`from tidepool_sim import Sim, Params`).

An example export with its full parameter header is in `runs/batch_20260704/`.

## Controls

| Key / button | Action |
|---|---|
| `Space` / Pause | pause / resume (a run also auto-pauses at `end tick`, if set) |
| `[` `]` / Slower · Faster | sim ticks per rendered frame (1→32) |
| `m` / Memory | toggle `MEMORY_ENABLED` live |
| `e` / Export | write a CSV of the raw time series into `runs/batch_YYYYMMDD/` |
| `r` / Reset | restart with the parameters shown in the panel |
| click a pixel | inspect that agent (energy, memory inputs, lineage, neural outputs) |
| drag window edge | resize — layout is fully responsive |

The tick counter, population, speed, memory state, and mean energy are shown
at the top of the right panel.

## What you are looking at

The left square is the world (120×120 cells), drawn as colored pixels:

- **green** — land, brighter with more food
- **blue** — water, brighter with more fish
- **red** — a RAISE deposit (raises the cost of moving through the cell)
- **yellow** — a LOWER deposit (lowers the cost of moving through the cell)
- **faint blue-white glow** — a *sheltered* cell (see below)
- **saturated colors** — agents, colored by lineage

## The physics (neutral by design)

Nothing below is tuned or hinted toward a hoped-for outcome. It is just a
world.

**Food & fish.** Land cells grow *food* back linearly to a cap at a fixed
rate. Water cells contain *fish*, which regrow slightly faster than land
food. Consuming eats from whichever the agent is standing on.

**Water.** Standing on water costs extra upkeep every tick; stepping into a
water cell costs extra energy. Nothing says agents should or shouldn't cross
it.

**Deposits.** Agents can add or remove persistent deposits of two types with
**opposite** movement effects: LOWER reduces the cost of moving through a
cell, RAISE increases it. They are only deposit types with movement effects —
they are deliberately *not* called road / wall / bridge, and the code never
treats them as such.

**Shelter.** A cell is "sheltered" by a **general local rule**: if the
proportion of cells within a small radius whose movement cost is above a
barrier threshold is at least `shelter_frac`, an agent standing there pays
reduced metabolic upkeep. This is a proportion-of-neighborhood rule, not a
fixed shape or count, so "enclosures" are whatever geometry evolution happens
to produce.

**Crowding.** Co-located and adjacent agents impose a symmetric energy cost
on one another (density interference). This is the only agent–agent
interaction — neutral physics, not scripted aggression — and it is what the
"harmed by nearby agent" sense responds to.

**Death.** Energy hits zero → the agent dies and a fraction of its body value
returns to the local food (or fish, on water).

## The agents

Behavior comes only from a small **evolvable neural network** (one hidden
layer). Every agent carries its own weights.

**Inputs (37):** own energy; local 3×3 food; local 3×3 fish; local 3×3
deposit values; agents in a wider radius; immediate neighbor count; whether
the current cell is water; a bias; and three **memory** inputs —
vector-to-last-food-found, vector-to-last-place-it-lost-significant-energy,
and a recently-harmed flag.

**Outputs (6):** move x, move y, consume, reproduce, deposit op (add /
remove), deposit type (which of the two).

**Reproduction** happens above an energy threshold at an energy cost: the
offspring is a copy of the parent's weights plus a small Gaussian mutation.
Lineages are tracked by color; once accumulated mutation passes a threshold
the shade shifts, marking a new lineage.

## MEMORY_ENABLED (the point of the experiment)

A single global flag gates the three memory inputs. When **off**, those three
slots are zeroed every tick — the slots remain, the signal is null — and
everything else is byte-for-byte identical. The engine uses a fixed seed for
the world, the founders, and the dynamics, and a **separate** RNG for
instrumentation so that *measuring the system never perturbs it*.

To compare memory vs no-memory on the **same** world:

1. Set a `seed` in the parameter panel and press **Reset**.
2. Let it run; press **Export** to save the CSV.
3. Toggle **Memory** off, press **Reset** (same seed), run the same number of
   ticks, **Export** again.
4. Compare the two CSVs.

The two runs start from an identical world and population; they diverge only
because memory changes what the networks can sense. (Memory is *not* wired to
be advantageous — in testing it sometimes yields a smaller population, which
is exactly the kind of honest result this is meant to surface.)

## Instrumentation (the actual output)

Four raw time series, plotted live and exported to CSV. No smoothing, no
faking. (On screen, a long series is pixel-sampled to fit the graph width —
that is display only; the CSV holds every recorded point.)

1. **population** — number of living agents.
2. **behavioral clusters** — a periodic, honest count of *distinct*
   behavioral strategies. A fixed battery of synthetic sensory situations is
   run through a sample of agents; each agent's flattened input→output
   response is its behavioral fingerprint; fingerprints are clustered greedily
   by a distance threshold, so the cluster *count* is emergent rather than a
   fixed `k`. The memory columns of the battery are gated exactly as in live
   play, so memory-using policies are distinguished consistently.
3. **persistent deposits** — total number of deposit-bearing cells (LOWER +
   RAISE) currently in the world.
4. **distinct sheltered regions** — the number of connected components of the
   sheltered map — i.e. how many separate enclosed pockets currently exist.

**How to read it.** A **plateau** is the curves flattening — evolution has
settled into a stable regime. **Sustained novelty** is the
behavioral-cluster count continuing to rise or keeping on producing new
clusters — the population keeps inventing distinct strategies. Watching how
those signatures differ with memory on vs off is the experiment.

**CSV columns:** `tick, population, clusters, deposits, deposit_lower,
deposit_raise, shelters, sheltered_cells, mean_energy, births, deaths`.

**Export labeling.** The engine, not the UI, writes both the filename and
the header, reading the seed (`run_seed`, the exact value the dynamics RNG
was seeded with at reset) and the live `MEMORY_ENABLED` gate directly from
the running `Sim` at the moment of export — one source of truth, so the
label can never disagree with the header, and neither can disagree with what
actually ran. Files go to `runs/batch_YYYYMMDD/` (auto-created) and are named
`tidepool_{mem|nomem}_seed{S}_r{run_id}_{timestamp}_t{ticks}.csv`. The
`run_id` is a short random tag shared by every export of the same run, so
two exports of one run can be matched even after renaming; the header is the
authoritative record. If memory was toggled mid-run, the header discloses the
tick(s) — a single mem/nomem label can't describe a mixed run.

**Full provenance.** The header also embeds the *complete* parameter set —
every field of the `Params` dataclass, one `# param key=value` line each,
auto-derived so newly added parameters can never be omitted. `seed` is
written as the value the dynamics RNG was actually seeded with at reset.
Values round-trip exactly, so each CSV is fully self-describing: the exact
run can be reconstructed from the file alone
(`Params(**parsed)` plus the `MEMORY_ENABLED` flag from the identity line),
with no external notes.

## Parameters (apply on Reset)

Adjustable in the panel: `seed`, starting population (default 100), land food
regrow rate, fish regrow rate, water crossing cost, LOWER deposit magnitude,
RAISE deposit magnitude, shelter upkeep bonus, mutation rate, and `end tick`.
`end tick` auto-pauses the run exactly at that tick (0 = run forever), even
at high speed -- so fixed-length batches (ten seeds x 5000 ticks, say) need
no manual pausing: run, auto-pause, Export, bump the seed, Reset, repeat.
Space resumes past the pause if you want to continue; headless drivers can
use the matching `Sim.finished` property. More constants
(metabolism, reproduction thresholds, crowding, shelter radius, etc.) live at
the top of `tidepool_sim.py` in the `Params` dataclass. The defaults were
chosen only so a population is viable — neither instantly extinct nor
exploding — and for nothing else.

Panel settings (all parameters above, the memory toggle, and the speed) are
cached to `tidepool_settings.json` next to the scripts whenever they change,
and restored on startup — a crash or restart resumes your configuration
instead of the defaults. The engine never reads this file (exports carry
their own provenance); delete it to return to defaults.

## A note on honesty

The defaults keep the ecosystem alive; they do not push it toward building
shelters, laying paths, or crossing water. Those may happen or may not. The
instrumentation reports raw counts either way. If the curves plateau and no
structure appears, that is a real result — read it as one.
