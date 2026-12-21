# cottax hand-off — distributed MDAO architectures — 2026-12-04 (design only, nothing built)

Never commit this file. It extends `handoff.md` (read that first: how the owner works,
section 4's principles, section 9's test command). Nothing here is built or decided by the
owner: section 2 is a proposal, section 5 lists what must be asked before building.

## 1. Where things stand

- Branch `tower`, at `f254f7e`. `consumers/architectures/` has one op per monolithic level
  (`MDF`, `IDF`, `SAND`) and `MDA`, all `Architecture`s: a `Composite` in stages, `_Outside` ->
  `_Cutting` -> `_Placing`, over a `CutRule`, a `Closing` handed in, and `Boxes`.
- What a monolithic level does: the model is declared **unmerged** -- a top (the objective
  and every design unknown) and requirements beside it (constraints, owning nothing) -- and
  the level merges it: `absorbing` combines every requirement the design reaches into the
  top, so one problem owns every design unknown; the analysis's problems are placed around
  it. A distributed level **does not merge what is local**: a requirement of one discipline
  stays out of the top and becomes that discipline's part (`Combine` of its requirements,
  `Determine` of its unknowns), and the top gives those unknowns up (`SetOwnsInside`); what
  is left of the top is the system problem. Nothing is ever split: no op parses a
  condition apart. Cutting, closing and placing are reused.
- Survey this follows: Martins & Lambe (2013), *Multidisciplinary design optimization: a
  survey of architectures*. Targets in order of what they need: ASO, CO, ATC; BLISS,
  BLISS-2000, CSSO and QSD need surrogates or post-optimality sensitivities as graph content
  (section 6).

## 2. The proposal: two small pieces, then each architecture a composition of existing ops

Premise, as for `Combine`: the architecture says *where* things go and builds nothing it
can take as declared; the language that states a condition says *how* it is relaxed; a
computation the architecture needs and the model did not declare is *chosen* and handed in,
as `Closing` is.

### 2.1 Parts from the declared model, with ops that exist

The model already holds what a part needs: the top's unknowns and the requirements beside
it. A part per discipline `d`, after the placing (section 3):

1. `Combine(at, requirements of d, kind)` -- the first requirement is `at`, as `one_mda` folds
   into the first closure; none for one requirement. A discipline with locals and no
   requirement gets a part inserted at a minted name (`Subproblem(d)`, a label mint), its
   relations coming from `Relax` alone (CO, ATC); under ASO such a part has nothing to
   decide and is refused (`PartRelatesNothing`, remedy: drop `d`'s locals from the partition,
   or declare its constraints).
2. `Determine(part, locals of d)` -- a requirement determines nothing yet, so
   `check_determines_nothing_yet` holds by construction.
3. `SetOwnsInside(top, its unknowns but every discipline's locals)` -- once, after every
   part; it refuses only a driven node or a condition not choosing its unknowns, and nothing
   is driven at architecture time. The top's objective still reads a local unknown: inside,
   from a part nested under it, as IDF's top reads states it does not own.

`absorbing` is then `Monolithic`'s restricted to the **shared** requirements: one `Combine`
of the top and those, or nothing. The local ones stay requirements through cutting and
placing; `cycles_under` ignores them (a head owns inside), and `check_implicit_models` skips
them (`enclosers` lists owners only).

Refused on the architecture, before anything applies (a design check beside
`check_top_combinable`): **`LocalInTop`** -- the top's own condition states a relation
whose unknowns are all one discipline's locals. That is the only case a split would have
handled; the remedy says to declare it as a requirement beside the top. The architecture
places; it never parses a condition apart.

### 2.2 `Partition` — which unknowns and requirements are a discipline's, as `Boxes` is

```python
class Partition[N, V](Frozen):
    @abstractmethod
    def local(self, graph, top: N) -> OrderedMap[N, LocalPart[N, V]]:
        '''Per discipline (an implicit model of the scope, by name), the top's unknowns and
        the requirements that are its own; in binding order. The rest are shared.'''

class LocalPart[N, V](Frozen):  # unknowns: tuple[V, ...]; requirements: tuple[N, ...]
class ByReaders(Partition):     # inferred, below
class Locals(Partition):        # these, by name: ((discipline, LocalPart(...)), ...)
```

- `ByReaders`: an unknown read by one discipline's box alone is that discipline's; a
  requirement is `d`'s when the owner of every condition it reads lies in `d`'s box or reads
  nothing but `d`'s box and the top's unknowns (`Dependencies.ancestors` over the
  contraction). By *who computes it*, not by which unknowns it depends on: Martins' local
  constraint `c_i(x0, x_i, y_i)` depends on the shared `x0` too, and a rule by unknowns
  would make nearly every constraint shared. Every other requirement the design reaches
  is shared and goes to the top, as today: one reaching two disciplines is a shared
  constraint (`c0`), settled by the same rule.
- Boxes are read off `cuts_per_cycle_boxed`'s contraction (a discipline = an implicit model
  with its body, as `Disciplines` folds them), never a second definition of "discipline".
  `Locals` refuses an unknown not the top's, a requirement the design does not reach, a
  discipline not in the graph, anything named twice (`check_*` functions on the op, one
  violation each, with a remedy).
- A discipline with no local unknown and no requirement gets no part under ASO; under CO
  it still gets one (its locals are its copies alone, section 3).

### 2.3 `Relax` — consistency moved from a relation into an objective

```
Discrepancy  (chosen; Frozen, Choice; handed in like Closing)
  __call__(pairs: tuple[tuple[V, V], ...], at: N) -> tuple[GraphOp, ...]
            # a FunctionalNode at `at` owning `^discrepancy.<at>`, reading each pair,
            # implemented (squared norm by default); the ops insert and implement it
  owns(at) -> V
```

- `Relax(into, relations, discrepancy, source=None)` (relational, in `rewrites.py` beside
  `FixedPointCut`): the `Eq` relations named are taken off `source` (default `into`), the
  discrepancy over their pairs is inserted, and `into` gains `min ^discrepancy.<into>`. A
  source is needed because IDF's placing leaves `^copy.y = y` on the top (the system), and CO
  relaxes it into the part owning `y` (found in the comparison, section 7). Refuses a relation
  that is no `Eq` between two places, one the source does not hold, a problem that already
  has an objective unless the discrepancy is added to it (section 5, Q3).
- The implementation is the assembly's: `pytree` (or `assemblies/jax.py`) offers the
  default `@choice(Discrepancy)`, as relational offers `FixedPointClosing`. Core and the
  architecture never name a norm (section 4 of `handoff.md`: a function is a field, never
  a role).
- New mint: `Discrepancy(Mint)` in `relational/mints.py`; a local copy needs a mint with a
  field, `Local(discipline)` -> `^local[d1].z` (a `Mint` hashes its fields already).

## 3. Each architecture as a composition

All three are `Monolithic` (a top, `analysis` for what lies off its cycle) over
`Disciplines`, with a `partition : Partition = field(default=ByReaders(), kw_only=True)`
beside `analysis`, `combines_declared = False` (a discipline is nested, never combined), and
`absorbing` restricted to the shared requirements (section 2.1). The `Architecture` skeleton
is untouched: each level's `combining` returns the monolithic level's ops and then a
`_Distributing(self)` -- a `Composite` decided off the graph the placing leaves, as
`_Placing` is off the cutting's -- which builds the parts (section 2.1), nests them, and
relaxes where the level says. The local requirements wait untouched until then.

| Level | cutting | placing (as today) | distributing (new, after the parts of 2.1 are built) |
|---|---|---|---|
| **ASO** (asymmetric subspace) | the rule's | MDF's: one MDA per cycle under the top | each part nested in its cycle's MDA, its discipline nested in the part; nothing relaxed |
| **CO** (collaborative optimisation) | every coupling (`Jacobi`) | IDF's: closures combined into the top, which so owns every target `^copy.y` and holds `^copy.y = y` | each shared unknown cut per discipline into a copy the part owns (`Cut(z, readers in d, Local(d))`, the copies named in the part's one `Determine` with its locals, since `Determine` sets and never adds); `Relax` moves each consistency relation (`^local[d].z = z`, and the system's `^copy.y = y` for the `y` discipline `d` owns) into part `d`'s objective; the system keeps `^discrepancy.d = 0` per part (`Le` with a tolerance place as an option); each part nested in the system, its discipline nested in it |
| **ATC** (analytical target cascading) | as CO | as CO | as CO, but the discrepancy weighted (`^weights.d` as data) and kept in **both** the part's and the system's objective; the weights updated by an outer loop |

- **Graph vs driver** (the main design question, section 5, Q4). Proposal: the graph
  says what problem owns what and what lies inside what; how an iteration updates
  something is a driver family. ATC's multiplier update is then a family
  (`PenaltyCoordination`, `requires = (Weights,)` per condition) on the system problem, not a
  graph loop; CO and ASO need no new family (`ConstrainedMinimisation` everywhere).
- **Nesting** is today's: `Nest(part, system)`, `Nest(discipline, part)`. A subproblem
  reads a system unknown outside (a parameter fixed while it solves) -- which is what the
  nested solve means, and what `Valid` already allows.
- **Derivatives through a nested optimum.** CO's system differentiates `^discrepancy.d*`
  through each subproblem's optimum. That is the backend's (implicit differentiation at
  the KKT point); verify which `ConstrainedMinimisation` backends are differentiable before
  promising CO end-to-end (the host minimisers are probably not).

Surface (`part.py`): `Architecting` gains `discrepancy : AbstractVar[Discrepancy]` beside
`closing`, and `aso(top, partition, rule=GaussSeidel())`, `co(top, partition=ByReaders())`,
`atc(top, partition=ByReaders())`, each named after the op it builds.

## 4. Next, in order

1. `Partition` (`LocalPart`, `ByReaders`, `Locals`) over Sellar
   (`docs/source/examples/implicit_sellar_i.ipynb`): `x` and `g1` are discipline 1's, `g2`
   discipline 2's, `z1, z2` shared; `tests/test_partition.py`.
2. The distributed `absorbing` (shared requirements only), `LocalInTop`, and the part
   building of 2.1 as a helper returning ops; tested on the outline it leaves.
3. ASO (needs nothing more): `Plan(sellar) + ASO(...)`, its outline pinned and its optimum
   matched against MDF's (f = 3.18339).
4. `Discrepancy` (the choice, the mint, pytree's default) and `Relax`; `tests/test_relax.py`.
5. CO: outline pinned; numerics only once the differentiable backend question (section 3) is
   answered. CO is known to converge badly at the optimum (the system's constraint
   gradients vanish there); test its graph, not its convergence.
6. ATC, after Q4 is answered.
7. `__init__.py`'s dependency diagram and `__all__`; `assemblies/jax.py`'s re-exports.

## 5. Ask the owner before building

- **Q1** Parts built after the placing (proposed: every monolithic stage untouched, the
  local requirements inert until then), or before the cutting (the parts would be problems
  on the top's cycle during cutting, folded as boxes and placed as declared problems:
  more to tell apart)?
- **Q2** `ByReaders`' requirement rule (by who computes the condition): right, or should
  every local requirement be named (`Locals` only, no inference)?
- **Q3** `Relax` on a part that already has an objective (a declared local objective, as
  in ATC's `f_i`): add, or refuse?
- **Q4** ATC's outer loop: a driver family (proposed) or a graph-level iteration (a
  closing whose problem owns the weights)?
- **Q5** Names: "part" vs "subproblem" vs "subsystem"; "system" for what is left of the
  top. The handoff's section 3.5 already notes architecture names saying *problem*.

## 6. Declined or deferred (reopen only deliberately)

- BLISS, BLISS-2000, CSSO, QSD: they put sensitivities or response surfaces in the graph
  (a node whose value is a derivative of another's optimum, or a fitted model). That is a
  new node kind or a derivative mint, first.
- IPD/EPD, ECO: variants of ATC/CO by penalty form or by local constraint handling; once
  `Relax` and Q4 exist each is a level, not a mechanism.
- **Splitting the top** (`ModelReading.split`, a `Split` op, a `join`/`split` theorem
  test): the first draft's, dropped 2026-12-04. It merged the model (`absorbing`) only to
  parse it apart again; the model is declared unmerged, so a distributed level leaves the
  local requirements out and builds parts from them with `Combine`, `Determine`,
  `SetOwnsInside`. A local relation written inside the top is refused (`LocalInTop`).
- A distributed level as one big op that computes the parts itself: no, existing ops +
  relax + nest compose, and each refuses on its own.
- Choosing a partition automatically beyond `ByReaders` (e.g. by sparsity): roadmap.

## 7. Compared with the monolithic levels

Sections 1-6 were drafted without reading `Monolithic`, `MultidisciplinaryFeasible`,
`IndividualFeasible`, `Simultaneous`, `MDF`, `IDF`, `SAND` (only the `Architecture` skeleton,
`Coupled`, `Analysis`, `MDA`, the cut rules, `Combine` and the relational registrations), then
checked against them. What the comparison changed:

- **No fourth `Architecture` stage.** The draft added `_Distributing` to the skeleton. The
  monolithic levels put every difference in one hook, `combining(opened, closures)`, and
  leave the stages alone; a distributed level does the same, its `combining` ending in a
  `Composite` decided off the graph the placing leaves (handoff section 3.3's "an op decided
  in stages nests Composites").
- **They are `Monolithic`s.** A top, `absorbing` (requirements reached by the design,
  combined in), `outside` with `analysis` for off-cycle cycles: all reused. `partition`
  becomes a kw-only field like `analysis`; `combines_declared = False` as in MDF and IDF.
- **Early refusal.** `check_top_combinable` shows the house style, a design check on the
  architecture that refuses before anything applies: hence `LocalInTop` there, not in an op
  mid-plan.
- **CO's coupling consistency sits on the system.** `IndividualFeasible` combines every
  `FixedPointCut` closure into the top, so `^copy.y = y` lands on the system. CO wants it
  in the part that computes `y`, so `Relax` takes a `source`: the move is explicit.
- **Requirements arrive absorbed.** Local constraints come in through
  `reached_requirements` and the merged top. The first draft split that top again; the
  owner's review (2026-12-04) pointed out the model starts unmerged, so the distributed
  `absorbing` takes only the shared requirements and parts are built from the rest
  (section 2.1). This removed `split`, `Split`, its refusals and the theorem test.

Where the draft deliberately does not follow the monolithic code (it is not the house
style elsewhere, or handoff section 3.3 already lists it as open):

- `Monolithic.outside` builds a whole `MDA(...).resolution(off)` and splices its stage
  lists back together; `Resolution` is due to go (handoff 3.3, Open). Nothing distributed
  may read `resolution` or `Resolution`: the distributing stage reads the graph it is
  applied to.
- Levels vs finals: `MDF` / `IDF` / `SAND` only bind `boxes`, and each repeats
  `__repr__ = self._repr()`. CO and ATC have one sensible box choice (`Disciplines`), so no
  level/final pair: one class each ("mechanism should shrink"), `__repr__` once on a shared
  base if it is needed at all.
- `combines_declared` is a class flag that changes two base methods (`nesting_inside`,
  `check_implicit_models`); a distributed level sets it to `False`, but adds no flag of its
  own: what differs goes in `combining` and in its own checks.
- The finals' `combining(self, opened, closures)` lack annotations; the new ones carry them,
  and docstrings follow the convention (`Refuses:` on `Relax` and the partition).
- `check_top_combinable`'s violation (`NotCombinable`) carries no remedy; `LocalInTop`
  names one (declare it as a requirement beside the top).

Unchanged by the comparison: `Partition` patterned on `Boxes`; `Discrepancy` as a chosen computation patterned on `Closing`; the
graph-vs-driver line (Q4); the deferred list.
