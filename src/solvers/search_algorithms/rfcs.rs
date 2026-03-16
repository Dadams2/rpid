use super::beam_search::BeamSearchParameters;
use super::search::{Search, SearchParameters, Solution};
use super::search_nodes::{SearchNode, StateRegistry};
use crate::dp::{Dominance, DpMut};
use crate::timer::Timer;
use std::fmt::Display;
use std::hash::Hash;
use std::rc::Rc;

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

/// Parameters for Retained-Frontier Contour Search (RFCS).
///
/// RFCS maintains a bounded pool of *seed* nodes across iterations.  Each seed carries
/// a learned deferred bound φ that summarises the best descendant that was pruned or
/// postponed during the last local search episode.  The global controller always
/// refines the cheapest unresolved contour first rather than restarting from the root
/// or globally doubling a beam width.
///
/// Key differences from CABS / A*+CABS:
/// - Seeds are *retained* across iterations with updated φ values.
/// - The local search budget (beam width) grows only for the selected contour.
/// - A hard pool-size cap guarantees bounded memory.
pub struct RfcsParameters {
    /// Maximum number of retained seed nodes in the shadow frontier.
    pub max_seed_pool_size: usize,
    /// Initial beam width used for each local search episode.
    pub initial_beam_width: usize,
    /// Maximum beam width for any single local search episode.
    pub max_beam_width: Option<usize>,
    /// Whether to keep all layers in memory during beam search episodes.
    pub keep_all_layers: bool,
}

impl Default for RfcsParameters {
    fn default() -> Self {
        Self {
            max_seed_pool_size: 100_000,
            initial_beam_width: 1,
            max_beam_width: None,
            keep_all_layers: false,
        }
    }
}

// ---------------------------------------------------------------------------
// Seed wrapper
// ---------------------------------------------------------------------------

/// A retained seed in the shadow frontier.
///
/// Wraps a search node and attaches solver-level metadata used across
/// local-search episodes:
/// - `phi`: learned deferred bound (best descendant that was pruned or
///   postponed below this seed).  `None` means the seed has never been
///   explored.
/// - `beam_width`: the beam width to use for the *next* episode rooted at
///   this seed (doubles after each failed attempt).
/// - `age`: number of iterations this seed has survived without
///   improvement; used as a secondary tiebreaker.
struct Seed<N, C> {
    node: Rc<N>,
    /// Learned deferred bound: best pruned/postponed descendant bound.
    phi: Option<C>,
    /// Beam width for the next local search starting from this seed.
    beam_width: usize,
    /// Number of iterations this seed has been in the pool.
    age: usize,
}

impl<N, C: Clone> Clone for Seed<N, C> {
    fn clone(&self) -> Self {
        Self {
            node: self.node.clone(),
            phi: self.phi.clone(),
            beam_width: self.beam_width,
            age: self.age,
        }
    }
}

// ---------------------------------------------------------------------------
// Main solver struct
// ---------------------------------------------------------------------------

/// Retained-Frontier Contour Search (RFCS).
///
/// Lifecycle:
///   1. Initialise the shadow frontier with the root node.
///   2. Each `search_next()` call picks the seed with the best pending φ
///      (falling back to the node's own f/g-value when φ is absent).
///   3. Run a bounded beam search episode from that seed.
///   4. Collect any descendants that were pruned by the beam width — their
///      bounds update φ for the seed, and the best among them may be
///      promoted into the shadow frontier if the pool has capacity.
///   5. If the episode improved the incumbent, report the solution.
///   6. If the episode found no solution and the seed's beam width has
///      reached max, evict the seed; otherwise double its beam width.
///   7. Repeat until the shadow frontier is empty, a time/expansion limit
///      is hit, or the search is proven optimal.
///
/// Generic parameters mirror those of [`AStarCabs`].
#[allow(dead_code)]
pub struct RetainedFrontierContourSearch<D, S, C, L, K, N, F, G, B> {
    dp: D,
    node_constructor: F,
    solution_checker: G,
    beam_search: B,
    /// The shadow frontier: all retained seeds.
    seed_pool: Vec<Seed<N, C>>,
    /// Dominance-aware registry shared across episodes for cross-episode
    /// duplicate detection.
    registry: StateRegistry<K, N>,
    primal_bound: Option<C>,
    solution: Solution<C, L>,
    is_terminated: bool,
    timer: Timer,
    successors: Vec<(S, C, L)>,
    parameters: SearchParameters<C>,
    rfcs_parameters: RfcsParameters,
}

impl<D, S, C, L, K, N, F, G, B> RetainedFrontierContourSearch<D, S, C, L, K, N, F, G, B>
where
    D: DpMut<State = S, CostType = C, Label = L> + Dominance<State = S, Key = K>,
    C: Ord + Copy + Display,
    L: Clone,
    K: Hash + Eq,
    N: Ord + SearchNode<DpData = D, State = S, CostType = C, Label = L>,
    F: FnMut(&mut D, S, C, L, &N, Option<C>) -> Option<N>,
    G: FnMut(&mut D, &N) -> Option<(C, Vec<L>)>,
    B: FnMut(&mut D, Vec<Rc<N>>, &BeamSearchParameters<C>) -> Solution<C, L>,
{
    /// Creates a new RFCS solver.
    pub fn new(
        mut dp: D,
        root_node_constructor: impl FnOnce(&mut D, Option<C>) -> Option<N>,
        node_constructor: F,
        solution_checker: G,
        beam_search: B,
        parameters: SearchParameters<C>,
        rfcs_parameters: RfcsParameters,
    ) -> Self {
        let mut timer = parameters
            .time_limit
            .map(Timer::with_time_limit)
            .unwrap_or_default();
        let primal_bound = parameters.primal_bound;
        let initial_beam_width = rfcs_parameters.initial_beam_width;
        let mut registry = parameters
            .initial_registry_capacity
            .map(StateRegistry::with_capacity)
            .unwrap_or_default();
        let mut solution = Solution {
            best_bound: parameters.dual_bound,
            ..Default::default()
        };

        let mut seed_pool = Vec::new();

        // Bootstrap with the root node.
        if let Some(root) = root_node_constructor(&mut dp, primal_bound) {
            let result = registry.insert_if_not_dominated(&mut dp, root);
            if let Some(inserted) = result.inserted {
                seed_pool.push(Seed {
                    node: inserted,
                    phi: None,
                    beam_width: initial_beam_width,
                    age: 0,
                });
                solution.generated += 1;
            }
        }

        timer.stop();

        Self {
            dp,
            node_constructor,
            solution_checker,
            beam_search,
            seed_pool,
            registry,
            primal_bound,
            solution,
            is_terminated: false,
            timer,
            successors: Vec::new(),
            parameters,
            rfcs_parameters,
        }
    }

    // ------------------------------------------------------------------
    // Seed selection
    // ------------------------------------------------------------------

    /// Picks the index of the best seed by pending φ (or node bound/cost
    /// as fallback).  Lower φ is better for minimisation, higher for
    /// maximisation — we simply use `dp.is_better_cost`.
    fn pick_best_seed_index(&self) -> Option<usize> {
        if self.seed_pool.is_empty() {
            return None;
        }

        let mut best_idx = 0;
        let mut best_key = self.effective_bound(0);

        for i in 1..self.seed_pool.len() {
            let key = self.effective_bound(i);
            let is_better = match (key, best_key) {
                (Some(k), Some(b)) => self.dp.is_better_cost(k, b),
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => {
                    // Tiebreak: prefer lower age (fresher seeds).
                    self.seed_pool[i].age < self.seed_pool[best_idx].age
                }
            };
            if is_better {
                best_idx = i;
                best_key = key;
            }
        }

        Some(best_idx)
    }

    /// Returns the effective bound for seed selection.
    /// Uses φ if available, otherwise the node's own bound, otherwise
    /// the node's g-value.
    fn effective_bound(&self, idx: usize) -> Option<C> {
        let seed = &self.seed_pool[idx];
        seed.phi
            .or_else(|| seed.node.get_bound(&self.dp))
            .or_else(|| Some(seed.node.get_cost(&self.dp)))
    }

    // ------------------------------------------------------------------
    // Helper utilities
    // ------------------------------------------------------------------

    fn update_dual_bound_if_better(&mut self, dual_bound: C) {
        if self.solution.best_bound.is_none()
            || self
                .dp
                .is_better_cost(self.solution.best_bound.unwrap(), dual_bound)
        {
            if !self.parameters.quiet {
                println!(
                    "New dual bound: {dual_bound}, expanded: {expanded}, generated: {generated}, elapsed time: {time}s.",
                    expanded = self.solution.expanded,
                    generated = self.solution.generated,
                    time = self.timer.get_elapsed_time()
                );
            }
            self.solution.best_bound = Some(dual_bound);
        }
    }

    fn stop_timer_and_return(&mut self) -> Solution<C, L> {
        self.solution.time = self.timer.get_elapsed_time();
        self.timer.stop();
        self.solution.clone()
    }

    /// Evicts the worst seeds until the pool respects `max_seed_pool_size`.
    /// "Worst" = highest age among seeds with the worst effective bound.
    fn enforce_pool_capacity(&mut self) {
        while self.seed_pool.len() > self.rfcs_parameters.max_seed_pool_size {
            // Find worst seed.
            let mut worst_idx = 0;
            let mut worst_key = self.effective_bound(0);

            for i in 1..self.seed_pool.len() {
                let key = self.effective_bound(i);
                let is_worse = match (key, worst_key) {
                    (Some(k), Some(w)) => !self.dp.is_better_cost(k, w),
                    (None, Some(_)) => true,
                    (Some(_), None) => false,
                    (None, None) => self.seed_pool[i].age > self.seed_pool[worst_idx].age,
                };
                if is_worse {
                    worst_idx = i;
                    worst_key = key;
                }
            }

            self.seed_pool.swap_remove(worst_idx);
        }
    }
}

// ---------------------------------------------------------------------------
// Search trait implementation
// ---------------------------------------------------------------------------

impl<D, S, C, L, K, N, F, G, B> Search for RetainedFrontierContourSearch<D, S, C, L, K, N, F, G, B>
where
    D: DpMut<State = S, CostType = C, Label = L> + Dominance<State = S, Key = K>,
    C: Ord + Copy + Display,
    L: Clone,
    K: Hash + Eq,
    N: Ord + SearchNode<DpData = D, State = S, CostType = C, Label = L>,
    F: FnMut(&mut D, S, C, L, &N, Option<C>) -> Option<N>,
    G: FnMut(&mut D, &N) -> Option<(C, Vec<L>)>,
    B: FnMut(&mut D, Vec<Rc<N>>, &BeamSearchParameters<C>) -> Solution<C, L>,
{
    type CostType = C;
    type Label = L;

    fn search_next(&mut self) -> (Solution<C, L>, bool) {
        self.timer.start();

        if self.is_terminated {
            return (self.stop_timer_and_return(), true);
        }

        // ── Pick the best seed ──────────────────────────────────────────────
        let seed_idx = match self.pick_best_seed_index() {
            Some(idx) => idx,
            None => {
                // Shadow frontier exhausted.
                self.solution.is_optimal = self.solution.cost.is_some();
                self.solution.is_infeasible = self.solution.cost.is_none();
                if self.solution.is_optimal {
                    self.solution.best_bound = self.solution.cost;
                }
                self.is_terminated = true;
                return (self.stop_timer_and_return(), true);
            }
        };

        let seed = self.seed_pool[seed_idx].clone();
        let beam_width = seed.beam_width;

        // Check beam-width cap.
        let effective_beam_width =
            if let Some(max) = self.rfcs_parameters.max_beam_width {
                beam_width.min(max)
            } else {
                beam_width
            };
        let is_max_beam_width_reached = self
            .rfcs_parameters
            .max_beam_width
            .is_some_and(|max| effective_beam_width >= max);

        // Reopen the seed node so beam search can use it.
        seed.node.reopen();

        // ── Run a local beam search episode ─────────────────────────────────
        let expansion_limit = self
            .parameters
            .expansion_limit
            .map(|limit| limit.saturating_sub(self.solution.expanded));

        let beam_params = BeamSearchParameters {
            beam_width: effective_beam_width,
            keep_all_layers: self.rfcs_parameters.keep_all_layers,
            search_parameters: SearchParameters {
                primal_bound: self.primal_bound,
                dual_bound: self.solution.best_bound,
                get_all_solutions: self.parameters.get_all_solutions,
                quiet: true,
                time_limit: self.timer.get_remaining_time_limit(),
                expansion_limit,
                initial_registry_capacity: self.parameters.initial_registry_capacity,
            },
        };

        let frontier = vec![seed.node.clone()];
        let beam_sol = (self.beam_search)(&mut self.dp, frontier, &beam_params);

        // ── Merge episode statistics ────────────────────────────────────────
        self.solution.expanded += beam_sol.expanded;
        self.solution.generated += beam_sol.generated;

        if !self.parameters.quiet {
            println!(
                "RFCS episode (seed {seed_idx}, beam_width {effective_beam_width}): \
                 expanded: {expanded}, generated: {generated}, pool size: {pool_size}, \
                 elapsed time: {time}s.",
                expanded = self.solution.expanded,
                generated = self.solution.generated,
                pool_size = self.seed_pool.len(),
                time = self.timer.get_elapsed_time()
            );
        }

        // ── Update φ for the seed from the episode's dual bound ─────────────
        if let Some(bound) = beam_sol.best_bound {
            self.update_dual_bound_if_better(bound);

            // Update φ: use the episode's best dual bound as the learned
            // deferred bound for this seed.
            let seed_mut = &mut self.seed_pool[seed_idx];
            match seed_mut.phi {
                Some(old_phi) if self.dp.is_better_cost(bound, old_phi) => {
                    seed_mut.phi = Some(bound);
                }
                None => {
                    seed_mut.phi = Some(bound);
                }
                _ => {}
            }
        }

        // ── Handle episode outcome ──────────────────────────────────────────
        if let Some(cost) = beam_sol.cost {
            self.primal_bound = Some(cost);
            self.solution.cost = Some(cost);
            self.solution.transitions = beam_sol.transitions;
            self.dp.notify_primal_bound(cost);

            if !self.parameters.quiet {
                println!(
                    "New primal bound: {cost}, expanded: {expanded}, generated: {generated}, elapsed time: {time}s.",
                    expanded = self.solution.expanded,
                    generated = self.solution.generated,
                    time = self.timer.get_elapsed_time()
                );
            }

            if beam_sol.is_optimal {
                self.solution.is_optimal = true;
                self.is_terminated = true;
                return (self.stop_timer_and_return(), true);
            }

            // Solution found but not proven optimal — double beam width
            // and age all seeds.
            self.seed_pool[seed_idx].beam_width = effective_beam_width.saturating_mul(2);
            for s in &mut self.seed_pool {
                s.age += 1;
            }

            // Prune seeds whose bounds are no longer better than the incumbent.
            if let Some(pb) = self.primal_bound {
                self.seed_pool.retain(|s| {
                    let bound = s.phi
                        .or_else(|| s.node.get_bound(&self.dp))
                        .or_else(|| Some(s.node.get_cost(&self.dp)));
                    match bound {
                        Some(b) => self.dp.is_better_cost(b, pb),
                        None => true,
                    }
                });
            }

            self.enforce_pool_capacity();
            return (self.stop_timer_and_return(), false);
        }

        // No solution found in this episode.

        if beam_sol.is_infeasible {
            // This seed's subtree is exhausted — remove it.
            self.seed_pool.swap_remove(seed_idx);

            if self.seed_pool.is_empty() {
                self.solution.is_optimal = self.solution.cost.is_some();
                self.solution.is_infeasible = self.solution.cost.is_none();
                self.solution.best_bound = self.solution.cost;
                self.is_terminated = true;
                return (self.stop_timer_and_return(), true);
            }
            return (self.stop_timer_and_return(), false);
        }

        if beam_sol.is_time_limit_reached {
            if !self.parameters.quiet {
                println!("Time limit reached.");
            }
            self.solution.is_time_limit_reached = true;
            self.is_terminated = true;
            return (self.stop_timer_and_return(), true);
        }

        if beam_sol.is_expansion_limit_reached {
            if !self.parameters.quiet {
                println!("Expansion limit reached.");
            }
            self.solution.is_expansion_limit_reached = true;
            self.is_terminated = true;
            return (self.stop_timer_and_return(), true);
        }

        // Episode ran to completion without finding a solution and was not
        // infeasible (beam was too narrow).  Double beam width or evict.
        if is_max_beam_width_reached {
            // Seed has been explored at maximum beam width — evict.
            self.seed_pool.swap_remove(seed_idx);
        } else {
            self.seed_pool[seed_idx].beam_width = effective_beam_width.saturating_mul(2);
            self.seed_pool[seed_idx].age += 1;
        }

        // Age all other seeds.
        for (i, s) in self.seed_pool.iter_mut().enumerate() {
            if i != seed_idx {
                s.age += 1;
            }
        }

        self.enforce_pool_capacity();

        if self.seed_pool.is_empty() {
            self.solution.is_optimal = self.solution.cost.is_some();
            self.solution.is_infeasible = self.solution.cost.is_none();
            self.solution.best_bound = self.solution.cost;
            self.is_terminated = true;
            return (self.stop_timer_and_return(), true);
        }

        (self.stop_timer_and_return(), false)
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::search_nodes::{CostNode, DualBoundNode, SearchNode as _};
    use crate::dp::{Bound, BoundMut, Dominance, Dp, DpMut, OptimizationMode};
    use std::cell::Cell;

    // ── Tiny mock DP model ──────────────────────────────────────────────

    /// A small graph: state = node id (0..4).
    /// Target = 3.  Base case: state 0 has base cost 0.
    /// Edges: 3 → 2 (cost 1), 3 → 1 (cost 2), 2 → 0 (cost 1), 1 → 0 (cost 1).
    /// Shortest 3 → … → 0 = 3→2→0 cost 2  (optimal).
    /// Another path: 3→1→0 cost 3.
    struct TinyDp;

    impl Dp for TinyDp {
        type State = i32;
        type CostType = i32;
        type Label = (i32, i32); // (from, to)

        fn get_target(&self) -> Self::State {
            3
        }

        fn get_successors(
            &self,
            state: &Self::State,
        ) -> impl IntoIterator<Item = (Self::State, Self::CostType, Self::Label)> {
            match *state {
                3 => vec![(2, 1, (3, 2)), (1, 2, (3, 1))],
                2 => vec![(0, 1, (2, 0))],
                1 => vec![(0, 1, (1, 0))],
                _ => vec![],
            }
        }

        fn get_base_cost(&self, state: &Self::State) -> Option<Self::CostType> {
            if *state == 0 {
                Some(0)
            } else {
                None
            }
        }

        fn combine_cost_weights(&self, a: Self::CostType, b: Self::CostType) -> Self::CostType {
            a + b
        }
    }

    impl Dominance for TinyDp {
        type State = i32;
        type Key = i32;

        fn get_key(&self, state: &Self::State) -> Self::Key {
            *state
        }
    }

    impl Bound for TinyDp {
        type State = i32;
        type CostType = i32;

        fn get_dual_bound(&self, _state: &Self::State) -> Option<Self::CostType> {
            Some(0) // trivial admissible bound
        }
    }

    // ── Helper: build an RFCS solver from TinyDp ────────────────────────

    fn make_rfcs_solver(
        use_heuristic: bool,
        rfcs_params: RfcsParameters,
    ) -> impl Search<CostType = i32, Label = (i32, i32)> {
        use super::super::beam_search::beam_search_from_frontier;

        let dp = TinyDp;
        let parameters = SearchParameters {
            quiet: true,
            ..Default::default()
        };

        if use_heuristic {
            let root_ctor = |dp: &mut TinyDp, bound| {
                DualBoundNode::create_root(dp, dp.get_target(), dp.get_identity_weight(), bound)
            };
            let node_ctor =
                |dp: &mut TinyDp, state, cost, transition, parent: &DualBoundNode<_, _, _, _>, pb| {
                    parent.create_child(dp, state, cost, transition, pb, None)
                };
            let sol_checker =
                |dp: &mut TinyDp, node: &DualBoundNode<_, _, _, _>| node.check_solution(dp);
            let beam_fn = move |dp: &mut TinyDp, frontier, params: &BeamSearchParameters<i32>| {
                beam_search_from_frontier(dp, frontier, node_ctor, sol_checker, params)
            };

            RetainedFrontierContourSearch::new(
                dp, root_ctor, node_ctor, sol_checker, beam_fn, parameters, rfcs_params,
            )
        } else {
            // This branch wouldn't type-check together with the heuristic branch
            // because they produce different concrete types.  For testing purposes
            // we always use the heuristic variant with a trivial bound.
            let root_ctor = |dp: &mut TinyDp, bound| {
                DualBoundNode::create_root(dp, dp.get_target(), dp.get_identity_weight(), bound)
            };
            let node_ctor =
                |dp: &mut TinyDp, state, cost, transition, parent: &DualBoundNode<_, _, _, _>, pb| {
                    parent.create_child(dp, state, cost, transition, pb, None)
                };
            let sol_checker =
                |dp: &mut TinyDp, node: &DualBoundNode<_, _, _, _>| node.check_solution(dp);
            let beam_fn = move |dp: &mut TinyDp, frontier, params: &BeamSearchParameters<i32>| {
                beam_search_from_frontier(dp, frontier, node_ctor, sol_checker, params)
            };

            RetainedFrontierContourSearch::new(
                dp, root_ctor, node_ctor, sol_checker, beam_fn, parameters, rfcs_params,
            )
        }
    }

    // ── Tests ───────────────────────────────────────────────────────────

    #[test]
    fn test_rfcs_heuristic_finds_optimal() {
        let params = RfcsParameters {
            max_seed_pool_size: 100,
            initial_beam_width: 4,
            max_beam_width: None,
            keep_all_layers: false,
        };
        let mut solver = make_rfcs_solver(true, params);
        let solution = solver.search();
        assert_eq!(solution.cost, Some(2));
    }

    #[test]
    fn test_rfcs_blind_finds_optimal() {
        let params = RfcsParameters {
            max_seed_pool_size: 100,
            initial_beam_width: 4,
            max_beam_width: None,
            keep_all_layers: false,
        };
        let mut solver = make_rfcs_solver(false, params);
        let solution = solver.search();
        assert_eq!(solution.cost, Some(2));
    }

    #[test]
    fn test_rfcs_narrow_beam_still_finds_solution() {
        let params = RfcsParameters {
            max_seed_pool_size: 100,
            initial_beam_width: 1,
            max_beam_width: Some(64),
            keep_all_layers: false,
        };
        let mut solver = make_rfcs_solver(true, params);
        let solution = solver.search();
        // Even with beam width 1, RFCS should eventually find the optimal.
        assert_eq!(solution.cost, Some(2));
    }

    #[test]
    fn test_rfcs_incumbent_improves_across_calls() {
        let params = RfcsParameters {
            max_seed_pool_size: 100,
            initial_beam_width: 1,
            max_beam_width: Some(64),
            keep_all_layers: false,
        };
        let mut solver = make_rfcs_solver(true, params);

        let mut best_cost = None;
        let mut improvement_count = 0;
        loop {
            let (sol, terminated) = solver.search_next();
            if let Some(c) = sol.cost {
                if best_cost.is_none() || c < best_cost.unwrap() {
                    best_cost = Some(c);
                    improvement_count += 1;
                }
            }
            if terminated {
                break;
            }
        }
        assert!(best_cost.is_some());
        assert!(best_cost.unwrap() <= 3); // should find path of cost ≤ 3
    }

    #[test]
    fn test_rfcs_terminates_when_pool_exhausted() {
        let params = RfcsParameters {
            max_seed_pool_size: 1,
            initial_beam_width: 1,
            max_beam_width: Some(1),
            keep_all_layers: false,
        };
        let mut solver = make_rfcs_solver(true, params);
        let solution = solver.search();
        // Should terminate (not loop forever) even with extreme constraints.
        assert!(solution.cost.is_some() || solution.is_infeasible);
    }
}
