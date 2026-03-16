use super::beam_search::BeamSearchParameters;
use super::search::{Search, SearchParameters, Solution};
use super::search_nodes::{SearchNode, StateRegistry};
use crate::dp::{Dominance, DpMut};
use crate::timer::Timer;
use std::collections::BinaryHeap;
use std::fmt::Display;
use std::hash::Hash;
use std::rc::Rc;

/// Parameters for A*+CABS.
///
/// A*+CABS first runs A* (or Dijkstra for the blind variant) for a fixed number of
/// expansions to build a high-quality frontier, then switches to CABS-style doubling beam
/// search starting from that frontier instead of the root. This avoids CABS's main
/// weakness of re-exploring the same prefix on every beam-width doubling.
pub struct AStarCabsParameters {
    /// Number of A* expansions before switching to the CABS beam phase.
    pub astar_expansion_limit: usize,
    /// Initial beam width for the CABS phase.
    pub initial_beam_width: usize,
    /// Maximum beam width. `None` means unbounded.
    pub max_beam_width: Option<usize>,
    /// Whether to keep all layers in memory during beam search.
    pub keep_all_layers: bool,
}

impl Default for AStarCabsParameters {
    fn default() -> Self {
        Self {
            astar_expansion_limit: 100_000,
            initial_beam_width: 1,
            max_beam_width: None,
            keep_all_layers: false,
        }
    }
}

/// A*+CABS: runs best-first search until an expansion limit, then switches to CABS beam
/// search starting from the A* open-list frontier.
///
/// - `D` is the DP model.
/// - `S` is the state type.
/// - `C` is the cost type.
/// - `L` is the transition label type.
/// - `K` is the dominance key type.
/// - `N` is the search node type.
/// - `R` is the root node constructor.
/// - `F` is the node constructor (shared by A* and beam phases).
/// - `G` is the solution checker.
/// - `B` is the beam search closure taking a frontier `Vec<Rc<N>>`.
pub struct AStarCabs<D, S, C, L, K, N, F, G, B> {
    dp: D,
    node_constructor: F,
    solution_checker: G,
    beam_search: B,
    // A* phase open list (becomes the frontier on cutoff).
    open: BinaryHeap<Rc<N>>,
    registry: StateRegistry<K, N>,
    // Frontier collected when transitioning from A* → beam phase.
    frontier: Vec<Rc<N>>,
    astar_phase_done: bool,
    astar_expanded: usize,
    // CABS beam phase state.
    beam_width: usize,
    primal_bound: Option<C>,
    solution: Solution<C, L>,
    is_terminated: bool,
    timer: Timer,
    successors: Vec<(S, C, L)>,
    parameters: SearchParameters<C>,
    astar_cabs_parameters: AStarCabsParameters,
}

impl<D, S, C, L, K, N, F, G, B> AStarCabs<D, S, C, L, K, N, F, G, B>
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
    /// Creates a new A*+CABS solver.
    pub fn new(
        mut dp: D,
        root_node_constructor: impl FnOnce(&mut D, Option<C>) -> Option<N>,
        node_constructor: F,
        solution_checker: G,
        beam_search: B,
        parameters: SearchParameters<C>,
        astar_cabs_parameters: AStarCabsParameters,
    ) -> Self {
        let mut timer = parameters
            .time_limit
            .map(Timer::with_time_limit)
            .unwrap_or_default();
        let primal_bound = parameters.primal_bound;
        let beam_width = astar_cabs_parameters.initial_beam_width;
        let mut registry = parameters
            .initial_registry_capacity
            .map(StateRegistry::with_capacity)
            .unwrap_or_default();
        let mut open = BinaryHeap::new();
        let mut solution = Solution {
            best_bound: parameters.dual_bound,
            ..Default::default()
        };

        // Initialise A* with the root node.
        if let Some(root) = root_node_constructor(&mut dp, primal_bound) {
            let result = registry.insert_if_not_dominated(&mut dp, root);
            if let Some(inserted) = result.inserted {
                open.push(inserted);
                solution.generated += 1;
            }
        }

        timer.stop();

        Self {
            dp,
            node_constructor,
            solution_checker,
            beam_search,
            open,
            registry,
            frontier: Vec::new(),
            astar_phase_done: false,
            astar_expanded: 0,
            beam_width,
            primal_bound,
            solution,
            is_terminated: false,
            timer,
            successors: Vec::new(),
            parameters,
            astar_cabs_parameters,
        }
    }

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
}

impl<D, S, C, L, K, N, F, G, B> Search for AStarCabs<D, S, C, L, K, N, F, G, B>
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

        // ── A* phase ────────────────────────────────────────────────────────────
        if !self.astar_phase_done {
            loop {
                // Global time-limit check.
                if self.timer.check_time_limit() {
                    if !self.parameters.quiet {
                        println!("Time limit reached during A* phase.");
                    }
                    self.solution.is_time_limit_reached = true;
                    self.is_terminated = true;
                    return (self.stop_timer_and_return(), true);
                }

                // Global expansion-limit check.
                if let Some(limit) = self.parameters.expansion_limit {
                    if self.solution.expanded >= limit {
                        if !self.parameters.quiet {
                            println!("Expansion limit reached during A* phase.");
                        }
                        self.solution.is_expansion_limit_reached = true;
                        self.is_terminated = true;
                        return (self.stop_timer_and_return(), true);
                    }
                }

                // A*-phase cutoff → switch to CABS.
                if self.astar_expanded >= self.astar_cabs_parameters.astar_expansion_limit {
                    if !self.parameters.quiet {
                        println!(
                            "A* phase complete ({astar_expanded} expansions, {frontier} frontier nodes). \
                             Switching to CABS with initial beam width {beam_width}.",
                            astar_expanded = self.astar_expanded,
                            frontier = self.open.len(),
                            beam_width = self.beam_width,
                        );
                    }
                    // Drain remaining open list to build the frontier.
                    self.frontier = self.open.drain().collect();
                    self.astar_phase_done = true;
                    return (self.stop_timer_and_return(), false);
                }

                let node = match self.open.pop() {
                    Some(n) => n,
                    None => {
                        // A* exhausted the search space — result is optimal or infeasible.
                        self.solution.is_optimal = self.solution.cost.is_some();
                        self.solution.is_infeasible = self.solution.cost.is_none();
                        if self.solution.is_optimal {
                            self.solution.best_bound = self.solution.cost;
                        }
                        self.is_terminated = true;
                        return (self.stop_timer_and_return(), true);
                    }
                };

                if node.is_closed() {
                    continue;
                }

                node.close();

                // Prune by bound.
                if let (Some(dual_bound), Some(primal)) =
                    (node.get_bound(&self.dp), self.primal_bound)
                {
                    if !self.dp.is_better_cost(dual_bound, primal) {
                        continue;
                    }
                }

                // Update dual bound from the node just popped.
                if let Some(bound) = node.get_bound(&self.dp) {
                    self.update_dual_bound_if_better(bound);
                }

                // Check for a solution.
                if let Some((cost, transitions)) =
                    (self.solution_checker)(&mut self.dp, &node)
                {
                    if self.primal_bound.is_none_or(|b| self.dp.is_better_cost(cost, b)) {
                        self.primal_bound = Some(cost);
                        self.solution.cost = Some(cost);
                        self.solution.transitions = transitions;
                        self.dp.notify_primal_bound(cost);
                        self.solution.is_optimal = true;
                        self.is_terminated = true;

                        if !self.parameters.quiet {
                            println!(
                                "New primal bound: {cost}, expanded: {expanded}, generated: {generated}, elapsed time: {time}s.",
                                expanded = self.solution.expanded,
                                generated = self.solution.generated,
                                time = self.timer.get_elapsed_time()
                            );
                        }
                    }
                    // A* found the optimal solution — terminate.
                    return (self.stop_timer_and_return(), true);
                }

                // Expand successors.
                let state = node.get_state(&self.dp);
                let cost = node.get_cost(&self.dp);
                self.dp.get_successors(state, &mut self.successors);

                self.successors
                    .drain(..)
                    .for_each(|(succ_state, weight, transition)| {
                        let succ_cost = self.dp.combine_cost_weights(cost, weight);
                        let pb = self.primal_bound;
                        if let Some(succ_node) = (self.node_constructor)(
                            &mut self.dp,
                            succ_state,
                            succ_cost,
                            transition,
                            &node,
                            pb,
                        ) {
                            let result =
                                self.registry.insert_if_not_dominated(&mut self.dp, succ_node);
                            if let Some(inserted) = result.inserted {
                                self.open.push(inserted);
                                self.solution.generated += 1;
                            }
                        }
                    });

                self.solution.expanded += 1;
                self.astar_expanded += 1;
            }
        }

        // ── CABS beam phase ──────────────────────────────────────────────────────
        let is_max_beam_width_reached =
            if let Some(max_beam_width) = self.astar_cabs_parameters.max_beam_width {
                if self.beam_width >= max_beam_width {
                    self.beam_width = max_beam_width;
                    true
                } else {
                    false
                }
            } else {
                false
            };

        // Reopen all frontier nodes so they are usable in this iteration.
        for node in &self.frontier {
            node.reopen();
        }

        let expansion_limit = self
            .parameters
            .expansion_limit
            .map(|limit| limit.saturating_sub(self.solution.expanded));

        let beam_params = BeamSearchParameters {
            beam_width: self.beam_width,
            keep_all_layers: self.astar_cabs_parameters.keep_all_layers,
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

        let beam_sol =
            (self.beam_search)(&mut self.dp, self.frontier.clone(), &beam_params);

        self.solution.expanded += beam_sol.expanded;
        self.solution.generated += beam_sol.generated;

        if !self.parameters.quiet {
            println!(
                "Searched with beam width {beam_width}, expanded: {expanded}, generated: {generated}, elapsed time: {time}s.",
                beam_width = self.beam_width,
                expanded = self.solution.expanded,
                generated = self.solution.generated,
                time = self.timer.get_elapsed_time()
            );
        }

        if let Some(bound) = beam_sol.best_bound {
            self.update_dual_bound_if_better(bound);
        }

        if let Some(cost) = beam_sol.cost {
            self.primal_bound = Some(cost);
            self.solution.cost = Some(cost);
            self.solution.transitions = beam_sol.transitions;
            self.dp.notify_primal_bound(cost);

            if beam_sol.is_optimal {
                self.solution.is_optimal = true;
                self.is_terminated = true;
            } else {
                self.beam_width *= 2;
            }

            if !self.parameters.quiet {
                println!(
                    "New primal bound: {cost}, expanded: {expanded}, generated: {generated}, elapsed time: {time}s.",
                    expanded = self.solution.expanded,
                    generated = self.solution.generated,
                    time = self.timer.get_elapsed_time()
                );
            }

            return (self.stop_timer_and_return(), self.is_terminated);
        }

        if beam_sol.is_infeasible {
            self.solution.is_optimal = self.solution.cost.is_some();
            self.solution.is_infeasible = self.solution.cost.is_none();
            self.solution.best_bound = self.solution.cost;
            self.is_terminated = true;
            return (self.stop_timer_and_return(), true);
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

        if is_max_beam_width_reached {
            if !self.parameters.quiet {
                println!("Max beam width reached.");
            }
            self.is_terminated = true;
            return (self.stop_timer_and_return(), true);
        }

        self.beam_width *= 2;
        (self.stop_timer_and_return(), false)
    }
}
