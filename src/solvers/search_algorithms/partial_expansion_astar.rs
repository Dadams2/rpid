use super::search::{Search, SearchParameters, Solution};
use super::search_nodes::{PartialExpansionNode, SearchNode, StateRegistry};
use crate::dp::{BoundMut, Dominance, DpMut, OptimizationMode};
use crate::timer::Timer;
use std::collections::BinaryHeap;
use std::fmt::Display;
use std::hash::Hash;
use std::rc::Rc;

/// Parameters for A* with Partial Expansion.
#[derive(Debug, Clone, Copy)]
pub struct PartialExpansionParameters {
    /// Cutoff value δ. A child is promising if l(child) <= δ + m(parent).
    /// - δ = ∞: Identical to standard A*    /// - δ = 0: Stores only nodes with l-value not exceeding optimal cost
    pub delta: i32,
}

impl Default for PartialExpansionParameters {
    fn default() -> Self {
        Self {
            delta: 20_000, // Reasonable default - stores slightly unpromising nodes
        }
    }
}

/// A* with Partial Expansion search.
///
/// This algorithm reduces memory requirements by selectively storing child nodes.
/// Only "promising" children (those with l-value <= δ + m(parent)) are stored.
/// When a node has unpromising children, it's put back in OPEN with updated priority (m-value).
///
/// Key features:
/// - Nodes can be re-expanded (unlike standard A*)
/// - Memory usage controlled by δ parameter
/// - Admissible (finds optimal solutions)
/// - Most effective when branching factor is large
///
/// # Important Note on Performance Metrics
///
/// This algorithm may expand **more total nodes** than standard A* due to re-expansion,
/// but uses **less peak memory**. The expansion count includes re-expansions of the same
/// node, so comparing expansion counts with A* is misleading. The real benefit is in
/// memory usage, not in number of expansions.
pub struct PartialExpansionAstar<D, S, C, L, K>
where
    D: DpMut<State = S, CostType = C, Label = L> + Dominance<State = S, Key = K>,
    C: Ord + Copy + Display,
    L: Copy,
    K: Hash + Eq,
{
    dp: D,
    parameters: SearchParameters<C>,
    pe_parameters: PartialExpansionParameters,
    open: BinaryHeap<Rc<PartialExpansionNode<D, S, C, L>>>,
    registry: StateRegistry<K, PartialExpansionNode<D, S, C, L>>,
    primal_bound: Option<C>,
    solution: Solution<C, L>,
    successors: Vec<(S, C, L)>,
    timer: Timer,
}

impl<D, S, C, L, K> PartialExpansionAstar<D, S, C, L, K>
where
    D: DpMut<State = S, CostType = C, Label = L>
        + Dominance<State = S, Key = K>
        + BoundMut<State = S, CostType = C>,
    C: Ord + Copy + Display + From<i32> + std::ops::Neg<Output = C>,
    L: Default + Copy,
    K: Hash + Eq,
{
    /// Creates a new Partial Expansion A* search.
    pub fn new(
        mut dp: D,
        mut parameters: SearchParameters<C>,
        pe_parameters: PartialExpansionParameters,
    ) -> Self {
        parameters.update_bounds(&dp);

        let primal_bound = parameters.primal_bound;
        let mut timer = parameters
            .time_limit
            .map(Timer::with_time_limit)
            .unwrap_or_default();

        let registry = StateRegistry::with_capacity(
            parameters
                .initial_registry_capacity
                .unwrap_or(1000),
        );

        let mut open = BinaryHeap::new();
        let mut solution = Solution::default();

        // Create root node
        let target = dp.get_target();
        let identity = dp.get_identity_weight();
        if let Some(root) = PartialExpansionNode::create_root(
            &mut dp,
            target,
            identity,
            primal_bound,
        ) {
            solution.generated += 1;
            open.push(Rc::new(root));
        } else {
            solution.is_infeasible = true;
        }

        timer.stop();

        Self {
            dp,
            parameters,
            pe_parameters,
            open,
            registry,
            primal_bound,
            solution,
            successors: Vec::new(),
            timer,
        }
    }

    /// Performs partial expansion of a node.
    fn partial_expand(&mut self, node: &Rc<PartialExpansionNode<D, S, C, L>>) -> bool {
        let state = node.get_state(&self.dp);
        let cost = node.get_cost(&self.dp);

        // Check if this is a solution
        if let Some(base_cost) = self.dp.get_base_cost(state) {
            let solution_cost = self.dp.combine_cost_weights(cost, base_cost);

            if self
                .primal_bound
                .is_none_or(|bound| self.dp.is_better_cost(solution_cost, bound))
            {
                self.primal_bound = Some(solution_cost);
                self.solution.cost = Some(solution_cost);
                self.solution.transitions = node.get_transitions(&self.dp);

                if Some(solution_cost) == self.solution.best_bound {
                    self.solution.is_optimal = true;
                }

                self.dp.notify_primal_bound(solution_cost);

                if !self.parameters.quiet {
                    println!(
                        "New primal bound: {}, expanded: {}, generated: {}, elapsed time: {:.6}s",
                        solution_cost,
                        self.solution.expanded,
                        self.solution.generated,
                        self.timer.get_elapsed_time()
                    );
                }

                self.solution.time = self.timer.get_elapsed_time();
                return true;
            }
        }

        // Generate successors
        self.dp.get_successors(state, &mut self.successors);

        let start_index = node.get_expansion_index();
        let parent_m = node.get_m();
        let mut unpromising_l: Option<C> = None;
        let mut any_promising = false;
        let opt_mode = self.dp.get_optimization_mode();
        let delta = C::from(self.pe_parameters.delta);

        // Process successors starting from expansion_index
        for (idx, (successor_state, weight, transition)) in
            self.successors.drain(..).enumerate().skip(start_index)
        {
            let successor_cost = self.dp.combine_cost_weights(cost, weight);
            let successor_l = if let Some(h) = self.dp.get_dual_bound(&successor_state) {
                self.dp.combine_cost_weights(successor_cost, h)
            } else {
                continue; // Infeasible successor
            };

            // Check if promising
            let threshold = self.dp.combine_cost_weights(parent_m, delta);
            let is_promising = match opt_mode {
                OptimizationMode::Minimization => successor_l <= threshold,
                OptimizationMode::Maximization => successor_l >= threshold,
            };

            if is_promising {
                any_promising = true;

                // Create and insert child node
                let child_node = node.create_child(
                    &mut self.dp,
                    successor_state,
                    successor_cost,
                    transition,
                    self.primal_bound,
                    None,
                );

                if let Some(child) = child_node {
                    let result = self.registry.insert_if_not_dominated(&mut self.dp, child);

                    if let Some(inserted) = result.inserted {
                        self.open.push(inserted);
                        self.solution.generated += 1;
                    }
                }
            } else {
                // Unpromising child - track minimum l-value
                unpromising_l = Some(match unpromising_l {
                    None => successor_l,
                    Some(current) if self.dp.is_better_cost(current, successor_l) => current,
                    Some(_) => successor_l,
                });
            }

            // Update expansion index
            node.set_expansion_index(idx + 1);
        }

        // Handle unpromising children
        if let Some(min_unpromising_l) = unpromising_l {
            // Update m-value and put node back in OPEN
            node.set_m(min_unpromising_l);
            node.reset_for_reexpansion();
            self.open.push(node.clone());
        } else if any_promising {
            // All children were promising - node is fully expanded
            node.mark_fully_expanded();
        } else {
            // No successors at all - node is fully expanded
            node.mark_fully_expanded();
        }

        false // Not a solution
    }
}

impl<D, S, C, L, K> Search for PartialExpansionAstar<D, S, C, L, K>
where
    D: DpMut<State = S, CostType = C, Label = L>
        + Dominance<State = S, Key = K>
        + BoundMut<State = S, CostType = C>,
    C: Ord + Copy + Display + From<i32> + std::ops::Neg<Output = C>,
    L: Default + Copy,
    K: Hash + Eq,
{
    type CostType = C;
    type Label = L;

    fn search_next(&mut self) -> (Solution<C, L>, bool) {
        self.timer.start();

        if self.solution.is_infeasible
            || self.solution.is_optimal
            || self.solution.is_time_limit_reached
            || self.solution.is_expansion_limit_reached
        {
            self.timer.stop();
            return (self.solution.clone(), true);
        }

        while let Some(node) = self.open.pop() {
            // Check time limit
            if self.timer.check_time_limit() {
                self.solution.is_time_limit_reached = true;
                self.solution.time = self.timer.get_elapsed_time();
                self.timer.stop();
                return (self.solution.clone(), true);
            }

            // Check expansion limit
            if let Some(limit) = self.parameters.expansion_limit {
                if self.solution.expanded >= limit {
                    self.solution.is_expansion_limit_reached = true;
                    self.solution.time = self.timer.get_elapsed_time();
                    self.timer.stop();
                    return (self.solution.clone(), true);
                }
            }

            // Skip if already fully expanded and closed
            if node.is_closed() {
                continue;
            }

            // Update dual bound
            if let Some(bound) = node.get_bound(&self.dp) {
                if self.solution.best_bound.is_none_or(|b| self.dp.is_better_cost(bound, b)) {
                    self.solution.best_bound = Some(bound);

                    if !self.parameters.quiet {
                        println!(
                            "New dual bound: {}, expanded: {}, generated: {}, elapsed time: {:.6}s",
                            bound,
                            self.solution.expanded,
                            self.solution.generated,
                            self.timer.get_elapsed_time()
                        );
                    }

                    if Some(bound) == self.solution.cost {
                        self.solution.is_optimal = true;
                        self.solution.time = self.timer.get_elapsed_time();
                        self.timer.stop();
                        return (self.solution.clone(), true);
                    }
                }
            }

            // Expand (or partially expand) the node
            self.solution.expanded += 1;
            let found_solution = self.partial_expand(&node);

            if found_solution && self.solution.is_optimal {
                self.timer.stop();
                return (self.solution.clone(), true);
            }
        }

        // No more nodes to expand
        if self.solution.cost.is_none() {
            self.solution.is_infeasible = true;
        } else {
            self.solution.is_optimal = true;
        }

        self.solution.time = self.timer.get_elapsed_time();
        self.timer.stop();
        (self.solution.clone(), true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dp::{Bound, Dp};

    #[derive(Clone)]
    struct MockDp(i32);

    impl Dp for MockDp {
        type State = i32;
        type CostType = i32;
        type Label = usize;

        fn get_target(&self) -> Self::State {
            self.0
        }

        fn get_successors(
            &self,
            state: &Self::State,
        ) -> impl IntoIterator<Item = (Self::State, Self::CostType, Self::Label)> {
            if *state > 0 {
                vec![(*state - 1, 1, 1)]
            } else {
                vec![]
            }
        }

        fn get_base_cost(&self, state: &Self::State) -> Option<Self::CostType> {
            if *state <= 0 {
                Some(0)
            } else {
                None
            }
        }
    }

    impl Dominance for MockDp {
        type State = i32;
        type Key = i32;

        fn get_key(&self, state: &Self::State) -> Self::Key {
            *state
        }
    }

    impl Bound for MockDp {
        type State = i32;
        type CostType = i32;

        fn get_dual_bound(&self, state: &Self::State) -> Option<Self::CostType> {
            Some(*state)
        }
    }

    #[test]
    fn test_partial_expansion_astar_basic() {
        let dp = MockDp(3);
        let params = SearchParameters {
            quiet: true,
            ..Default::default()
        };
        let pe_params = PartialExpansionParameters::default();

        let mut solver = PartialExpansionAstar::new(dp, params, pe_params);
        let solution = solver.search();

        assert_eq!(solution.cost, Some(3));
        assert_eq!(solution.transitions, vec![1, 1, 1]);
        assert!(solution.is_optimal);
        assert!(!solution.is_infeasible);
    }
}
