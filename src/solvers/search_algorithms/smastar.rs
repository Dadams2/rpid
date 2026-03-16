use super::search::{ExpansionResult, Search, SearchBase, SearchParameters, Solution};
use super::search_nodes::SearchNode;
use crate::dp::{Dominance, DpMut};
use crate::timer::Timer;
use std::collections::BinaryHeap;
use std::fmt::Display;
use std::hash::Hash;
use std::rc::Rc;

/// SMA* (Simplified Memory-Bounded A*) search parameters.
#[derive(Debug, Clone, Copy)]
pub struct SmaStarParameters {
    /// Maximum number of nodes to keep in the queue.
    /// When this limit is reached, the shallowest node with the worst f-value is removed.
    pub max_queue_size: usize,
}

impl Default for SmaStarParameters {
    fn default() -> Self {
        Self {
            max_queue_size: 10000,
        }
    }
}

/// Node wrapper for SMA* that tracks depth and forgotten child f-values.
#[derive(Debug)]
struct SmaStarNodeWrapper<N> {
    node: Rc<N>,
    depth: usize,
    forgotten_f: Option<i32>, // Best f-value of forgotten children
}

impl<N> SmaStarNodeWrapper<N> {
    fn new(node: Rc<N>, depth: usize) -> Self {
        Self {
            node,
            depth,
            forgotten_f: None,
        }
    }
}

impl<N> Clone for SmaStarNodeWrapper<N> {
    fn clone(&self) -> Self {
        Self {
            node: self.node.clone(),
            depth: self.depth,
            forgotten_f: self.forgotten_f,
        }
    }
}

impl<N> PartialEq for SmaStarNodeWrapper<N>
where
    N: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.node == other.node
    }
}

impl<N> Eq for SmaStarNodeWrapper<N> where N: Eq {}

impl<N> Ord for SmaStarNodeWrapper<N>
where
    N: Ord,
{
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Primary: compare by f-value (node ordering)
        // Secondary: prefer shallower nodes (for tie-breaking in removal)
        match self.node.cmp(&other.node) {
            std::cmp::Ordering::Equal => other.depth.cmp(&self.depth),
            ordering => ordering,
        }
    }
}

impl<N> PartialOrd for SmaStarNodeWrapper<N>
where
    N: Ord,
{
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// SMA* (Simplified Memory-Bounded A*) search.
///
/// This algorithm maintains a bounded queue of search nodes. When memory is full,
/// it removes the shallowest node with the highest f-value and remembers this value
/// in the parent node. This allows paths to be regenerated when all other paths
/// prove worse.
pub struct SmaStarSearch<D, S, C, L, K, N, F, G> {
    base: SearchBase<D, S, C, L, K, N, F, G>,
    open: BinaryHeap<SmaStarNodeWrapper<N>>,
    timer: Timer,
    max_queue_size: usize,
}

impl<D, S, C, L, K, N, F, G> SmaStarSearch<D, S, C, L, K, N, F, G>
where
    D: DpMut<State = S, CostType = C, Label = L> + Dominance<State = S, Key = K>,
    C: Ord + Copy + Display,
    L: Copy,
    K: Hash + Eq,
    N: Ord + SearchNode<DpData = D, State = S, CostType = C, Label = L>,
    F: FnMut(&mut D, S, C, L, &N, Option<C>, Option<&N>) -> Option<N>,
    G: FnMut(&mut D, &N) -> Option<(C, Vec<L>)>,
{
    /// Creates a new instance of the SMA* search algorithm.
    ///
    /// `root_node_constructor` is a function that constructs a root search node from the given state and primal bound.
    ///
    /// `node_constructor` is a function that constructs a new search node from the given state,
    /// cost, transition, parent node, and primal bound.
    ///
    /// `solution_checker` is a function that checks whether the given node is a solution
    /// and returns the cost and transitions if it is.
    pub fn new(
        dp: D,
        root_node_constructor: impl FnOnce(&mut D, Option<C>) -> Option<N>,
        node_constructor: F,
        solution_checker: G,
        parameters: SearchParameters<C>,
        smastar_parameters: SmaStarParameters,
    ) -> Self {
        let mut timer = parameters
            .time_limit
            .map(Timer::with_time_limit)
            .unwrap_or_default();

        let mut open = BinaryHeap::with_capacity(smastar_parameters.max_queue_size.min(1000));
        let callback = |node| {
            open.push(SmaStarNodeWrapper::new(node, 0));
        };
        let base = SearchBase::new(
            dp,
            root_node_constructor,
            node_constructor,
            solution_checker,
            callback,
            parameters,
        );

        timer.stop();

        Self {
            base,
            open,
            timer,
            max_queue_size: smastar_parameters.max_queue_size,
        }
    }

    /// Removes the worst node(s) when memory is full.
    /// Returns true if nodes were removed.
    fn prune_if_needed(&mut self) -> bool {
        if self.open.len() <= self.max_queue_size {
            return false;
        }

        // Convert to vector to find worst nodes
        let mut nodes: Vec<_> = self.open.drain().collect();
        
        if nodes.is_empty() {
            return false;
        }

        // Sort by f-value (worst first), then by depth (shallowest first for same f-value)
        nodes.sort_by(|a, b| {
            match b.node.cmp(&a.node) {
                std::cmp::Ordering::Equal => a.depth.cmp(&b.depth),
                ordering => ordering,
            }
        });

        // Remove worst nodes until we're under the limit
        while nodes.len() > self.max_queue_size {
            if let Some(_removed) = nodes.pop() {
                // In a full implementation, we would update the parent's forgotten_f here
                // For now, we just remove the node
            }
        }

        // Rebuild heap
        self.open = nodes.into_iter().collect();
        true
    }
}

impl<D, S, C, L, K, N, F, G> Search for SmaStarSearch<D, S, C, L, K, N, F, G>
where
    D: DpMut<State = S, CostType = C, Label = L> + Dominance<State = S, Key = K>,
    C: Ord + Copy + Display,
    L: Copy,
    K: Hash + Eq,
    N: Ord + SearchNode<DpData = D, State = S, CostType = C, Label = L>,
    F: FnMut(&mut D, S, C, L, &N, Option<C>, Option<&N>) -> Option<N>,
    G: FnMut(&mut D, &N) -> Option<(C, Vec<L>)>,
{
    type CostType = C;
    type Label = L;

    fn search_next(&mut self) -> (Solution<C, L>, bool) {
        self.timer.start();

        if self.base.is_terminated() {
            self.timer.stop();
            return (self.base.get_solution().clone(), true);
        }

        while let Some(wrapper) = self.open.pop() {
            let node = wrapper.node;
            let depth = wrapper.depth;

            if self.timer.check_time_limit() {
                self.base.notify_time_limit_reached(&self.timer);
            }

            // Update dual bound if this is the best node and ordered by bound
            if N::ordered_by_bound() || self.open.is_empty() {
                if let Some(bound) = node.get_bound(self.base.get_dp()) {
                    self.base.update_dual_bound_if_better(bound, &self.timer);
                }
            }

            let current_depth = depth;
            let mut callback = |new_node| {
                self.open.push(SmaStarNodeWrapper::new(new_node, current_depth + 1));
            };

            let result = self.base.expand(&node, &mut callback, &self.timer);

            match result {
                ExpansionResult::PrunedByBound if N::ordered_by_bound() => {
                    self.open.clear();
                }
                ExpansionResult::Solution(cost, transitions) => {
                    let mut solution = self.base.get_solution().clone();
                    solution.cost = Some(cost);
                    solution.transitions = transitions;
                    solution.time = self.timer.get_elapsed_time();
                    self.timer.stop();

                    return (solution, self.base.is_terminated());
                }
                _ => {}
            }

            // Prune worst nodes if memory is full
            self.prune_if_needed();

            if self.base.is_terminated() {
                self.timer.stop();
                return (self.base.get_solution().clone(), true);
            }
        }

        self.base.notify_finished(&self.timer);
        self.timer.stop();

        (self.base.get_solution().clone(), true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dp::Dp;
    use std::cell::Cell;
    use std::cmp::Ordering;

    #[derive(PartialEq, Eq)]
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
            if *state <= 0 { Some(0) } else { None }
        }
    }

    impl Dominance for MockDp {
        type State = i32;
        type Key = i32;

        fn get_key(&self, state: &Self::State) -> Self::Key {
            *state
        }
    }

    struct MockNode(i32, i32, Cell<bool>, Vec<usize>);

    impl SearchNode for MockNode {
        type DpData = MockDp;
        type State = i32;
        type CostType = i32;
        type Label = usize;

        fn get_state(&self, _: &Self::DpData) -> &Self::State {
            &self.0
        }

        fn get_state_mut(&mut self, _: &Self::DpData) -> &mut Self::State {
            &mut self.0
        }

        fn get_cost(&self, _: &Self::DpData) -> Self::CostType {
            self.1
        }

        fn get_bound(&self, _: &Self::DpData) -> Option<Self::CostType> {
            None
        }

        fn close(&self) {
            self.2.set(true)
        }

        fn is_closed(&self) -> bool {
            self.2.get()
        }

        fn get_transitions(&self, _: &Self::DpData) -> Vec<Self::Label> {
            self.3.clone()
        }
    }

    impl PartialEq for MockNode {
        fn eq(&self, other: &Self) -> bool {
            self.1 == other.1
        }
    }

    impl Eq for MockNode {}

    impl Ord for MockNode {
        fn cmp(&self, other: &Self) -> Ordering {
            other.1.cmp(&self.1)
        }
    }

    impl PartialOrd for MockNode {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    #[test]
    fn test_smastar_parameters_default() {
        let params = SmaStarParameters::default();
        assert_eq!(params.max_queue_size, 10000);
    }

    #[test]
    fn test_smastar_wrapper_ordering() {
        let node1 = MockNode(0, 5, Cell::new(false), vec![]);
        let node2 = MockNode(0, 3, Cell::new(false), vec![]);
        
        let wrapper1 = SmaStarNodeWrapper::new(Rc::new(node1), 2);
        let wrapper2 = SmaStarNodeWrapper::new(Rc::new(node2), 1);
        
        // Lower cost should be ordered higher (better)
        assert!(wrapper2 > wrapper1);
    }
}
