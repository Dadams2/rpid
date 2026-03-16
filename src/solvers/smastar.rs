use crate::solvers::search_algorithms::{Search, SearchParameters, SmaStarSearch, SmaStarParameters, DualBoundNode, SearchNode};
use crate::{BoundMut, Dominance, DpMut};
use num_traits::Signed;
use std::fmt::Display;
use std::hash::Hash;

/// Creates a Simplified Memory-Bounded A* (SMA*) solver.
///
/// SMA* is a memory-bounded variant of A* that maintains a fixed-size queue of search nodes.
/// When memory is full, it removes the shallowest node with the highest f-value and remembers
/// its f-cost in the parent. This allows the algorithm to regenerate paths when necessary.
///
/// # Properties
///
/// - Works with a heuristic (dual bound), just like A*
/// - Complete if memory is sufficient to store the shallowest solution
/// - Optimal if memory is sufficient to store the shallowest optimal solution
/// - Returns the best solution that fits in memory when optimal solution doesn't fit
/// - Avoids repeated states as long as memory allows
///
/// The DP model must implement the `Dominance` and `Bound` traits.
///
/// # Examples
///
/// ```
/// use rpid::prelude::*;
/// use rpid::solvers;
/// use fixedbitset::FixedBitSet;
///
/// struct Tsp {
///     c: Vec<Vec<i32>>,
/// }
///
/// struct TspState {
///     unvisited: FixedBitSet,
///     current: usize,
/// }
///
/// impl Dp for Tsp {
///     type State = TspState;
///     type CostType = i32;
///     type Label = usize;
///
///     fn get_target(&self) -> Self::State {
///         let mut unvisited = FixedBitSet::with_capacity(self.c.len());
///         unvisited.insert_range(1..);
///
///         TspState {
///             unvisited,
///             current: 0,
///        }
///     }
///
///     fn get_successors(
///         &self,
///         state: &Self::State,
///     ) -> impl IntoIterator<Item = (Self::State, Self::CostType, Self::Label)> {
///         state.unvisited.ones().map(|next| {
///             let mut unvisited = state.unvisited.clone();
///             unvisited.remove(next);
///
///             let successor = TspState {
///                 unvisited,
///                 current: next,
///             };
///             let weight = self.c[state.current][next];
///             
///             (successor, weight, next)
///         })
///     }
///
///     fn get_base_cost(&self, state: &TspState) -> Option<Self::CostType> {
///         if state.unvisited.is_clear() {
///             Some(self.c[state.current][0])
///         } else {
///             None
///         }
///     }
/// }
///
/// impl Dominance for Tsp {
///     type State = TspState;
///     type Key = (FixedBitSet, usize);
///
///     fn get_key(&self, state: &Self::State) -> Self::Key {
///         (state.unvisited.clone(), state.current)
///     }
/// }
///
/// impl Bound for Tsp {
///     type State = TspState;
///     type CostType = i32;
///
///     fn get_dual_bound(&self, state: &Self::State) -> Option<Self::CostType> {
///         Some(0)
///     }
/// }
///
/// let tsp = Tsp { c: vec![vec![0, 1, 2], vec![1, 0, 3], vec![2, 3, 0]] };
/// let search_params = SearchParameters {
///     quiet: true,
///     ..Default::default()
/// };
/// let smastar_params = SmaStarParameters {
///     max_queue_size: 1000,
/// };
/// let mut solver = solvers::create_smastar(tsp, search_params, smastar_params);
/// let solution = solver.search();
/// assert_eq!(solution.cost, Some(6));
/// assert_eq!(solution.transitions, vec![1, 2]);
/// ```
pub fn create_smastar<D, S, C, L, K>(
    dp: D,
    mut parameters: SearchParameters<C>,
    smastar_parameters: SmaStarParameters,
) -> impl Search<CostType = C, Label = L>
where
    D: DpMut<State = S, CostType = C, Label = L>
        + Dominance<State = S, Key = K>
        + BoundMut<State = S, CostType = C>,
    C: Ord + Copy + Signed + Display,
    L: Default + Copy,
    K: Hash + Eq,
{
    let root_node_constructor = |dp: &mut D, bound| {
        DualBoundNode::create_root(dp, dp.get_target(), dp.get_identity_weight(), bound)
    };
    let node_constructor = |dp: &mut _,
                            state,
                            cost,
                            transition,
                            parent: &DualBoundNode<_, _, _, _>,
                            primal_bound,
                            other: Option<&_>| {
        parent.create_child(dp, state, cost, transition, primal_bound, other)
    };
    let solution_checker = |dp: &mut _, node: &DualBoundNode<_, _, _, _>| node.check_solution(dp);
    parameters.update_bounds(&dp);

    SmaStarSearch::new(
        dp,
        root_node_constructor,
        node_constructor,
        solution_checker,
        parameters,
        smastar_parameters,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dp::{Bound, Dp};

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

    impl Bound for MockDp {
        type State = i32;
        type CostType = i32;

        fn get_dual_bound(&self, state: &Self::State) -> Option<Self::CostType> {
            Some(*state)
        }
    }

    #[test]
    fn test_smastar_basic() {
        let dp = MockDp(3);
        let parameters = SearchParameters {
            quiet: true,
            ..Default::default()
        };
        let smastar_params = SmaStarParameters {
            max_queue_size: 10,
        };
        let mut solver = create_smastar(dp, parameters, smastar_params);
        let solution = solver.search();
        assert_eq!(solution.cost, Some(3));
        assert_eq!(solution.transitions, vec![1, 1, 1]);
        assert!(solution.is_optimal);
        assert!(!solution.is_infeasible);
    }

    #[test]
    fn test_smastar_with_memory_limit() {
        let dp = MockDp(5);
        let parameters = SearchParameters {
            quiet: true,
            ..Default::default()
        };
        let smastar_params = SmaStarParameters {
            max_queue_size: 3,
        };
        let mut solver = create_smastar(dp, parameters, smastar_params);
        let solution = solver.search();
        assert_eq!(solution.cost, Some(5));
        assert!(solution.is_optimal);
    }
}
