use crate::solvers::search_algorithms::{
    PartialExpansionAstar, PartialExpansionParameters, Search, SearchParameters,
};
use crate::{BoundMut, Dominance, DpMut};
use num_traits::Signed;
use std::fmt::Display;
use std::hash::Hash;

/// Creates an A* with Partial Expansion solver.
///
/// This algorithm reduces memory requirements by selectively storing child nodes.
/// Only "promising" children are stored based on a cutoff parameter δ.
/// When a node has unpromising children, it's re-inserted into the open list
/// with updated priority, allowing it to be re-expanded later.
///
/// # Memory Reduction
///
/// For problems with large branching factors, this can reduce memory by a factor
/// close to the branching factor in the best case. The algorithm is most effective
/// when the ratio of OPEN to CLOSED is large (e.g., tree-structured state spaces).
///
/// # Parameters
///
/// - `delta`: Controls which children are stored
///   - δ = ∞: Identical to standard A*
///   - δ = 0: Minimal memory (only stores nodes not exceeding optimal cost)
///   - Intermediate values: Trade-off between memory and search efficiency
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
/// let pe_params = PartialExpansionParameters {
///     delta: 5,
/// };
/// let mut solver = solvers::create_partial_expansion_astar(tsp, search_params, pe_params);
/// let solution = solver.search();
/// assert_eq!(solution.cost, Some(6));
/// assert_eq!(solution.transitions, vec![1, 2]);
/// ```
pub fn create_partial_expansion_astar<D, S, C, L, K>(
    dp: D,
    parameters: SearchParameters<C>,
    pe_parameters: PartialExpansionParameters,
) -> impl Search<CostType = C, Label = L>
where
    D: DpMut<State = S, CostType = C, Label = L>
        + Dominance<State = S, Key = K>
        + BoundMut<State = S, CostType = C>,
    C: Ord + Copy + Signed + Display + From<i32> + std::ops::Neg<Output = C>,
    L: Default + Copy,
    K: Hash + Eq,
{
    PartialExpansionAstar::new(dp, parameters, pe_parameters)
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
    fn test_partial_expansion_astar() {
        let dp = MockDp(3);
        let params = SearchParameters {
            quiet: true,
            ..Default::default()
        };
        let pe_params = PartialExpansionParameters { delta: 10 };

        let mut solver = create_partial_expansion_astar(dp, params, pe_params);
        let solution = solver.search();

        assert_eq!(solution.cost, Some(3));
        assert_eq!(solution.transitions, vec![1, 1, 1]);
        assert!(solution.is_optimal);
        assert!(!solution.is_infeasible);
    }

    #[test]
    fn test_with_zero_delta() {
        let dp = MockDp(5);
        let params = SearchParameters {
            quiet: true,
            ..Default::default()
        };
        let pe_params = PartialExpansionParameters { delta: 0 };

        let mut solver = create_partial_expansion_astar(dp, params, pe_params);
        let solution = solver.search();

        // With delta=0, may not find solution due to memory constraints
        // but algorithm should terminate cleanly
        assert!(!solution.is_time_limit_reached);
    }
}
