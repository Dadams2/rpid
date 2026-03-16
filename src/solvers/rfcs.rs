use super::search_algorithms::RfcsParameters;
use crate::solvers::search_algorithms::{self, CostNode, DualBoundNode, RetainedFrontierContourSearch, SearchNode};
use crate::solvers::{Search, SearchParameters};
use crate::{BoundMut, Dominance, DpMut};
use num_traits::Signed;
use std::fmt::Display;
use std::hash::Hash;

/// Creates a Retained-Frontier Contour Search (RFCS) solver with heuristic guidance.
///
/// Search nodes are ordered by f-value (cost + dual bound).  The DP model must implement
/// the `Dominance` and `Bound` traits in addition to `Dp`.
///
/// RFCS maintains a bounded shadow frontier of seeds across iterations, scheduling
/// future work by learned deferred bounds (φ) rather than restarting from the root
/// or globally doubling a beam width.
pub fn create_rfcs<D, S, C, L, K>(
    dp: D,
    mut parameters: SearchParameters<C>,
    rfcs_parameters: RfcsParameters,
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
    let node_constructor =
        |dp: &mut D, state, cost, transition, parent: &DualBoundNode<_, _, _, _>, primal_bound| {
            parent.create_child(dp, state, cost, transition, primal_bound, None)
        };
    let solution_checker =
        |dp: &mut _, node: &DualBoundNode<_, _, _, _>| node.check_solution(dp);
    let beam_search_closure =
        move |dp: &mut _, frontier, beam_params: &_| {
            search_algorithms::beam_search_from_frontier(
                dp,
                frontier,
                node_constructor,
                solution_checker,
                beam_params,
            )
        };

    parameters.update_bounds(&dp);

    RetainedFrontierContourSearch::new(
        dp,
        root_node_constructor,
        node_constructor,
        solution_checker,
        beam_search_closure,
        parameters,
        rfcs_parameters,
    )
}

/// Creates a Retained-Frontier Contour Search (RFCS) solver without heuristic guidance
/// (blind variant).
///
/// Search nodes are ordered by g cost.  Does not require the `Bound` trait — compatible
/// with all models that implement `Dominance`.
pub fn create_blind_rfcs<D, S, C, L, K>(
    dp: D,
    parameters: SearchParameters<C>,
    rfcs_parameters: RfcsParameters,
) -> impl Search<CostType = C, Label = L>
where
    D: DpMut<State = S, CostType = C, Label = L> + Dominance<State = S, Key = K>,
    C: Ord + Copy + Signed + Display,
    L: Default + Copy,
    K: Hash + Eq,
{
    let root_node_constructor = |dp: &mut D, _| {
        Some(CostNode::create_root(
            dp,
            dp.get_target(),
            dp.get_identity_weight(),
        ))
    };
    let node_constructor =
        |dp: &mut _, state, cost, transition, parent: &CostNode<_, _, _, _>, _| {
            Some(parent.create_child(dp, state, cost, transition))
        };
    let solution_checker = |dp: &mut _, node: &CostNode<_, _, _, _>| node.check_solution(dp);
    let beam_search_closure =
        move |dp: &mut _, frontier, beam_params: &_| {
            search_algorithms::beam_search_from_frontier(
                dp,
                frontier,
                node_constructor,
                solution_checker,
                beam_params,
            )
        };

    RetainedFrontierContourSearch::new(
        dp,
        root_node_constructor,
        node_constructor,
        solution_checker,
        beam_search_closure,
        parameters,
        rfcs_parameters,
    )
}
