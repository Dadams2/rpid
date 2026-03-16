use super::search_algorithms::AStarCabsParameters;
use crate::solvers::search_algorithms::{self, AStarCabs, CostNode, DualBoundNode, SearchNode};
use crate::solvers::{Search, SearchParameters};
use crate::{BoundMut, Dominance, DpMut};
use num_traits::Signed;
use std::fmt::Display;
use std::hash::Hash;

/// Creates an A*+CABS solver with heuristic guidance.
///
/// First runs A* (ordered by f = g + h) for `astar_cabs_parameters.astar_expansion_limit`
/// expansions to build a high-quality frontier, then switches to CABS-style doubling beam
/// search starting from that frontier. Unlike plain CABS which restarts from the root on
/// every beam-width doubling, A*+CABS never re-explores the A*-phase prefix.
///
/// Search nodes are ordered by f-value (cost + dual bound). The DP model must implement
/// the `Dominance` and `Bound` traits in addition to `Dp`.
pub fn create_astar_cabs<D, S, C, L, K>(
    dp: D,
    mut parameters: SearchParameters<C>,
    astar_cabs_parameters: AStarCabsParameters,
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

    AStarCabs::new(
        dp,
        root_node_constructor,
        node_constructor,
        solution_checker,
        beam_search_closure,
        parameters,
        astar_cabs_parameters,
    )
}

/// Creates an A*+CABS solver without heuristic guidance (blind variant).
///
/// First runs Dijkstra (ordered by g cost) for `astar_cabs_parameters.astar_expansion_limit`
/// expansions to build a frontier, then switches to CABS-style doubling beam search from
/// that frontier. Does not require the `Bound` trait — compatible with all models that
/// implement `Dominance`.
pub fn create_blind_astar_cabs<D, S, C, L, K>(
    dp: D,
    parameters: SearchParameters<C>,
    astar_cabs_parameters: AStarCabsParameters,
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

    AStarCabs::new(
        dp,
        root_node_constructor,
        node_constructor,
        solution_checker,
        beam_search_closure,
        parameters,
        astar_cabs_parameters,
    )
}
