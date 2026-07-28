use super::beam_search::Beam;
use super::search::{Search, SearchParameters, Solution};
use super::search_nodes::{SearchNode, StateRegistry};
use crate::dp::{Dominance, DpMut};
use crate::timer::Timer;
use std::cmp::Ordering;
use std::env;
use std::ffi::OsStr;
use std::fmt::Display;
use std::hash::Hash;
use std::mem;
use std::rc::Rc;

const RFCS_TRACE_ENV: &str = "DIDP_RFCS_TRACE";

fn rfcs_trace_flag_is_enabled(value: Option<&OsStr>) -> bool {
    value
        .and_then(OsStr::to_str)
        .map(str::trim)
        .is_some_and(|value| {
            !value.is_empty()
                && value != "0"
                && !value.eq_ignore_ascii_case("false")
                && !value.eq_ignore_ascii_case("off")
        })
}

/// Parameters for Retained-Frontier Contour Search (RFCS).
pub struct RfcsParameters {
    /// Maximum number of retained seed nodes in the shadow frontier.
    pub max_seed_pool_size: usize,
    /// Initial beam width used when a deferred seed is first refined.
    pub initial_beam_width: usize,
    /// Maximum beam width for any single local search episode.
    pub max_beam_width: Option<usize>,
    /// Whether to keep all layers in memory during local beam-search episodes.
    pub keep_all_layers: bool,
    /// Multiplier for the retained deferred frontier budget per episode.
    pub deferred_promotion_factor: usize,
    /// Minimum number of deferred nodes to keep after the root episode.
    pub root_promotion_floor: usize,
    /// Beam width growth factor for newly promoted retained seeds.
    pub promoted_beam_multiplier: usize,
}

impl Default for RfcsParameters {
    fn default() -> Self {
        Self {
            max_seed_pool_size: 100_000,
            initial_beam_width: 1,
            max_beam_width: None,
            keep_all_layers: false,
            deferred_promotion_factor: 4,
            root_promotion_floor: 4,
            promoted_beam_multiplier: 2,
        }
    }
}

#[derive(Clone)]
struct Seed<N, C> {
    id: usize,
    root_seed_id: usize,
    node: Rc<N>,
    phi: Option<C>,
    beam_width: usize,
    age: usize,
    depth: usize,
}

struct PromotedSeedTrace<C> {
    id: usize,
    root_seed_id: usize,
    bound: Option<C>,
    depth: usize,
    beam_width: usize,
}

struct EpisodeResult<C, L, N> {
    solution: Solution<C, L>,
    deferred: Vec<Rc<N>>,
}

#[derive(Default)]
struct NormalizeStats {
    before: usize,
    after_primal_prune: usize,
    after_first_registry: usize,
    after_capacity: usize,
    after_final_registry: usize,
}

impl NormalizeStats {
    fn removed(&self) -> usize {
        self.before.saturating_sub(self.after_final_registry)
    }
}

struct EpisodeTraceSummary<C> {
    episode_index: usize,
    selected_seed_id: usize,
    selected_root_seed_id: usize,
    selected_seed_bound: Option<C>,
    selected_seed_depth: usize,
    selected_seed_age: usize,
    selected_seed_beam_width: usize,
    pool_before_pre_normalize: usize,
    pool_after_pre_normalize: usize,
    deferred_produced: usize,
    deferred_promoted: usize,
    pool_after_promotion: usize,
    pool_after_post_normalize: Option<usize>,
    expanded: usize,
    generated: usize,
    primal_improved: bool,
    dual_improved: bool,
    solution_cost: Option<C>,
    best_bound: Option<C>,
    incumbent_root_seed_id: Option<usize>,
    terminated: bool,
    termination_reason: &'static str,
}

/// Retained-Frontier Contour Search (RFCS).
///
/// Each episode refines one selected seed using bounded beam search, collects the
/// descendants deferred by the beam cutoff, and promotes those descendants into a
/// retained frontier for future episodes.
pub struct RetainedFrontierContourSearch<D, S, C, L, K, N, F, G> {
    dp: D,
    node_constructor: F,
    solution_checker: G,
    seed_pool: Vec<Seed<N, C>>,
    seed_registry: StateRegistry<K, N>,
    primal_bound: Option<C>,
    solution: Solution<C, L>,
    is_terminated: bool,
    timer: Timer,
    successors: Vec<(S, C, L)>,
    parameters: SearchParameters<C>,
    rfcs_parameters: RfcsParameters,
    trace_enabled: bool,
    next_episode_index: usize,
    next_seed_id: usize,
}

impl<D, S, C, L, K, N, F, G> RetainedFrontierContourSearch<D, S, C, L, K, N, F, G>
where
    D: DpMut<State = S, CostType = C, Label = L> + Dominance<State = S, Key = K>,
    C: Ord + Copy + Display,
    L: Clone,
    K: Hash + Eq,
    N: Ord + SearchNode<DpData = D, State = S, CostType = C, Label = L>,
    F: FnMut(&mut D, S, C, L, &N, Option<C>) -> Option<N>,
    G: FnMut(&mut D, &N) -> Option<(C, Vec<L>)>,
{
    pub fn new(
        mut dp: D,
        root_node_constructor: impl FnOnce(&mut D, Option<C>) -> Option<N>,
        node_constructor: F,
        solution_checker: G,
        parameters: SearchParameters<C>,
        rfcs_parameters: RfcsParameters,
    ) -> Self {
        let mut timer = parameters
            .time_limit
            .map(Timer::with_time_limit)
            .unwrap_or_default();
        let mut solution = Solution {
            best_bound: parameters.dual_bound,
            ..Default::default()
        };
        let mut seed_registry = parameters
            .initial_registry_capacity
            .map(StateRegistry::with_capacity)
            .unwrap_or_default();
        let mut seed_pool = Vec::new();

        if let Some(root) = root_node_constructor(&mut dp, parameters.primal_bound) {
            let result = seed_registry.insert_if_not_dominated(&mut dp, root);

            if let Some(inserted) = result.inserted {
                let phi = inserted
                    .get_bound(&dp)
                    .or_else(|| Some(inserted.get_cost(&dp)));
                let depth = inserted.get_transitions(&dp).len();

                seed_pool.push(Seed {
                    id: 0,
                    root_seed_id: 0,
                    node: inserted,
                    phi,
                    beam_width: rfcs_parameters.initial_beam_width,
                    age: 0,
                    depth,
                });
                solution.generated += 1;
            }
        }

        timer.stop();

        Self {
            dp,
            node_constructor,
            solution_checker,
            seed_pool,
            seed_registry,
            primal_bound: parameters.primal_bound,
            solution,
            is_terminated: false,
            timer,
            successors: Vec::new(),
            parameters,
            rfcs_parameters,
            trace_enabled: rfcs_trace_flag_is_enabled(env::var_os(RFCS_TRACE_ENV).as_deref()),
            next_episode_index: 0,
            next_seed_id: 1,
        }
    }

    fn format_optional_cost(value: Option<C>) -> String {
        value
            .map(|value| value.to_string())
            .unwrap_or_else(|| "none".to_string())
    }

    fn trace_message(&self, message: String) {
        if self.trace_enabled {
            eprintln!("[rfcs-trace] {message}");
        }
    }

    fn trace_normalization(&self, stage: &str, stats: &NormalizeStats) {
        self.trace_message(format!(
            "normalize stage={stage} before={} after_primal_prune={} after_first_registry={} after_capacity={} after_final_registry={} removed={}",
            stats.before,
            stats.after_primal_prune,
            stats.after_first_registry,
            stats.after_capacity,
            stats.after_final_registry,
            stats.removed(),
        ));
    }

    fn trace_episode_summary(&self, summary: &EpisodeTraceSummary<C>) {
        self.trace_message(format!(
            "episode={} selected_seed={} selected_root_seed={} selected_bound={} selected_depth={} selected_age={} beam_width={} pool_before_pre_normalize={} pool_after_pre_normalize={} deferred_produced={} deferred_promoted={} deferred_dropped={} pool_after_promotion={} pool_after_post_normalize={} expanded={} generated={} primal_improved={} dual_improved={} solution_cost={} best_bound={} incumbent_root_seed={} terminated={} reason={}",
            summary.episode_index,
            summary.selected_seed_id,
            summary.selected_root_seed_id,
            Self::format_optional_cost(summary.selected_seed_bound),
            summary.selected_seed_depth,
            summary.selected_seed_age,
            summary.selected_seed_beam_width,
            summary.pool_before_pre_normalize,
            summary.pool_after_pre_normalize,
            summary.deferred_produced,
            summary.deferred_promoted,
            summary
                .deferred_produced
                .saturating_sub(summary.deferred_promoted),
            summary.pool_after_promotion,
            summary
                .pool_after_post_normalize
                .map(|value| value.to_string())
                .unwrap_or_else(|| "none".to_string()),
            summary.expanded,
            summary.generated,
            summary.primal_improved,
            summary.dual_improved,
            Self::format_optional_cost(summary.solution_cost),
            Self::format_optional_cost(summary.best_bound),
            summary
                .incumbent_root_seed_id
                .map(|value| value.to_string())
                .unwrap_or_else(|| "none".to_string()),
            summary.terminated,
            summary.termination_reason,
        ));
    }

    fn trace_root_promotions(&self, episode_index: usize, promoted: &[PromotedSeedTrace<C>]) {
        if !self.trace_enabled || promoted.is_empty() {
            return;
        }

        let preview = promoted
            .iter()
            .take(16)
            .map(|seed| {
                format!(
                    "{}:{}:{}:{}:{}",
                    seed.id,
                    seed.root_seed_id,
                    Self::format_optional_cost(seed.bound),
                    seed.depth,
                    seed.beam_width,
                )
            })
            .collect::<Vec<_>>()
            .join(",");

        self.trace_message(format!(
            "root-frontier episode={} promoted_count={} promoted_preview=[{}]",
            episode_index,
            promoted.len(),
            preview,
        ));
    }

    fn effective_bound_of(&self, seed: &Seed<N, C>) -> Option<C> {
        seed.phi
            .or_else(|| seed.node.get_bound(&self.dp))
            .or_else(|| Some(seed.node.get_cost(&self.dp)))
    }

    fn is_better_seed(&self, lhs: &Seed<N, C>, rhs: &Seed<N, C>) -> bool {
        match (self.effective_bound_of(lhs), self.effective_bound_of(rhs)) {
            (Some(a), Some(b)) if self.dp.is_better_cost(a, b) => true,
            (Some(a), Some(b)) if self.dp.is_better_cost(b, a) => false,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            _ if lhs.beam_width != rhs.beam_width => lhs.beam_width > rhs.beam_width,
            _ if lhs.age != rhs.age => lhs.age > rhs.age,
            _ => lhs.depth > rhs.depth,
        }
    }

    fn is_worse_seed(&self, lhs: &Seed<N, C>, rhs: &Seed<N, C>) -> bool {
        self.is_better_seed(rhs, lhs)
    }

    fn pick_best_seed_index(&self) -> Option<usize> {
        let mut best = None;

        for (index, seed) in self.seed_pool.iter().enumerate() {
            if best.is_none_or(|other| self.is_better_seed(seed, &self.seed_pool[other])) {
                best = Some(index);
            }
        }

        best
    }

    fn update_bound_with(dp: &D, best: &mut Option<C>, candidate: Option<C>) {
        if let Some(candidate) = candidate {
            if best.is_none_or(|current| dp.is_better_cost(candidate, current)) {
                *best = Some(candidate);
            }
        }
    }

    fn update_dual_bound_if_better(&mut self, dual_bound: C) -> bool {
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

            true
        } else {
            false
        }
    }

    fn stop_timer_and_return(&mut self) -> Solution<C, L> {
        self.solution.time = self.timer.get_elapsed_time();
        self.timer.stop();
        self.solution.clone()
    }

    fn prune_seed_pool_by_primal_bound(&mut self) {
        let dp = &self.dp;
        let primal_bound = self.primal_bound;

        self.seed_pool.retain(|seed| {
            let bound = seed
                .phi
                .or_else(|| seed.node.get_bound(dp))
                .or_else(|| Some(seed.node.get_cost(dp)));

            match (bound, primal_bound) {
                (Some(bound), Some(primal_bound)) => dp.is_better_cost(bound, primal_bound),
                _ => true,
            }
        });
    }

    fn enforce_pool_capacity(&mut self) {
        while self.seed_pool.len() > self.rfcs_parameters.max_seed_pool_size {
            let mut worst_idx = 0;

            for index in 1..self.seed_pool.len() {
                if self.is_worse_seed(&self.seed_pool[index], &self.seed_pool[worst_idx]) {
                    worst_idx = index;
                }
            }

            self.seed_pool.swap_remove(worst_idx);
        }
    }

    fn rebuild_seed_registry(&mut self) {
        let capacity = self
            .parameters
            .initial_registry_capacity
            .unwrap_or(self.seed_pool.len().max(1));
        let mut registry = StateRegistry::with_capacity(capacity);
        let mut new_pool = Vec::with_capacity(self.seed_pool.len());

        for mut seed in mem::take(&mut self.seed_pool) {
            let result = registry.insert_rc_if_not_dominated(&mut self.dp, seed.node.clone());

            for dominated in result.dominated {
                if let Some(position) = new_pool
                    .iter()
                    .position(|other: &Seed<N, C>| Rc::ptr_eq(&other.node, &dominated))
                {
                    new_pool.swap_remove(position);
                }
            }

            if let Some(inserted) = result.inserted {
                seed.node = inserted;
                new_pool.push(seed);
            }
        }

        self.seed_pool = new_pool;
        self.seed_registry = registry;
    }

    fn normalize_seed_pool(&mut self) -> NormalizeStats {
        let mut stats = NormalizeStats {
            before: self.seed_pool.len(),
            ..Default::default()
        };

        self.prune_seed_pool_by_primal_bound();
        stats.after_primal_prune = self.seed_pool.len();
        self.rebuild_seed_registry();
        stats.after_first_registry = self.seed_pool.len();
        self.enforce_pool_capacity();
        stats.after_capacity = self.seed_pool.len();
        self.rebuild_seed_registry();
        stats.after_final_registry = self.seed_pool.len();

        stats
    }

    fn compare_nodes(&self, lhs: &Rc<N>, rhs: &Rc<N>) -> Ordering {
        let lhs_bound = lhs
            .get_bound(&self.dp)
            .or_else(|| Some(lhs.get_cost(&self.dp)));
        let rhs_bound = rhs
            .get_bound(&self.dp)
            .or_else(|| Some(rhs.get_cost(&self.dp)));

        match (lhs_bound, rhs_bound) {
            (Some(a), Some(b)) if self.dp.is_better_cost(a, b) => Ordering::Less,
            (Some(a), Some(b)) if self.dp.is_better_cost(b, a) => Ordering::Greater,
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            _ => rhs
                .get_transitions(&self.dp)
                .len()
                .cmp(&lhs.get_transitions(&self.dp).len()),
        }
    }

    fn prioritize_deferred(&self, deferred: &mut Vec<Rc<N>>, beam_width: usize, depth: usize) {
        let minimum_promotions = if depth == 0 {
            self.rfcs_parameters.root_promotion_floor.max(4)
        } else {
            4
        };
        let promotion_limit = beam_width
            .saturating_mul(beam_width)
            .saturating_mul(self.rfcs_parameters.deferred_promotion_factor)
            .max(minimum_promotions);

        deferred.sort_by(|lhs, rhs| self.compare_nodes(lhs, rhs));
        deferred.truncate(promotion_limit.min(self.rfcs_parameters.max_seed_pool_size));
    }

    fn promote_deferred_seed(
        &mut self,
        node: Rc<N>,
        parent_beam_width: usize,
        parent_root_seed_id: usize,
        parent_depth: usize,
    ) -> PromotedSeedTrace<C> {
        let phi = node
            .get_bound(&self.dp)
            .or_else(|| Some(node.get_cost(&self.dp)));
        let depth = node.get_transitions(&self.dp).len();
        let id = self.next_seed_id;
        self.next_seed_id += 1;
        let root_seed_id = if parent_depth == 0 {
            id
        } else {
            parent_root_seed_id
        };
        let beam_width = parent_beam_width
            .saturating_mul(self.rfcs_parameters.promoted_beam_multiplier.max(1))
            .max(self.rfcs_parameters.initial_beam_width);

        self.seed_pool.push(Seed {
            id,
            root_seed_id,
            node,
            phi,
            beam_width,
            age: 0,
            depth,
        });

        PromotedSeedTrace {
            id,
            root_seed_id,
            bound: phi,
            depth,
            beam_width,
        }
    }

    fn run_episode(&mut self, seed: &Seed<N, C>, beam_width: usize) -> EpisodeResult<C, L, N> {
        seed.node.reopen();

        let mut solution = Solution {
            best_bound: self.solution.best_bound,
            generated: 1,
            ..Default::default()
        };
        let quiet = self.parameters.quiet;
        let expansion_limit = self
            .parameters
            .expansion_limit
            .map(|limit| limit.saturating_sub(self.solution.expanded));
        let keep_all_layers = self.rfcs_parameters.keep_all_layers;

        let mut current_beam = Beam::new(beam_width);
        let mut next_beam = Beam::new(beam_width);
        current_beam.push_unchecked(seed.node.clone());

        let mut registry = self
            .parameters
            .initial_registry_capacity
            .map(StateRegistry::with_capacity)
            .unwrap_or(StateRegistry::with_capacity(beam_width.max(1)));

        let mut primal_bound = self.primal_bound;
        let mut deferred = Vec::new();
        let mut removed_dual_bound = None;
        let mut is_pruned = false;
        let mut layer_index = 0;

        while !current_beam.is_empty() {
            let mut layer_dual_bound = removed_dual_bound;

            for node in current_beam.drain() {
                if self.timer.check_time_limit() {
                    if !quiet {
                        println!("Time limit reached.");
                    }

                    solution.is_time_limit_reached = true;
                    solution.time = self.timer.get_elapsed_time();

                    return EpisodeResult { solution, deferred };
                }

                if let (Some(dual_bound), Some(primal_bound)) =
                    (node.get_bound(&self.dp), primal_bound)
                {
                    if !self.dp.is_better_cost(dual_bound, primal_bound) {
                        continue;
                    }
                }

                if let Some((solution_cost, transitions)) =
                    (self.solution_checker)(&mut self.dp, &node)
                {
                    if primal_bound.is_none_or(|bound| self.dp.is_better_cost(solution_cost, bound))
                    {
                        primal_bound = Some(solution_cost);
                        solution.cost = Some(solution_cost);
                        solution.transitions = transitions;

                        self.dp.notify_primal_bound(solution_cost);

                        if !quiet {
                            println!(
                                "New primal bound: {solution_cost}, expanded: {expanded}, generated: {generated}, elapsed time: {time}s.",
                                expanded = solution.expanded,
                                generated = solution.generated,
                                time = self.timer.get_elapsed_time()
                            );
                        }
                    }

                    continue;
                }

                let state = node.get_state(&self.dp);
                let cost = node.get_cost(&self.dp);
                self.dp.get_successors(state, &mut self.successors);

                for (successor_state, weight, transition) in self.successors.drain(..) {
                    let successor_cost = self.dp.combine_cost_weights(cost, weight);

                    if let Some(successor_node) = (self.node_constructor)(
                        &mut self.dp,
                        successor_state,
                        successor_cost,
                        transition,
                        &node,
                        primal_bound,
                    ) {
                        let successor_bound = successor_node
                            .get_bound(&self.dp)
                            .or_else(|| Some(successor_node.get_cost(&self.dp)));
                        let result = next_beam.insert(&mut self.dp, successor_node, &mut registry);

                        if !is_pruned && (result.deferred.is_some() || result.removed.is_some()) {
                            is_pruned = true;
                        }

                        Self::update_bound_with(&self.dp, &mut layer_dual_bound, successor_bound);

                        if let Some(deferred_node) = result.deferred {
                            Self::update_bound_with(
                                &self.dp,
                                &mut removed_dual_bound,
                                successor_bound,
                            );
                            deferred.push(deferred_node);
                        }

                        if let Some(removed) = result.removed {
                            let removed_bound = removed
                                .get_bound(&self.dp)
                                .or_else(|| Some(removed.get_cost(&self.dp)));
                            Self::update_bound_with(
                                &self.dp,
                                &mut removed_dual_bound,
                                removed_bound,
                            );
                            deferred.push(removed);
                        }

                        if result.is_newly_registered {
                            solution.generated += 1;
                        }
                    }
                }

                solution.expanded += 1;

                if expansion_limit.is_some_and(|limit| solution.expanded >= limit) {
                    if !quiet {
                        println!("Expansion limit reached.");
                    }

                    solution.is_expansion_limit_reached = true;
                    solution.time = self.timer.get_elapsed_time();

                    return EpisodeResult { solution, deferred };
                }
            }

            if !quiet {
                println!(
                    "RFCS layer: {layer_index}, expanded: {expanded}, generated: {generated}, elapsed time: {time}s",
                    expanded = solution.expanded,
                    generated = solution.generated,
                    time = self.timer.get_elapsed_time()
                );
            }

            if let Some(bound) = layer_dual_bound {
                if primal_bound.is_some_and(|primal_bound| self.dp.is_better_cost(primal_bound, bound))
                {
                    solution.best_bound = primal_bound;
                    solution.is_optimal = solution.cost.is_some() && deferred.is_empty();
                    solution.is_infeasible = solution.cost.is_none() && deferred.is_empty();
                    solution.time = self.timer.get_elapsed_time();

                    return EpisodeResult { solution, deferred };
                }

                if solution
                    .best_bound
                    .is_none_or(|best_bound| self.dp.is_better_cost(best_bound, bound))
                {
                    solution.best_bound = Some(bound);

                    if !quiet {
                        println!("New dual bound: {bound}");
                    }
                }
            }

            if solution.cost.is_some() {
                if solution.cost == solution.best_bound || (!is_pruned && next_beam.is_empty()) {
                    solution.is_optimal = deferred.is_empty();

                    if solution.is_optimal {
                        solution.best_bound = solution.cost;
                    }
                }

                solution.time = self.timer.get_elapsed_time();

                return EpisodeResult { solution, deferred };
            }

            mem::swap(&mut current_beam, &mut next_beam);

            if !keep_all_layers {
                registry.clear();
            }

            layer_index += 1;
        }

        if !is_pruned {
            solution.is_infeasible = true;
            solution.best_bound = None;
        } else {
            solution.best_bound = removed_dual_bound;
        }

        solution.time = self.timer.get_elapsed_time();

        EpisodeResult { solution, deferred }
    }
}

impl<D, S, C, L, K, N, F, G> Search for RetainedFrontierContourSearch<D, S, C, L, K, N, F, G>
where
    D: DpMut<State = S, CostType = C, Label = L> + Dominance<State = S, Key = K>,
    C: Ord + Copy + Display,
    L: Clone,
    K: Hash + Eq,
    N: Ord + SearchNode<DpData = D, State = S, CostType = C, Label = L>,
    F: FnMut(&mut D, S, C, L, &N, Option<C>) -> Option<N>,
    G: FnMut(&mut D, &N) -> Option<(C, Vec<L>)>,
{
    type CostType = C;
    type Label = L;

    fn search_next(&mut self) -> (Solution<C, L>, bool) {
        self.timer.start();

        if self.is_terminated {
            return (self.stop_timer_and_return(), true);
        }

        let pool_before_pre_normalize = self.seed_pool.len();
        let pre_normalize_stats = self.normalize_seed_pool();
        self.trace_normalization("pre", &pre_normalize_stats);
        let pool_after_pre_normalize = self.seed_pool.len();

        let seed_idx = match self.pick_best_seed_index() {
            Some(index) => index,
            None => {
                self.solution.is_infeasible = self.solution.cost.is_none();
                self.solution.is_optimal = matches!(
                    (self.solution.cost, self.solution.best_bound),
                    (Some(cost), Some(best_bound)) if cost == best_bound
                );

                if self.solution.cost.is_some() && self.solution.best_bound.is_none() {
                    self.solution.best_bound = self.solution.cost;
                }

                self.is_terminated = true;
                return (self.stop_timer_and_return(), true);
            }
        };

        let selected_seed = self.seed_pool.swap_remove(seed_idx);
        let episode_index = self.next_episode_index;
        self.next_episode_index += 1;
        let selected_seed_bound = self.effective_bound_of(&selected_seed);
        let beam_width = if let Some(max_beam_width) = self.rfcs_parameters.max_beam_width {
            selected_seed.beam_width.min(max_beam_width)
        } else {
            selected_seed.beam_width
        };
        self.trace_message(format!(
            "episode={} select seed={} root_seed={} bound={} depth={} age={} seed_beam_width={} pool_after_selection={}",
            episode_index,
            selected_seed.id,
            selected_seed.root_seed_id,
            Self::format_optional_cost(selected_seed_bound),
            selected_seed.depth,
            selected_seed.age,
            beam_width,
            self.seed_pool.len(),
        ));
        let episode = self.run_episode(&selected_seed, beam_width);

        self.solution.expanded += episode.solution.expanded;
        self.solution.generated += episode.solution.generated;

        if !self.parameters.quiet {
            println!(
                "RFCS episode (beam_width {beam_width}): expanded: {expanded}, generated: {generated}, retained seeds: {pool_size}, elapsed time: {time}s.",
                expanded = self.solution.expanded,
                generated = self.solution.generated,
                pool_size = self.seed_pool.len(),
                time = self.timer.get_elapsed_time()
            );
        }

        let mut dual_improved = false;
        if let Some(bound) = episode.solution.best_bound {
            dual_improved = self.update_dual_bound_if_better(bound);
        }

        for seed in &mut self.seed_pool {
            seed.age += 1;
        }

        let mut deferred = episode.deferred;
        let deferred_produced = deferred.len();
        self.prioritize_deferred(&mut deferred, beam_width, selected_seed.depth);
        let deferred_promoted = deferred.len();
        let mut promoted_traces = Vec::with_capacity(deferred_promoted);

        for deferred in deferred {
            promoted_traces.push(self.promote_deferred_seed(
                deferred,
                beam_width,
                selected_seed.root_seed_id,
                selected_seed.depth,
            ));
        }

        self.trace_root_promotions(episode_index, &promoted_traces);

        let pool_after_promotion = self.seed_pool.len();

        let mut primal_improved = false;
        if let Some(cost) = episode.solution.cost {
            if self.primal_bound.is_none_or(|bound| self.dp.is_better_cost(cost, bound)) {
                primal_improved = true;
                self.primal_bound = Some(cost);
                self.solution.cost = Some(cost);
                self.solution.transitions = episode.solution.transitions;
                self.dp.notify_primal_bound(cost);

                if !self.parameters.quiet {
                    println!(
                        "New primal bound: {cost}, expanded: {expanded}, generated: {generated}, elapsed time: {time}s.",
                        expanded = self.solution.expanded,
                        generated = self.solution.generated,
                        time = self.timer.get_elapsed_time()
                    );
                }
            }
        }

        let mut trace_summary = EpisodeTraceSummary {
            episode_index,
            selected_seed_id: selected_seed.id,
            selected_root_seed_id: selected_seed.root_seed_id,
            selected_seed_bound,
            selected_seed_depth: selected_seed.depth,
            selected_seed_age: selected_seed.age,
            selected_seed_beam_width: beam_width,
            pool_before_pre_normalize,
            pool_after_pre_normalize,
            deferred_produced,
            deferred_promoted,
            pool_after_promotion,
            pool_after_post_normalize: None,
            expanded: episode.solution.expanded,
            generated: episode.solution.generated,
            primal_improved,
            dual_improved,
            solution_cost: self.solution.cost,
            best_bound: self.solution.best_bound,
            incumbent_root_seed_id: primal_improved.then_some(selected_seed.root_seed_id),
            terminated: false,
            termination_reason: "continue",
        };

        if episode.solution.is_time_limit_reached {
            self.solution.is_time_limit_reached = true;
            self.is_terminated = true;
            trace_summary.terminated = true;
            trace_summary.termination_reason = "time-limit";
            self.trace_episode_summary(&trace_summary);
            return (self.stop_timer_and_return(), true);
        }

        if episode.solution.is_expansion_limit_reached {
            self.solution.is_expansion_limit_reached = true;
            self.is_terminated = true;
            trace_summary.terminated = true;
            trace_summary.termination_reason = "expansion-limit";
            self.trace_episode_summary(&trace_summary);
            return (self.stop_timer_and_return(), true);
        }

        let post_normalize_stats = self.normalize_seed_pool();
        self.trace_normalization("post", &post_normalize_stats);
        trace_summary.pool_after_post_normalize = Some(self.seed_pool.len());

        if self.seed_pool.is_empty() {
            self.solution.is_infeasible = self.solution.cost.is_none();
            self.solution.is_optimal = matches!(
                (self.solution.cost, self.solution.best_bound),
                (Some(cost), Some(best_bound)) if cost == best_bound
            );

            if self.solution.cost.is_some() && self.solution.best_bound.is_none() {
                self.solution.best_bound = self.solution.cost;
            }

            self.is_terminated = true;
            trace_summary.terminated = true;
            trace_summary.termination_reason = "seed-pool-empty";
            trace_summary.best_bound = self.solution.best_bound;
            self.trace_episode_summary(&trace_summary);
            return (self.stop_timer_and_return(), true);
        }

        self.trace_episode_summary(&trace_summary);

        (self.stop_timer_and_return(), false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::beam_search::{beam_search, BeamSearchParameters};
    use super::super::cabs::{Cabs, CabsParameters};
    use super::super::search_nodes::CostNode;
    use crate::dp::{Bound, Dp};
    use std::ffi::OsStr;

    #[derive(Clone)]
    struct BranchingDp;

    impl Dp for BranchingDp {
        type State = i32;
        type CostType = i32;
        type Label = i32;

        fn get_target(&self) -> Self::State {
            3
        }

        fn get_successors(
            &self,
            state: &Self::State,
        ) -> impl IntoIterator<Item = (Self::State, Self::CostType, Self::Label)> {
            match *state {
                3 => vec![(2, 1, 2), (1, 2, 1)],
                2 => vec![(4, 1, 4)],
                1 => vec![(0, 1, 0)],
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

    impl Dominance for BranchingDp {
        type State = i32;
        type Key = i32;

        fn get_key(&self, state: &Self::State) -> Self::Key {
            *state
        }
    }

    impl Bound for BranchingDp {
        type State = i32;
        type CostType = i32;

        fn get_dual_bound(&self, state: &Self::State) -> Option<Self::CostType> {
            match *state {
                3 => Some(2),
                2 => Some(100),
                1 => Some(1),
                0 => Some(0),
                _ => Some(100),
            }
        }
    }

    #[derive(Clone)]
    struct WideRootDp;

    impl Dp for WideRootDp {
        type State = i32;
        type CostType = i32;
        type Label = i32;

        fn get_target(&self) -> Self::State {
            10
        }

        fn get_successors(
            &self,
            state: &Self::State,
        ) -> impl IntoIterator<Item = (Self::State, Self::CostType, Self::Label)> {
            match *state {
                10 => vec![(1, 0, 1), (2, 0, 2), (3, 0, 3), (4, 0, 4), (5, 0, 5), (6, 10, 6)],
                1..=5 => vec![(0, 100, *state * 10)],
                6 => vec![(0, 0, 60)],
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

    impl Dominance for WideRootDp {
        type State = i32;
        type Key = i32;

        fn get_key(&self, state: &Self::State) -> Self::Key {
            *state
        }
    }

    #[test]
    fn test_rfcs_trace_flag_parser() {
        assert!(rfcs_trace_flag_is_enabled(Some(OsStr::new("1"))));
        assert!(rfcs_trace_flag_is_enabled(Some(OsStr::new("true"))));
        assert!(rfcs_trace_flag_is_enabled(Some(OsStr::new("yes"))));
        assert!(!rfcs_trace_flag_is_enabled(Some(OsStr::new("0"))));
        assert!(!rfcs_trace_flag_is_enabled(Some(OsStr::new("false"))));
        assert!(!rfcs_trace_flag_is_enabled(Some(OsStr::new("off"))));
        assert!(!rfcs_trace_flag_is_enabled(Some(OsStr::new(""))));
        assert!(!rfcs_trace_flag_is_enabled(None));
    }

    #[test]
    fn test_rfcs_promotes_deferred_seed() {
        let root = |dp: &mut BranchingDp, _| {
            Some(CostNode::create_root(
                dp,
                Dp::get_target(dp),
                Dp::get_identity_weight(dp),
            ))
        };
        let node = |dp: &mut BranchingDp,
                    state,
                    cost,
                    transition,
                    parent: &CostNode<BranchingDp, i32, i32, i32>,
                    _| Some(parent.create_child(dp, state, cost, transition));
        let solution = |dp: &mut BranchingDp,
                        node: &CostNode<BranchingDp, i32, i32, i32>| { node.check_solution(dp) };

        let mut solver = RetainedFrontierContourSearch::new(
            BranchingDp,
            root,
            node,
            solution,
            SearchParameters {
                quiet: true,
                ..Default::default()
            },
            RfcsParameters {
                max_seed_pool_size: 16,
                initial_beam_width: 1,
                max_beam_width: Some(1),
                keep_all_layers: false,
                ..RfcsParameters::default()
            },
        );

        let (_, terminated) = solver.search_next();

        assert!(!terminated);
        assert_eq!(solver.seed_pool.len(), 1);
        assert_eq!(*solver.seed_pool[0].node.get_state(&solver.dp), 1);
        assert_eq!(solver.seed_pool[0].beam_width, 2);
        assert_eq!(solver.seed_pool[0].id, solver.seed_pool[0].root_seed_id);
    }

    #[test]
    fn test_rfcs_beats_cabs_on_root_restart_instance() {
        let root = |dp: &mut BranchingDp, _| {
            Some(CostNode::create_root(
                dp,
                Dp::get_target(dp),
                Dp::get_identity_weight(dp),
            ))
        };
        let node = |dp: &mut BranchingDp,
                    state,
                    cost,
                    transition,
                    parent: &CostNode<BranchingDp, i32, i32, i32>,
                    _| Some(parent.create_child(dp, state, cost, transition));
        let solution = |dp: &mut BranchingDp,
                        node: &CostNode<BranchingDp, i32, i32, i32>| { node.check_solution(dp) };
        let beam = |dp: &mut BranchingDp,
                    root,
                    params: &BeamSearchParameters<i32>| {
            beam_search(dp, root, node, solution, params)
        };

        let mut cabs = Cabs::new(
            BranchingDp,
            root,
            beam,
            SearchParameters {
                quiet: true,
                ..Default::default()
            },
            CabsParameters {
                initial_beam_width: 1,
                max_beam_width: Some(4),
                keep_all_layers: false,
            },
        );

        let cabs_solution = cabs.search();

        let root = |dp: &mut BranchingDp, _| {
            Some(CostNode::create_root(
                dp,
                Dp::get_target(dp),
                Dp::get_identity_weight(dp),
            ))
        };
        let node = |dp: &mut BranchingDp,
                    state,
                    cost,
                    transition,
                    parent: &CostNode<BranchingDp, i32, i32, i32>,
                    _| Some(parent.create_child(dp, state, cost, transition));
        let solution = |dp: &mut BranchingDp,
                        node: &CostNode<BranchingDp, i32, i32, i32>| { node.check_solution(dp) };

        let mut rfcs = RetainedFrontierContourSearch::new(
            BranchingDp,
            root,
            node,
            solution,
            SearchParameters {
                quiet: true,
                ..Default::default()
            },
            RfcsParameters {
                max_seed_pool_size: 16,
                initial_beam_width: 1,
                max_beam_width: Some(4),
                keep_all_layers: false,
                ..RfcsParameters::default()
            },
        );

        let rfcs_solution = rfcs.search();

        assert_eq!(rfcs_solution.cost, Some(3));
        assert_eq!(cabs_solution.cost, Some(3));
        assert!(rfcs_solution.expanded < cabs_solution.expanded);
    }

    #[test]
    fn test_rfcs_blind_finds_solution() {
        let root = |dp: &mut BranchingDp, _| {
            Some(CostNode::create_root(
                dp,
                Dp::get_target(dp),
                Dp::get_identity_weight(dp),
            ))
        };
        let node = |dp: &mut BranchingDp,
                    state,
                    cost,
                    transition,
                    parent: &CostNode<BranchingDp, i32, i32, i32>,
                    _| Some(parent.create_child(dp, state, cost, transition));
        let solution = |dp: &mut BranchingDp,
                        node: &CostNode<BranchingDp, i32, i32, i32>| { node.check_solution(dp) };

        let mut solver = RetainedFrontierContourSearch::new(
            BranchingDp,
            root,
            node,
            solution,
            SearchParameters {
                quiet: true,
                ..Default::default()
            },
            RfcsParameters {
                max_seed_pool_size: 16,
                initial_beam_width: 1,
                max_beam_width: Some(4),
                keep_all_layers: false,
                ..RfcsParameters::default()
            },
        );

        let solution = solver.search();
        assert_eq!(solution.cost, Some(3));
    }

    #[test]
    fn test_rfcs_empty_pool_preserves_open_dual_bound() {
        let root = |dp: &mut BranchingDp, _| {
            Some(CostNode::create_root(
                dp,
                Dp::get_target(dp),
                Dp::get_identity_weight(dp),
            ))
        };
        let node = |dp: &mut BranchingDp,
                    state,
                    cost,
                    transition,
                    parent: &CostNode<BranchingDp, i32, i32, i32>,
                    _| Some(parent.create_child(dp, state, cost, transition));
        let solution = |dp: &mut BranchingDp,
                        node: &CostNode<BranchingDp, i32, i32, i32>| { node.check_solution(dp) };

        let mut solver = RetainedFrontierContourSearch::new(
            BranchingDp,
            root,
            node,
            solution,
            SearchParameters {
                quiet: true,
                ..Default::default()
            },
            RfcsParameters {
                max_seed_pool_size: 16,
                initial_beam_width: 1,
                max_beam_width: Some(4),
                keep_all_layers: false,
                ..RfcsParameters::default()
            },
        );

        solver.seed_pool.clear();
        solver.solution.cost = Some(10);
        solver.solution.best_bound = Some(9);

        let (solution, terminated) = solver.search_next();

        assert!(terminated);
        assert_eq!(solution.cost, Some(10));
        assert_eq!(solution.best_bound, Some(9));
        assert!(!solution.is_optimal);
        assert!(!solution.is_infeasible);
    }

    #[test]
    fn test_rfcs_root_promotion_floor_recovers_late_root_branch() {
        let root = |dp: &mut WideRootDp, _| {
            Some(CostNode::create_root(
                dp,
                Dp::get_target(dp),
                Dp::get_identity_weight(dp),
            ))
        };
        let node = |dp: &mut WideRootDp,
                    state,
                    cost,
                    transition,
                    parent: &CostNode<WideRootDp, i32, i32, i32>,
                    _| Some(parent.create_child(dp, state, cost, transition));
        let solution = |dp: &mut WideRootDp,
                        node: &CostNode<WideRootDp, i32, i32, i32>| { node.check_solution(dp) };

        let mut default_solver = RetainedFrontierContourSearch::new(
            WideRootDp,
            root,
            node,
            solution,
            SearchParameters {
                quiet: true,
                ..Default::default()
            },
            RfcsParameters {
                max_seed_pool_size: 32,
                initial_beam_width: 1,
                max_beam_width: Some(2),
                keep_all_layers: false,
                ..RfcsParameters::default()
            },
        );

        let default_solution = default_solver.search();
        assert_eq!(default_solution.cost, Some(100));

        let root = |dp: &mut WideRootDp, _| {
            Some(CostNode::create_root(
                dp,
                Dp::get_target(dp),
                Dp::get_identity_weight(dp),
            ))
        };
        let node = |dp: &mut WideRootDp,
                    state,
                    cost,
                    transition,
                    parent: &CostNode<WideRootDp, i32, i32, i32>,
                    _| Some(parent.create_child(dp, state, cost, transition));
        let solution = |dp: &mut WideRootDp,
                        node: &CostNode<WideRootDp, i32, i32, i32>| { node.check_solution(dp) };

        let mut widened_root_solver = RetainedFrontierContourSearch::new(
            WideRootDp,
            root,
            node,
            solution,
            SearchParameters {
                quiet: true,
                ..Default::default()
            },
            RfcsParameters {
                max_seed_pool_size: 32,
                initial_beam_width: 1,
                max_beam_width: Some(2),
                keep_all_layers: false,
                root_promotion_floor: 6,
                ..RfcsParameters::default()
            },
        );

        let widened_root_solution = widened_root_solver.search();
        assert_eq!(widened_root_solution.cost, Some(10));
    }
}