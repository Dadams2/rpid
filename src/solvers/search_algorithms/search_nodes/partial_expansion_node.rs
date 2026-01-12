use super::{IdTree, SearchNode};
use crate::dp::{BoundMut, DpMut, OptimizationMode};
use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::marker::PhantomData;
use std::ops::Neg;
use std::rc::Rc;

/// Node for A* with Partial Expansion that supports re-expansion.
///
/// This node tracks:
/// - `f`: the standard f-value (g + h)
/// - `m`: the stored value for priority (initially f, updated with unpromising children)
/// - `expansion_index`: which successor has been generated so far (for partial expansion)
/// - `fully_expanded`: whether all successors have been generated
///
/// Unlike standard A* nodes, these nodes can be re-expanded when they have
/// unpromising children, allowing memory-efficient search.
#[derive(Debug)]
pub struct PartialExpansionNode<D, S, C: Copy, L> {
    state: S,
    g: C,
    h: C,
    f: C,
    m: Cell<C>, // Stored value (can be updated)
    expansion_index: RefCell<usize>, // Track which successors generated
    fully_expanded: Cell<bool>,
    temporarily_closed: Cell<bool>, // For tracking during expansion
    transition_tree: Rc<IdTree<L>>,
    _phantom: PhantomData<D>,
}

impl<D, S, C, L> PartialExpansionNode<D, S, C, L>
where
    D: DpMut<State = S, CostType = C> + BoundMut<State = S, CostType = C>,
    C: Copy + Neg<Output = C> + Ord,
    L: Default + Copy,
{
    fn compute_h_and_f(dp: &D, g: C, h: C, primal_bound: Option<C>) -> Option<(C, C)> {
        let f = dp.combine_cost_weights(g, h);

        if let Some(primal_bound) = primal_bound {
            if !dp.is_better_cost(f, primal_bound) {
                return None;
            }
        }

        match dp.get_optimization_mode() {
            OptimizationMode::Minimization => Some((-h, -f)),
            OptimizationMode::Maximization => Some((h, f)),
        }
    }

    /// Creates a new root node.
    pub fn create_root(dp: &mut D, state: S, cost: C, primal_bound: Option<C>) -> Option<Self> {
        let h = dp.get_dual_bound(&state)?;
        let (h, f) = Self::compute_h_and_f(dp, cost, h, primal_bound)?;

        Some(Self {
            state,
            g: cost,
            h,
            f,
            m: Cell::new(f),
            expansion_index: RefCell::new(0),
            fully_expanded: Cell::new(false),
            temporarily_closed: Cell::new(false),
            transition_tree: Rc::new(IdTree::default()),
            _phantom: PhantomData,
        })
    }

    /// Creates a new child node.
    pub fn create_child(
        &self,
        dp: &mut D,
        state: S,
        cost: C,
        transition: L,
        primal_bound: Option<C>,
        other: Option<&Self>,
    ) -> Option<Self> {
        let h = match (other, dp.get_optimization_mode()) {
            (Some(other), OptimizationMode::Minimization) => -other.h,
            (Some(other), OptimizationMode::Maximization) => other.h,
            (None, _) => dp.get_dual_bound(&state)?,
        };
        let (h, f) = Self::compute_h_and_f(dp, cost, h, primal_bound)?;

        Some(Self {
            state,
            g: cost,
            h,
            f,
            m: Cell::new(f),
            expansion_index: RefCell::new(0),
            fully_expanded: Cell::new(false),
            temporarily_closed: Cell::new(false),
            transition_tree: Rc::new(IdTree::create_child(
                self.transition_tree.clone(),
                transition,
            )),
            _phantom: PhantomData,
        })
    }

    /// Gets the m-value (stored priority value).
    pub fn get_m(&self) -> C {
        self.m.get()
    }

    /// Sets the m-value to the given value.
    pub fn set_m(&self, m: C) {
        self.m.set(m);
    }

    /// Gets the f-value.
    pub fn get_f(&self) -> C {
        self.f
    }

    /// Checks if the node is fully expanded.
    pub fn is_fully_expanded(&self) -> bool {
        self.fully_expanded.get()
    }

    /// Marks the node as fully expanded.
    pub fn mark_fully_expanded(&self) {
        self.fully_expanded.set(true);
    }

    /// Gets the current expansion index.
    pub fn get_expansion_index(&self) -> usize {
        *self.expansion_index.borrow()
    }

    /// Sets the expansion index.
    pub fn set_expansion_index(&self, index: usize) {
        *self.expansion_index.borrow_mut() = index;
    }

    /// Resets for re-expansion (allows the node to be expanded again).
    pub fn reset_for_reexpansion(&self) {
        self.temporarily_closed.set(false);
    }
}

impl<D, S, C, L> Clone for PartialExpansionNode<D, S, C, L>
where
    S: Clone,
    C: Clone + Copy,
    L: Clone,
{
    fn clone(&self) -> Self {
        Self {
            state: self.state.clone(),
            g: self.g.clone(),
            h: self.h.clone(),
            f: self.f.clone(),
            m: Cell::new(self.m.get()),
            expansion_index: RefCell::new(*self.expansion_index.borrow()),
            fully_expanded: Cell::new(self.fully_expanded.get()),
            temporarily_closed: Cell::new(self.temporarily_closed.get()),
            transition_tree: self.transition_tree.clone(),
            _phantom: PhantomData,
        }
    }
}

impl<D, S, C, L> PartialEq for PartialExpansionNode<D, S, C, L>
where
    C: PartialEq + Copy,
{
    fn eq(&self, other: &Self) -> bool {
        self.m.get() == other.m.get() && self.h == other.h
    }
}

impl<D, S, C, L> Eq for PartialExpansionNode<D, S, C, L> where C: Eq + Copy {}

impl<D, S, C, L> Ord for PartialExpansionNode<D, S, C, L>
where
    C: Eq + Ord + Copy,
{
    fn cmp(&self, other: &Self) -> Ordering {
        // Order by m-value (stored priority), break ties with h-value
        match self.m.get().cmp(&other.m.get()) {
            Ordering::Equal => self.h.cmp(&other.h),
            ordering => ordering,
        }
    }
}

impl<D, S, C, L> PartialOrd for PartialExpansionNode<D, S, C, L>
where
    C: Eq + Ord + Copy,
{
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<D, S, C, L> SearchNode for PartialExpansionNode<D, S, C, L>
where
    D: DpMut<State = S, CostType = C>,
    C: Copy + Neg<Output = C>,
    L: Copy,
{
    type DpData = D;
    type State = S;
    type CostType = C;
    type Label = L;

    fn get_state(&self, _: &Self::DpData) -> &Self::State {
        &self.state
    }

    fn get_state_mut(&mut self, _: &Self::DpData) -> &mut Self::State {
        &mut self.state
    }

    fn get_cost(&self, _: &Self::DpData) -> Self::CostType {
        self.g
    }

    fn get_bound(&self, dp: &Self::DpData) -> Option<Self::CostType> {
        match dp.get_optimization_mode() {
            OptimizationMode::Minimization => Some(-self.m.get()),
            OptimizationMode::Maximization => Some(self.m.get()),
        }
    }

    fn is_closed(&self) -> bool {
        // A node is only truly closed if it's fully expanded
        self.fully_expanded.get() && self.temporarily_closed.get()
    }

    fn close(&self) {
        // Only set temporarily closed - actual closing depends on full expansion
        self.temporarily_closed.set(true);
    }

    fn get_transitions(&self, _: &D) -> Vec<L> {
        self.transition_tree.get_path()
    }

    fn ordered_by_bound() -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dp::{Bound, Dp, OptimizationMode};

    struct MockDp(OptimizationMode);

    impl Dp for MockDp {
        type State = i32;
        type CostType = i32;
        type Label = usize;

        fn get_target(&self) -> i32 {
            0
        }

        fn get_successors(
            &self,
            _: &Self::State,
        ) -> impl IntoIterator<Item = (Self::State, Self::CostType, Self::Label)> {
            vec![]
        }

        fn get_base_cost(&self, _: &Self::State) -> Option<Self::CostType> {
            None
        }

        fn get_optimization_mode(&self) -> OptimizationMode {
            self.0
        }
    }

    impl Bound for MockDp {
        type State = i32;
        type CostType = i32;

        fn get_dual_bound(&self, state: &Self::State) -> Option<Self::CostType> {
            if *state <= 3 {
                Some(3 - *state)
            } else {
                None
            }
        }
    }

    #[test]
    fn test_create_root() {
        let mut dp = MockDp(OptimizationMode::Minimization);
        let node = PartialExpansionNode::<_, _, i32, usize>::create_root(&mut dp, 0, 1, None);

        assert!(node.is_some());
        let node = node.unwrap();
        assert_eq!(node.get_state(&dp), &0);
        assert_eq!(node.get_cost(&dp), 1);
        assert_eq!(node.get_m(), -4); // -(1 + 3)
        assert!(!node.is_fully_expanded());
        assert_eq!(node.get_expansion_index(), 0);
    }

    #[test]
    fn test_partial_expansion_state() {
        let mut dp = MockDp(OptimizationMode::Minimization);
        let node = PartialExpansionNode::<_, _, i32, usize>::create_root(&mut dp, 0, 1, None)
            .unwrap();

        assert_eq!(node.get_expansion_index(), 0);
        node.set_expansion_index(5);
        assert_eq!(node.get_expansion_index(), 5);

        assert!(!node.is_fully_expanded());
        node.mark_fully_expanded();
        assert!(node.is_fully_expanded());
    }

    #[test]
    fn test_m_value_update() {
        let mut dp = MockDp(OptimizationMode::Minimization);
        let node = PartialExpansionNode::<_, _, i32, usize>::create_root(&mut dp, 0, 1, None)
            .unwrap();

        let initial_m = node.get_m();
        node.set_m(-10);
        assert_eq!(node.get_m(), -10);
        assert_ne!(node.get_m(), initial_m);
    }

    #[test]
    fn test_reexpansion() {
        let mut dp = MockDp(OptimizationMode::Minimization);
        let node = PartialExpansionNode::<_, _, i32, usize>::create_root(&mut dp, 0, 1, None)
            .unwrap();

        node.close();
        assert!(node.temporarily_closed.get());

        node.reset_for_reexpansion();
        assert!(!node.temporarily_closed.get());
    }
}
