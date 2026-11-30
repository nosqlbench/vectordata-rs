// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Predicate shapes: what a predicate constrains, with the values
//! removed.
//!
//! Two predicates have the same **shape** when they constrain the same
//! fields with the same operators — `topic = 'a' AND year >= 2001` and
//! `year >= 1990 AND topic = 'b'` are one shape. A system serving
//! predicates prepares one statement per shape and binds values into
//! it, so the shape is what it needs before the first query, and the
//! shape's [key](Shape::key) is what it labels its measurements with.
//!
//! A shape is defined for a **flat conjunction of named-field
//! comparisons** and for nothing else. A disjunction or a nested tree
//! has no flat parameter list, and a predicate addressing fields by
//! index names no field; both are refused by name ([`ShapeError`])
//! rather than flattened into something that binds values into the
//! wrong conditions.
//!
//! ## Canonical order
//!
//! A shape's conditions are in **canonical order**: sorted by
//! `field.access`, the same text the key is made of, with conditions
//! that tie (the same field and operator twice) left in the order the
//! predicate wrote them. [`Shape::of`] returns the permutation it
//! applied, so a caller carries each condition's comparands to its
//! canonical position.
//!
//! ## The key
//!
//! `field.access` for each condition, joined by `_`:
//!
//! | operator | access |
//! |---|---|
//! | `=` | `eq` |
//! | `>=` | `range` |
//! | `<=` | `le` |
//! | `>` | `gt` |
//! | `<` | `lt` |
//! | `!=` | `ne` |
//! | `IN` | `in`*n*, *n* the number of members |
//! | `MATCHES` | `matches` |
//!
//! `citation_percentile.range_topic_l3.eq` is `citation_percentile >= ?
//! AND topic_l3 = ?`. For the first three operators this is the `form`
//! attribute datasets already publish on their uniform profiles, which
//! is why `>=` is `range` and not `ge`: the names are in published
//! `dataset.yaml` files and are not this module's to change.
//!
//! The key is stable: the table above is a contract, and a new
//! operator adds a row without changing one. It is a label, not an
//! identity — a field name may itself contain `.` or `_`, so two
//! different shapes could in principle spell the same key. Compare
//! [`Shape`]s for identity.

use super::template::PredicateTemplate;
use super::{Comparand, ConjugateType, FieldRef, OpType, PNode};

/// One condition of a shape: a field, how it is compared, and how many
/// comparands the comparison takes.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ShapeCondition {
    /// The metadata field the condition constrains.
    pub field: String,
    /// The comparison.
    pub op: OpType,
    /// How many comparands it takes: one for the scalar operators, the
    /// number of members for `IN`.
    pub arity: usize,
}

impl ShapeCondition {
    /// This condition's part of a shape key: `field.access`.
    pub fn part(&self) -> String {
        match self.op {
            OpType::In => format!("{}.{}{}", self.field, access_label(self.op), self.arity),
            op => format!("{}.{}", self.field, access_label(op)),
        }
    }
}

/// The access name an operator takes in a shape key.
///
/// The names for `=`, `>=` and `<=` are the ones the `form` attribute
/// of a uniform predicate set already uses; see the [module](self)
/// table.
///
/// ```
/// use veks_anode::pnode::OpType;
/// use veks_anode::pnode::shape::access_label;
/// assert_eq!(access_label(OpType::Eq), "eq");
/// assert_eq!(access_label(OpType::Ge), "range");
/// assert_eq!(access_label(OpType::Le), "le");
/// ```
pub fn access_label(op: OpType) -> &'static str {
    match op {
        OpType::Eq => "eq",
        OpType::Ge => "range",
        OpType::Le => "le",
        OpType::Gt => "gt",
        OpType::Lt => "lt",
        OpType::Ne => "ne",
        OpType::In => "in",
        OpType::Matches => "matches",
    }
}

/// Why a predicate has no shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShapeError {
    /// The predicate holds a disjunction, so it has no flat list of
    /// conditions that must all hold.
    Disjunction,
    /// A condition addresses its field by index, so it names no field.
    IndexedField(u8),
    /// A condition carries no comparand.
    NoComparand {
        /// The field the condition constrains.
        field: String,
        /// Its operator.
        op: OpType,
    },
    /// A scalar operator carries more than one comparand.
    TooManyComparands {
        /// The field the condition constrains.
        field: String,
        /// Its operator.
        op: OpType,
        /// How many it carries.
        count: usize,
    },
}

impl std::fmt::Display for ShapeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Disjunction => write!(
                f,
                "the predicate holds a disjunction, so it is not a flat conjunction of \
                 conditions and has no parameter list"
            ),
            Self::IndexedField(i) => write!(
                f,
                "a condition addresses field {i} by index, not by name, so it names no field"
            ),
            Self::NoComparand { field, op } => {
                write!(f, "the condition `{field} {op}` carries no comparand")
            }
            Self::TooManyComparands { field, op, count } => write!(
                f,
                "the condition `{field} {op}` carries {count} comparands and takes one"
            ),
        }
    }
}

impl std::error::Error for ShapeError {}

/// A predicate's shape: its conditions in canonical order.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    conditions: Vec<ShapeCondition>,
}

/// A predicate reduced to its shape and its comparands.
#[derive(Debug, Clone, PartialEq)]
pub struct Shaped {
    /// The shape.
    pub shape: Shape,
    /// Each condition's comparands, in the shape's canonical order:
    /// `comparands[i]` belongs to `shape.conditions()[i]`.
    pub comparands: Vec<Vec<Comparand>>,
}

impl Shape {
    /// The shape of a predicate, and its comparands carried to
    /// canonical order.
    ///
    /// ```
    /// use veks_anode::pnode::{Comparand, ConjugateNode, ConjugateType, FieldRef, OpType, PNode, PredicateNode};
    /// use veks_anode::pnode::shape::Shape;
    ///
    /// let leaf = |field: &str, op, c| PNode::Predicate(PredicateNode {
    ///     field: FieldRef::Named(field.into()), op, comparands: vec![c],
    /// });
    /// let written = PNode::Conjugate(ConjugateNode {
    ///     conjugate_type: ConjugateType::And,
    ///     children: vec![
    ///         leaf("topic_l3", OpType::Eq, Comparand::Text("graphs".into())),
    ///         leaf("citation_percentile", OpType::Ge, Comparand::Int(90)),
    ///     ],
    /// });
    /// let shaped = Shape::of(&written).unwrap();
    /// // Canonical order, whatever order the predicate was written in.
    /// assert_eq!(shaped.shape.key(), "citation_percentile.range_topic_l3.eq");
    /// assert_eq!(shaped.comparands, [vec![Comparand::Int(90)], vec![Comparand::Text("graphs".into())]]);
    /// ```
    pub fn of(predicate: &PNode) -> Result<Shaped, ShapeError> {
        let mut flat: Vec<(ShapeCondition, Vec<Comparand>)> = Vec::new();
        flatten(predicate, &mut flat)?;
        // A stable sort keeps tied conditions in written order, which
        // is what makes the comparands of `x >= a AND x >= b` land in
        // the same two slots every time.
        let mut keyed: Vec<(String, ShapeCondition, Vec<Comparand>)> =
            flat.into_iter().map(|(c, v)| (c.part(), c, v)).collect();
        keyed.sort_by(|a, b| a.0.cmp(&b.0));
        let mut conditions = Vec::with_capacity(keyed.len());
        let mut comparands = Vec::with_capacity(keyed.len());
        for (_, condition, values) in keyed {
            conditions.push(condition);
            comparands.push(values);
        }
        Ok(Shaped { shape: Shape { conditions }, comparands })
    }

    /// The conditions, in canonical order.
    pub fn conditions(&self) -> &[ShapeCondition] {
        &self.conditions
    }

    /// The shape key: each condition's `field.access`, joined by `_`.
    /// See the [module](self) for the grammar and what it promises.
    pub fn key(&self) -> String {
        self.conditions.iter().map(ShapeCondition::part).collect::<Vec<_>>().join("_")
    }

    /// The shape as a [template](PredicateTemplate): its conditions in
    /// canonical order, every comparand an open slot.
    ///
    /// What a system preparing one statement per shape renders that
    /// statement's text from, before any predicate of the shape is
    /// read: the open slots are where its parameter markers go, in the
    /// order a predicate's comparands are carried to
    /// ([`Shaped::comparands`]).
    ///
    /// ```
    /// use veks_anode::pnode::from_display::from_display;
    /// use veks_anode::pnode::shape::Shape;
    /// let written = from_display("(topic = 'graphs' AND year >= 2001)").unwrap();
    /// let shape = Shape::of(&written).unwrap().shape;
    /// assert_eq!(shape.template().to_string(), "(topic = ? AND year >= ?)");
    /// ```
    pub fn template(&self) -> PredicateTemplate {
        let mut leaves: Vec<PredicateTemplate> = self
            .conditions
            .iter()
            .map(|c| PredicateTemplate::Predicate {
                field: FieldRef::Named(c.field.clone()),
                op: c.op,
                comparands: vec![None; c.arity],
            })
            .collect();
        if leaves.len() == 1 {
            return leaves.remove(0);
        }
        PredicateTemplate::Conjugate { conjugate_type: ConjugateType::And, children: leaves }
    }

    /// The distinct fields the shape constrains, in canonical order.
    pub fn fields(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for c in &self.conditions {
            if !out.contains(&c.field.as_str()) {
                out.push(&c.field);
            }
        }
        out
    }
}

impl std::fmt::Display for Shape {
    /// The key.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.key())
    }
}

fn flatten(node: &PNode, out: &mut Vec<(ShapeCondition, Vec<Comparand>)>) -> Result<(), ShapeError> {
    match node {
        PNode::Predicate(leaf) => {
            let field = match &leaf.field {
                FieldRef::Named(name) => name.clone(),
                FieldRef::Index(i) => return Err(ShapeError::IndexedField(*i)),
            };
            let count = leaf.comparands.len();
            if count == 0 {
                return Err(ShapeError::NoComparand { field, op: leaf.op });
            }
            if count > 1 && leaf.op != OpType::In {
                return Err(ShapeError::TooManyComparands { field, op: leaf.op, count });
            }
            out.push((
                ShapeCondition { field, op: leaf.op, arity: count },
                leaf.comparands.clone(),
            ));
            Ok(())
        }
        PNode::Conjugate(c) => match c.conjugate_type {
            ConjugateType::Or if c.children.len() > 1 => Err(ShapeError::Disjunction),
            // A junction of one child is that child, whatever it is
            // called; a conjunction nested in a conjunction is one
            // conjunction.
            _ => {
                for child in &c.children {
                    flatten(child, out)?;
                }
                Ok(())
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pnode::{ConjugateNode, PredicateNode};

    fn leaf(field: &str, op: OpType, comparands: Vec<Comparand>) -> PNode {
        PNode::Predicate(PredicateNode { field: FieldRef::Named(field.into()), op, comparands })
    }

    fn all(children: Vec<PNode>) -> PNode {
        PNode::Conjugate(ConjugateNode { conjugate_type: ConjugateType::And, children })
    }

    fn any(children: Vec<PNode>) -> PNode {
        PNode::Conjugate(ConjugateNode { conjugate_type: ConjugateType::Or, children })
    }

    fn int(v: i64) -> Vec<Comparand> {
        vec![Comparand::Int(v)]
    }

    /// **Equal within a shape**: the order conditions were written in,
    /// the comparand values, and a comparand's variant do not change
    /// the shape or its key.
    #[test]
    fn a_shape_ignores_order_values_and_comparand_variant() {
        let a = all(vec![leaf("year", OpType::Ge, int(1990)), leaf("topic", OpType::Eq, vec![Comparand::Text("a".into())])]);
        let b = all(vec![leaf("topic", OpType::Eq, vec![Comparand::Text("zz".into())]), leaf("year", OpType::Ge, vec![Comparand::Float(2001.0)])]);
        let (sa, sb) = (Shape::of(&a).unwrap(), Shape::of(&b).unwrap());
        assert_eq!(sa.shape, sb.shape);
        assert_eq!(sa.shape.key(), "topic.eq_year.range");
        // The comparands follow their conditions to canonical order.
        assert_eq!(sa.comparands, [vec![Comparand::Text("a".into())], int(1990)]);
        assert_eq!(sb.comparands, [vec![Comparand::Text("zz".into())], vec![Comparand::Float(2001.0)]]);
    }

    /// **Distinct across shapes**: another field, another operator or
    /// another condition count is another shape and another key.
    #[test]
    fn different_constraints_are_different_shapes() {
        let keys: Vec<String> = [
            leaf("year", OpType::Eq, int(1)),
            leaf("year", OpType::Ge, int(1)),
            leaf("year", OpType::Le, int(1)),
            leaf("year", OpType::Gt, int(1)),
            leaf("year", OpType::Lt, int(1)),
            leaf("year", OpType::Ne, int(1)),
            leaf("year", OpType::In, vec![Comparand::Int(1), Comparand::Int(2)]),
            leaf("year", OpType::In, vec![Comparand::Int(1), Comparand::Int(2), Comparand::Int(3)]),
            leaf("title", OpType::Matches, vec![Comparand::Text("x".into())]),
            leaf("month", OpType::Eq, int(1)),
            all(vec![leaf("year", OpType::Ge, int(1)), leaf("year", OpType::Le, int(2))]),
        ]
        .iter()
        .map(|p| Shape::of(p).unwrap().shape.key())
        .collect();
        assert_eq!(
            keys,
            [
                "year.eq", "year.range", "year.le", "year.gt", "year.lt", "year.ne",
                "year.in2", "year.in3", "title.matches", "month.eq", "year.le_year.range",
            ]
        );
        let mut distinct = keys.clone();
        distinct.sort();
        distinct.dedup();
        assert_eq!(distinct.len(), keys.len());
    }

    /// **The access names are a contract.** They are in published
    /// dataset files (the `form` attribute) and in dashboards built on
    /// the key, so this pins every one.
    #[test]
    fn the_access_names_are_pinned() {
        let pinned = [
            (OpType::Gt, "gt"), (OpType::Lt, "lt"), (OpType::Eq, "eq"), (OpType::Ne, "ne"),
            (OpType::Ge, "range"), (OpType::Le, "le"), (OpType::In, "in"), (OpType::Matches, "matches"),
        ];
        for (op, name) in pinned {
            assert_eq!(access_label(op), name, "{op:?}");
        }
        // Every operator the wire format has is pinned above.
        for raw in 0..=u8::MAX {
            if let Some(op) = OpType::from_u8(raw) {
                assert!(pinned.iter().any(|(p, _)| *p == op), "{op:?} has no pinned access name");
            }
        }
    }

    /// Conditions that tie keep the order they were written in, so the
    /// comparands of a repeated condition land in the same slots.
    #[test]
    fn tied_conditions_keep_written_order() {
        let p = all(vec![leaf("x", OpType::Ge, int(5)), leaf("a", OpType::Eq, int(0)), leaf("x", OpType::Ge, int(9))]);
        let shaped = Shape::of(&p).unwrap();
        assert_eq!(shaped.shape.key(), "a.eq_x.range_x.range");
        assert_eq!(shaped.comparands, [int(0), int(5), int(9)]);
        assert_eq!(shaped.shape.fields(), ["a", "x"]);
    }

    /// The template has the shape's conditions in canonical order with
    /// every slot open; filling it with a predicate's carried
    /// comparands gives that predicate back in canonical form, with the
    /// shape it came from.
    #[test]
    fn the_template_keeps_the_shape() {
        let written = all(vec![leaf("year", OpType::Ge, int(1990)), leaf("topic", OpType::Eq, vec![Comparand::Text("a".into())])]);
        let shaped = Shape::of(&written).unwrap();

        let template = shaped.shape.template();
        assert_eq!(template.to_string(), "(topic = ? AND year >= ?)");
        assert_eq!(template.open_slots(), 2);

        let mut values = shaped.comparands.iter().flatten().cloned();
        let canonical = template.fill(&mut |_, _| values.next().ok_or("too few values")).unwrap();
        assert_eq!(canonical.to_string(), "(topic = 'a' AND year >= 1990)");
        assert_eq!(Shape::of(&canonical).unwrap(), shaped);

        // One condition is a leaf, not a conjunction of one.
        let one = Shape::of(&leaf("year", OpType::In, vec![Comparand::Int(1), Comparand::Int(2)])).unwrap();
        assert_eq!(one.shape.template().to_string(), "year IN (?, ?)");
    }

    /// A conjunction nested in a conjunction is one conjunction, and a
    /// junction of one child is that child.
    #[test]
    fn nesting_that_changes_nothing_is_flattened() {
        let nested = all(vec![leaf("b", OpType::Eq, int(1)), all(vec![leaf("a", OpType::Eq, int(2))])]);
        assert_eq!(Shape::of(&nested).unwrap().shape.key(), "a.eq_b.eq");
        let lone = any(vec![leaf("a", OpType::Eq, int(2))]);
        assert_eq!(Shape::of(&lone).unwrap().shape.key(), "a.eq");
    }

    /// What has no flat parameter list is refused by name.
    #[test]
    fn what_has_no_shape_is_refused_by_name() {
        let either = any(vec![leaf("a", OpType::Eq, int(1)), leaf("a", OpType::Eq, int(2))]);
        assert_eq!(Shape::of(&either), Err(ShapeError::Disjunction));
        let buried = all(vec![leaf("b", OpType::Eq, int(1)), either]);
        assert_eq!(Shape::of(&buried), Err(ShapeError::Disjunction));

        let indexed = PNode::Predicate(PredicateNode { field: FieldRef::Index(3), op: OpType::Eq, comparands: int(1) });
        assert_eq!(Shape::of(&indexed), Err(ShapeError::IndexedField(3)));

        assert_eq!(
            Shape::of(&leaf("a", OpType::Eq, vec![])),
            Err(ShapeError::NoComparand { field: "a".into(), op: OpType::Eq })
        );
        assert_eq!(
            Shape::of(&leaf("a", OpType::Ge, vec![Comparand::Int(1), Comparand::Int(2)])),
            Err(ShapeError::TooManyComparands { field: "a".into(), op: OpType::Ge, count: 2 })
        );
        for e in [ShapeError::Disjunction, ShapeError::IndexedField(3)] {
            assert!(!e.to_string().is_empty());
        }
    }
}
