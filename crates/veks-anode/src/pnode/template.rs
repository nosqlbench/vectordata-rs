// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Predicate templates: a predicate with some or all of its comparands
//! left open.
//!
//! A template is a [`PNode`] in which each comparand position is a
//! **slot** — either pinned to a literal or open. It is the one
//! representation of "a predicate without its values" in this
//! workspace:
//!
//! - **generation** writes one (`"(age >= ? AND name MATCHES ?)"`) and
//!   fills the open slots from a survey to land on a selectivity;
//! - a **published predicate set** records the template it was
//!   generated from in its schema sidecar;
//! - a predicate's **[shape](super::shape)** is a template with every
//!   slot open and its conditions in canonical order, which is what a
//!   system preparing one statement per shape renders its text from.
//!
//! ## Text form
//!
//! The grammar is the [`PNode`] `Display` form (see
//! [`from_display`](super::from_display)) with one extension: `?` in a
//! comparand position is an open slot. [`parse_template`] reads it and
//! `Display` writes it, and the two round-trip.
//!
//! ```
//! use veks_anode::pnode::template::parse_template;
//! let t = parse_template("(age >= ? AND name = 'alice')").unwrap();
//! assert_eq!(t.open_slots(), 1);
//! assert_eq!(t.to_string(), "(age >= ? AND name = 'alice')");
//! ```
//!
//! ## Rendering a template in another dialect
//!
//! A template is plain data. A renderer for a dialect with parameter
//! markers walks it and writes its marker where a slot is `None`:
//!
//! ```
//! use veks_anode::pnode::template::{PredicateTemplate, parse_template};
//! fn markers(t: &PredicateTemplate) -> String {
//!     match t {
//!         PredicateTemplate::Predicate { field, op, comparands } => {
//!             let slots: Vec<String> = comparands.iter()
//!                 .map(|slot| slot.as_ref().map_or(":p".into(), |c| c.to_string()))
//!                 .collect();
//!             format!("{field} {op} {}", slots.join(", "))
//!         }
//!         PredicateTemplate::Conjugate { conjugate_type, children } => children.iter()
//!             .map(markers).collect::<Vec<_>>().join(&format!(" {conjugate_type} ")),
//!     }
//! }
//! assert_eq!(markers(&parse_template("(a >= ? AND b = ?)").unwrap()), "a >= :p AND b = :p");
//! ```

use std::fmt;

use super::{Comparand, ConjugateNode, ConjugateType, FieldRef, OpType, PNode, PredicateNode};
/// Parsed template — same shape as a `PNode` but each leaf
/// records an `Option<Comparand>` per comparand slot (None = `?`
/// placeholder, Some = literal pin).
#[derive(Debug, Clone, PartialEq)]
pub enum PredicateTemplate {
    /// A single comparison leaf.
    Predicate {
        /// The metadata field the leaf compares.
        field: FieldRef,
        /// The comparison operator.
        op: OpType,
        /// One slot per comparand position. `None` = the user
        /// wrote `?` and the generator must fill from the
        /// survey. `Some(c)` = literal pin.
        comparands: Vec<Option<Comparand>>,
    },
    /// A boolean combination of child templates.
    Conjugate {
        /// How the children combine (`And` or `Or`).
        conjugate_type: ConjugateType,
        /// The combined sub-templates, in source order.
        children: Vec<PredicateTemplate>,
    },
}


impl PredicateTemplate {
    /// The template of a predicate: the same tree, every comparand an
    /// open slot.
    ///
    /// ```
    /// use veks_anode::pnode::from_display::from_display;
    /// use veks_anode::pnode::template::PredicateTemplate;
    /// let p = from_display("(year >= 2001 AND topic IN ('a', 'b'))").unwrap();
    /// assert_eq!(PredicateTemplate::of(&p).to_string(), "(year >= ? AND topic IN (?, ?))");
    /// ```
    pub fn of(node: &PNode) -> Self {
        match node {
            PNode::Predicate(p) => Self::Predicate {
                field: p.field.clone(),
                op: p.op,
                comparands: vec![None; p.comparands.len()],
            },
            PNode::Conjugate(c) => Self::Conjugate {
                conjugate_type: c.conjugate_type,
                children: c.children.iter().map(Self::of).collect(),
            },
        }
    }

    /// How many comparand slots are open, across the whole tree.
    pub fn open_slots(&self) -> usize {
        match self {
            Self::Predicate { comparands, .. } => comparands.iter().filter(|c| c.is_none()).count(),
            Self::Conjugate { children, .. } => children.iter().map(Self::open_slots).sum(),
        }
    }

    /// The predicate this template becomes when each open slot is
    /// filled, in the order the slots are written. `fill` is given the
    /// slot's field and operator; pinned slots keep their literal.
    ///
    /// ```
    /// use veks_anode::pnode::Comparand;
    /// use veks_anode::pnode::template::parse_template;
    /// let t = parse_template("(age >= ? AND name = 'alice')").unwrap();
    /// let p = t.fill(&mut |_, _| Ok::<_, String>(Comparand::Int(18))).unwrap();
    /// assert_eq!(p.to_string(), "(age >= 18 AND name = 'alice')");
    /// ```
    pub fn fill<E>(
        &self,
        fill: &mut impl FnMut(&FieldRef, OpType) -> Result<Comparand, E>,
    ) -> Result<PNode, E> {
        match self {
            Self::Predicate { field, op, comparands } => {
                let mut filled = Vec::with_capacity(comparands.len());
                for slot in comparands {
                    filled.push(match slot {
                        Some(literal) => literal.clone(),
                        None => fill(field, *op)?,
                    });
                }
                Ok(PNode::Predicate(PredicateNode { field: field.clone(), op: *op, comparands: filled }))
            }
            Self::Conjugate { conjugate_type, children } => Ok(PNode::Conjugate(ConjugateNode {
                conjugate_type: *conjugate_type,
                children: children.iter().map(|c| c.fill(fill)).collect::<Result<_, _>>()?,
            })),
        }
    }
}

impl fmt::Display for PredicateTemplate {
    /// The template's text form: the [`PNode`] `Display` grammar, with
    /// `?` for an open slot. [`parse_template`] reads it back.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fn slot(f: &mut fmt::Formatter<'_>, slot: &Option<Comparand>) -> fmt::Result {
            match slot {
                Some(literal) => write!(f, "{literal}"),
                None => f.write_str("?"),
            }
        }
        match self {
            Self::Predicate { field, op, comparands } => {
                write!(f, "{field} {op} ")?;
                if let [one] = comparands.as_slice() {
                    return slot(f, one);
                }
                f.write_str("(")?;
                for (i, s) in comparands.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    slot(f, s)?;
                }
                f.write_str(")")
            }
            Self::Conjugate { conjugate_type, children } => {
                f.write_str("(")?;
                for (i, child) in children.iter().enumerate() {
                    if i > 0 {
                        write!(f, " {conjugate_type} ")?;
                    }
                    write!(f, "{child}")?;
                }
                f.write_str(")")
            }
        }
    }
}

// The parser. Its grammar mirrors `from_display`, extended at one
// position: `comparand := ? | <display-comparand>`.
/// Parse a template string in the PNode Display vernacular,
/// accepting `?` as a comparand placeholder. See module docs
/// for the grammar.
pub fn parse_template(text: &str) -> Result<PredicateTemplate, String> {
    let mut p = Parser { input: text, cursor: 0 };
    let node = p.parse_node()?;
    p.skip_ws();
    if p.cursor < p.input.len() {
        return Err(format!("trailing input after template at byte {}", p.cursor));
    }
    Ok(node)
}

struct Parser<'a> {
    input: &'a str,
    cursor: usize,
}

impl<'a> Parser<'a> {
    fn rest(&self) -> &'a str { &self.input[self.cursor..] }
    fn peek_char(&self) -> Option<char> { self.rest().chars().next() }

    fn skip_ws(&mut self) {
        while let Some(c) = self.peek_char() {
            if c.is_whitespace() { self.cursor += c.len_utf8(); } else { break; }
        }
    }

    fn consume_char(&mut self, expected: char) -> Result<(), String> {
        match self.peek_char() {
            Some(c) if c == expected => {
                self.cursor += c.len_utf8();
                Ok(())
            }
            Some(c) => Err(format!("expected '{expected}' at byte {}, got '{c}'", self.cursor)),
            None => Err(format!("expected '{expected}' at byte {}, got EOF", self.cursor)),
        }
    }

    fn try_consume_literal(&mut self, lit: &str) -> bool {
        if self.rest().starts_with(lit) {
            self.cursor += lit.len();
            true
        } else { false }
    }

    fn try_consume_keyword(&mut self, kw: &str) -> bool {
        if !self.rest().starts_with(kw) { return false; }
        let after = &self.rest()[kw.len()..];
        let next = after.chars().next();
        let ok = matches!(next, None | Some(' ') | Some('\t') | Some('\n') | Some('('));
        if ok { self.cursor += kw.len(); }
        ok
    }

    fn parse_node(&mut self) -> Result<PredicateTemplate, String> {
        self.skip_ws();
        if self.peek_char() == Some('(') {
            self.parse_conjugate_or_paren()
        } else {
            self.parse_predicate()
        }
    }

    fn parse_conjugate_or_paren(&mut self) -> Result<PredicateTemplate, String> {
        self.consume_char('(')?;
        let first = self.parse_node()?;
        self.skip_ws();
        let kind = if self.try_consume_keyword("AND") {
            Some(ConjugateType::And)
        } else if self.try_consume_keyword("OR") {
            Some(ConjugateType::Or)
        } else { None };
        match kind {
            None => {
                self.skip_ws();
                self.consume_char(')')?;
                Ok(first)
            }
            Some(k) => {
                let mut children = vec![first];
                self.skip_ws();
                children.push(self.parse_node()?);
                let kw = match k {
                    ConjugateType::And => "AND",
                    ConjugateType::Or => "OR",
                    ConjugateType::Pred => unreachable!(),
                };
                loop {
                    self.skip_ws();
                    if !self.try_consume_keyword(kw) { break; }
                    self.skip_ws();
                    children.push(self.parse_node()?);
                }
                self.skip_ws();
                self.consume_char(')')?;
                Ok(PredicateTemplate::Conjugate { conjugate_type: k, children })
            }
        }
    }

    fn parse_predicate(&mut self) -> Result<PredicateTemplate, String> {
        let field = self.parse_field_ref()?;
        self.skip_ws();
        let op = self.parse_op()?;
        self.skip_ws();
        let comparands = self.parse_comparand_list()?;
        if comparands.is_empty() {
            return Err(format!("predicate has no comparands at byte {}", self.cursor));
        }
        Ok(PredicateTemplate::Predicate { field, op, comparands })
    }

    fn parse_field_ref(&mut self) -> Result<FieldRef, String> {
        if self.rest().starts_with("field[") {
            self.cursor += "field[".len();
            let start = self.cursor;
            while let Some(c) = self.peek_char() {
                if c.is_ascii_digit() { self.cursor += 1; } else { break; }
            }
            let digits = &self.input[start..self.cursor];
            if digits.is_empty() {
                return Err(format!("expected digits after 'field[' at byte {}", start));
            }
            let n: u8 = digits.parse()
                .map_err(|_| format!("field index does not fit in u8 at byte {}", start))?;
            self.consume_char(']')?;
            return Ok(FieldRef::Index(n));
        }
        let start = self.cursor;
        while let Some(c) = self.peek_char() {
            if c.is_whitespace() || c == '(' || c == ')' { break; }
            self.cursor += c.len_utf8();
        }
        if self.cursor == start {
            return Err(format!("expected field name at byte {}", start));
        }
        Ok(FieldRef::Named(self.input[start..self.cursor].to_string()))
    }

    fn parse_op(&mut self) -> Result<OpType, String> {
        if self.try_consume_literal("!=") { return Ok(OpType::Ne); }
        if self.try_consume_literal(">=") { return Ok(OpType::Ge); }
        if self.try_consume_literal("<=") { return Ok(OpType::Le); }
        if self.try_consume_literal(">") { return Ok(OpType::Gt); }
        if self.try_consume_literal("<") { return Ok(OpType::Lt); }
        if self.try_consume_literal("=") { return Ok(OpType::Eq); }
        if self.try_consume_keyword("IN") { return Ok(OpType::In); }
        if self.try_consume_keyword("MATCHES") { return Ok(OpType::Matches); }
        Err(format!("expected operator at byte {}", self.cursor))
    }

    fn parse_comparand_list(&mut self) -> Result<Vec<Option<Comparand>>, String> {
        self.skip_ws();
        if self.peek_char() == Some('(') {
            self.consume_char('(')?;
            let mut out = Vec::new();
            self.skip_ws();
            if self.peek_char() == Some(')') {
                self.consume_char(')')?;
                return Ok(out);
            }
            out.push(self.parse_comparand_slot()?);
            loop {
                self.skip_ws();
                if !self.try_consume_literal(",") { break; }
                self.skip_ws();
                out.push(self.parse_comparand_slot()?);
            }
            self.skip_ws();
            self.consume_char(')')?;
            Ok(out)
        } else {
            Ok(vec![self.parse_comparand_slot()?])
        }
    }

    fn parse_comparand_slot(&mut self) -> Result<Option<Comparand>, String> {
        self.skip_ws();
        if self.peek_char() == Some('?') {
            self.cursor += 1;
            return Ok(None);
        }
        // Delegate to the strict veks-anode parser for the literal
        // forms. We do this by carving off a minimal slice that
        // ends at the next ',' or ')' boundary (respecting string
        // literals) and reusing the same character-class predicates.
        let lit_start = self.cursor;
        let mut in_string = false;
        let mut depth: i32 = 0;
        while let Some(c) = self.peek_char() {
            match c {
                '\'' => { in_string = !in_string; self.cursor += 1; }
                '(' if !in_string => { depth += 1; self.cursor += 1; }
                ')' if !in_string => {
                    if depth == 0 { break; }
                    depth -= 1; self.cursor += 1;
                }
                ',' if !in_string && depth == 0 => break,
                c if c.is_whitespace() && !in_string && depth == 0 => break,
                _ => { self.cursor += c.len_utf8(); }
            }
        }
        let lit = &self.input[lit_start..self.cursor];
        if lit.is_empty() {
            return Err(format!("expected comparand or '?' at byte {}", lit_start));
        }
        let c = parse_literal_comparand(lit)
            .map_err(|e| format!("at byte {lit_start}: {e}"))?;
        Ok(Some(c))
    }
}

/// Parse a single Display-format comparand literal (no `?`). We
/// re-derive the Comparand parser here rather than reaching into
/// veks-anode private helpers — the grammar is small enough.
fn parse_literal_comparand(s: &str) -> Result<Comparand, String> {
    let s = s.trim();
    if s == "NULL" { return Ok(Comparand::Null); }
    if s == "true" { return Ok(Comparand::Bool(true)); }
    if s == "false" { return Ok(Comparand::Bool(false)); }
    if s.starts_with("X'") && s.ends_with('\'') {
        let hex = &s[2..s.len()-1];
        if !hex.len().is_multiple_of(2) {
            return Err("odd-length hex literal".into());
        }
        let mut out = Vec::with_capacity(hex.len()/2);
        for chunk in hex.as_bytes().chunks(2) {
            let hi = decode_hex(chunk[0]).ok_or("non-hex character")?;
            let lo = decode_hex(chunk[1]).ok_or("non-hex character")?;
            out.push((hi << 4) | lo);
        }
        return Ok(Comparand::Bytes(out));
    }
    if s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2 {
        return Ok(Comparand::Text(s[1..s.len()-1].to_string()));
    }
    // Numeric
    if s.contains('.') || s.contains('e') || s.contains('E') {
        let v: f64 = s.parse().map_err(|_| format!("invalid float: {s:?}"))?;
        return Ok(Comparand::Float(v));
    }
    let v: i64 = s.parse().map_err(|_| format!("invalid integer: {s:?}"))?;
    Ok(Comparand::Int(v))
}

fn decode_hex(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_concrete_template_round_trips_via_display() {
        let template_str = "age >= 18";
        let t = parse_template(template_str).unwrap();
        match t {
            PredicateTemplate::Predicate { field, op, comparands } => {
                assert_eq!(field, FieldRef::Named("age".into()));
                assert_eq!(op, OpType::Ge);
                assert_eq!(comparands, vec![Some(Comparand::Int(18))]);
            }
            _ => panic!("expected predicate"),
        }
    }

    #[test]
    fn parse_placeholder() {
        let t = parse_template("age >= ?").unwrap();
        match t {
            PredicateTemplate::Predicate { comparands, .. } => {
                assert_eq!(comparands, vec![None]);
            }
            _ => panic!("expected predicate"),
        }
    }

    #[test]
    fn parse_conjugate_mixed() {
        let t = parse_template("(age >= ? AND name MATCHES ?)").unwrap();
        match t {
            PredicateTemplate::Conjugate { conjugate_type, children } => {
                assert_eq!(conjugate_type, ConjugateType::And);
                assert_eq!(children.len(), 2);
                assert!(matches!(children[0], PredicateTemplate::Predicate { .. }));
                assert!(matches!(children[1], PredicateTemplate::Predicate { .. }));
            }
            _ => panic!("expected AND conjugate"),
        }
    }

    #[test]
    fn parse_pinned_literal_text() {
        let t = parse_template("name = 'alice'").unwrap();
        match t {
            PredicateTemplate::Predicate { comparands, .. } => {
                assert_eq!(comparands, vec![Some(Comparand::Text("alice".into()))]);
            }
            _ => panic!("expected predicate"),
        }
    }

    /// Writing a template and reading it back is the identity, for
    /// open slots, pinned literals, lists and nesting alike — including
    /// a pinned text that itself says NULL, which a textual substitution
    /// of `?` for `NULL` would have turned into a slot.
    #[test]
    fn display_round_trips_through_the_parser() {
        for text in [
            "age >= ?",
            "name = 'NULL'",
            "name = NULL",
            "topic IN (?, ?, 'x')",
            "(age >= ? AND name MATCHES ?)",
            "((a = ? OR b = 2) AND c < 1.5)",
        ] {
            let t = parse_template(text).unwrap();
            assert_eq!(t.to_string(), text);
            assert_eq!(parse_template(&t.to_string()).unwrap(), t);
        }
    }

    #[test]
    fn of_opens_every_slot_and_fill_closes_them() {
        let p = crate::pnode::from_display::from_display("(year >= 2001 AND topic IN ('a', 'b'))").unwrap();
        let t = PredicateTemplate::of(&p);
        assert_eq!(t.open_slots(), 3);
        let mut next = 0i64;
        let filled = t
            .fill(&mut |_, _| {
                next += 1;
                Ok::<_, String>(Comparand::Int(next))
            })
            .unwrap();
        assert_eq!(filled.to_string(), "(year >= 1 AND topic IN (2, 3))");
    }
}
