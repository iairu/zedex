//! Long texts, in blocks.
//!
//! A [`Chunk`] of 128 bytes takes 264 in the tree: its text, four bitmaps and its summary. That
//! makes small texts fast, and a file of 200 MB more than 400 MB. So the text of a large file is
//! put into the tree in blocks of [`BLOCK`] bytes, each a chunk without bitmaps. To find a place in
//! one, its text is gone through in windows of the size of a usual chunk, whose bitmaps are made
//! on the way.
//!
//! What an edit leaves of a block shares its text. What is typed or pasted comes in usual chunks.

use crate::{
    ChunkSummary, TextDimension,
    chunk::{Chunk, ChunkSlice, MAX_BASE},
};
use std::{cmp::Ordering, ops::Range, sync::Arc};
use sum_tree::{Bias, SeekTarget};

/// Texts from this length on are put into blocks.
#[cfg(not(all(test, not(rust_analyzer))))]
pub(crate) const LARGE: usize = 4 * 1024 * 1024;
#[cfg(all(test, not(rust_analyzer)))]
pub(crate) const LARGE: usize = 48;

/// The length of a block: a page, less what the allocation of an `Arc` takes.
#[cfg(not(all(test, not(rust_analyzer))))]
const BLOCK: usize = 4096 - 32;
#[cfg(all(test, not(rust_analyzer)))]
const BLOCK: usize = 61;

/// A part of a block smaller than one in this many gets a text of its own, so that a few words
/// don't keep all of a block.
const SHARE: usize = 4;

/// A stretch of text longer than a usual chunk. It is never shorter than that.
#[derive(Clone)]
pub(crate) struct Block {
    data: Arc<str>,
    start: u32,
    len: u32,
}

impl std::fmt::Debug for Block {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.text(), f)
    }
}

impl Block {
    pub fn new(text: &str) -> Self {
        debug_assert!(text.len() > MAX_BASE);
        Self {
            data: text.into(),
            start: 0,
            len: text.len() as u32,
        }
    }

    #[inline(always)]
    pub fn text(&self) -> &str {
        let start = self.start as usize;
        &self.data[start..start + self.len as usize]
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    /// `range` of it, which is longer than a usual chunk and of char boundaries.
    pub fn slice(&self, range: Range<usize>) -> Self {
        if range.len() < self.data.len() / SHARE {
            return Self::new(&self.text()[range]);
        }
        debug_assert!(range.len() > MAX_BASE);
        debug_assert!(self.text().get(range.clone()).is_some());
        Self {
            data: self.data.clone(),
            start: self.start + range.start as u32,
            len: range.len() as u32,
        }
    }
}

/// The pieces of `text` that become blocks, and what is left at its end.
pub(crate) fn pieces(mut text: &str) -> (Vec<&str>, &str) {
    let mut pieces = Vec::with_capacity(text.len() / (BLOCK - 3) + 1);
    while text.len() > MAX_BASE {
        let (piece, rest) = text.split_at(text.floor_char_boundary(BLOCK));
        pieces.push(piece);
        text = rest;
    }
    (pieces, text)
}

/// `text` in stretches with bitmaps.
pub(crate) struct Windows<'a>(pub &'a str);

impl<'a> Iterator for Windows<'a> {
    type Item = ChunkSlice<'a>;

    #[inline]
    fn next(&mut self) -> Option<ChunkSlice<'a>> {
        if self.0.is_empty() {
            return None;
        }
        let (window, rest) = self.0.split_at(self.0.floor_char_boundary(MAX_BASE));
        self.0 = rest;
        Some(ChunkSlice::new(window))
    }
}

/// What `D` is of `text`, by its windows.
pub(crate) fn measure<D: TextDimension>(text: &str) -> D {
    let mut sum = D::default();
    for window in Windows(text) {
        sum.add_assign(&D::from_chunk(window));
    }
    sum
}

impl Chunk {
    /// The part of the chunk that `target` is in, as [`sum_tree::SumTree::find`] would find it if
    /// the windows of a block were chunks of the tree. `start` is where the chunk starts, and is
    /// moved to the start of the part.
    #[inline]
    pub(crate) fn window<'a, D, T>(
        &'a self,
        start: &mut D,
        target: &T,
        bias: Bias,
    ) -> ChunkSlice<'a>
    where
        D: TextDimension,
        T: SeekTarget<'a, ChunkSummary, D>,
    {
        match self.block() {
            None => self.as_slice(),
            Some(block) => window(block.text(), start, target, bias),
        }
    }
}

/// Stretches that are gone past as a whole, before the windows.
const STRIDE: usize = 4 * MAX_BASE;

fn window<'a, D, T>(mut text: &'a str, start: &mut D, target: &T, bias: Bias) -> ChunkSlice<'a>
where
    D: TextDimension,
    T: SeekTarget<'a, ChunkSummary, D>,
{
    let is_past = |end: &D| match target.cmp(end, ()) {
        Ordering::Greater => true,
        Ordering::Equal => bias == Bias::Right,
        Ordering::Less => false,
    };
    while text.len() > STRIDE {
        let (stride, rest) = text.split_at(text.floor_char_boundary(STRIDE));
        let mut end = *start;
        end.add_assign(&D::from_text(stride));
        if !is_past(&end) {
            break;
        }
        *start = end;
        text = rest;
    }
    let mut windows = Windows(text);
    loop {
        let Some(window) = windows.next() else {
            return ChunkSlice::new("");
        };
        if windows.0.is_empty() {
            return window;
        }
        let mut end = *start;
        end.add_assign(&D::from_chunk(window));
        if !is_past(&end) {
            return window;
        }
        *start = end;
    }
}

// Counting in short stretches, in bytes, is what the compiler makes vector instructions of.
fn count(text: &str, is: impl Fn(u8) -> bool + Copy) -> usize {
    text.as_bytes()
        .chunks(128)
        .map(|c| c.iter().map(|&b| is(b) as u8).sum::<u8>() as usize)
        .sum()
}

pub(crate) fn count_newlines(text: &str) -> usize {
    count(text, |b| b == b'\n')
}

pub(crate) fn count_chars(text: &str) -> usize {
    count(text, |b| (b as i8) >= -0x40)
}

/// Characters of four bytes are two UTF-16 code units.
pub(crate) fn count_utf16(text: &str) -> usize {
    count(text, |b| (b as i8) >= -0x40) + count(text, |b| b >= 240)
}

/// The text after the last line break.
pub(crate) fn last_line(text: &str) -> &str {
    let bytes = text.as_bytes();
    let start = bytes
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |ix| ix + 1);
    &text[start..]
}
