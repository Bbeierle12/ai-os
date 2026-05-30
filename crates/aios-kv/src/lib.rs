#![forbid(unsafe_code)]
//! Typed KV cache metadata primitives.
//!
//! These newtypes intentionally prevent mixing logical token positions, RoPE
//! positions, and physical KV block IDs.
//!
//! ```compile_fail
//! use aios_kv::{LogicalTokenPos, RopePos};
//!
//! fn require_logical_position(_pos: LogicalTokenPos) {}
//!
//! require_logical_position(RopePos::new(4));
//! ```
//!
//! ```compile_fail
//! use aios_kv::{KvBlockId, RopePos};
//!
//! fn require_rope_position(_pos: RopePos) {}
//!
//! require_rope_position(KvBlockId::new(4));
//! ```

pub const TOKENS_PER_BLOCK: u32 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LogicalTokenPos(u64);

impl LogicalTokenPos {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }

    pub const fn block_index(self) -> LogicalBlockIndex {
        LogicalBlockIndex(self.0 / TOKENS_PER_BLOCK as u64)
    }

    pub const fn offset_in_block(self) -> TokenOffsetInBlock {
        TokenOffsetInBlock((self.0 % TOKENS_PER_BLOCK as u64) as u32)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RopePos(u64);

impl RopePos {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KvBlockId(u32);

impl KvBlockId {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KvGeneration(u64);

impl KvGeneration {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvBlockState {
    Free,
    Reserved,
    Filled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvBlockMeta {
    pub block_id: KvBlockId,
    pub first_logical_pos: LogicalTokenPos,
    pub first_rope_pos: RopePos,
    pub generation: KvGeneration,
    pub state: KvBlockState,
}

impl KvBlockMeta {
    pub const fn new(
        block_id: KvBlockId,
        first_logical_pos: LogicalTokenPos,
        first_rope_pos: RopePos,
        generation: KvGeneration,
        state: KvBlockState,
    ) -> Self {
        Self {
            block_id,
            first_logical_pos,
            first_rope_pos,
            generation,
            state,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LogicalBlockIndex(u64);

impl LogicalBlockIndex {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TokenOffsetInBlock(u32);

impl TokenOffsetInBlock {
    pub const fn new(value: u32) -> Option<Self> {
        if value < TOKENS_PER_BLOCK {
            Some(Self(value))
        } else {
            None
        }
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvError {
    BlockIndexTooLarge { index: LogicalBlockIndex },
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct KvBlockTable {
    blocks: Vec<KvBlockId>,
}

impl KvBlockTable {
    pub fn new() -> Self {
        Self { blocks: Vec::new() }
    }

    pub fn push(&mut self, block_id: KvBlockId) {
        self.blocks.push(block_id);
    }

    pub fn get(&self, index: LogicalBlockIndex) -> Result<Option<KvBlockId>, KvError> {
        let numeric_index =
            usize::try_from(index.get()).map_err(|_| KvError::BlockIndexTooLarge { index })?;
        Ok(self.blocks.get(numeric_index).copied())
    }

    pub fn block_for_token(
        &self,
        pos: LogicalTokenPos,
    ) -> Result<Option<(KvBlockId, TokenOffsetInBlock)>, KvError> {
        let block = self.get(pos.block_index())?;
        Ok(block.map(|block_id| (block_id, pos.offset_in_block())))
    }

    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn require_logical_position(pos: LogicalTokenPos) -> u64 {
        pos.get()
    }

    fn require_rope_position(pos: RopePos) -> u64 {
        pos.get()
    }

    fn require_block_id(block_id: KvBlockId) -> u32 {
        block_id.get()
    }

    #[test]
    fn kv_metadata_keeps_position_concepts_separate() {
        let meta = KvBlockMeta::new(
            KvBlockId::new(3),
            LogicalTokenPos::new(128),
            RopePos::new(64),
            KvGeneration::new(2),
            KvBlockState::Reserved,
        );

        assert_eq!(require_block_id(meta.block_id), 3);
        assert_eq!(require_logical_position(meta.first_logical_pos), 128);
        assert_eq!(require_rope_position(meta.first_rope_pos), 64);
        assert_eq!(meta.generation.get(), 2);
        assert_eq!(meta.state, KvBlockState::Reserved);
    }

    #[test]
    fn position_newtypes_can_share_values_without_sharing_types() {
        let logical = LogicalTokenPos::new(16);
        let rope = RopePos::new(16);
        let block = KvBlockId::new(16);

        assert_eq!(logical.get(), rope.get());
        assert_eq!(block.get(), 16);
        assert_eq!(
            core::mem::size_of_val(&logical),
            core::mem::size_of::<u64>()
        );
        assert_eq!(core::mem::size_of_val(&rope), core::mem::size_of::<u64>());
        assert_eq!(core::mem::size_of_val(&block), core::mem::size_of::<u32>());

        // The typed helper functions above intentionally accept only one newtype each.
        // Passing `rope` where `logical` is required, or `block` where `rope` is
        // required, is a compile-time type error.
        assert_eq!(require_logical_position(logical), 16);
        assert_eq!(require_rope_position(rope), 16);
        assert_eq!(require_block_id(block), 16);
    }

    #[test]
    fn logical_positions_map_to_sixteen_token_blocks() {
        let cases = [
            (0, 0, 0),
            (15, 0, 15),
            (16, 1, 0),
            (17, 1, 1),
            (31, 1, 15),
            (32, 2, 0),
        ];

        for (position, block_index, offset) in cases {
            let position = LogicalTokenPos::new(position);
            assert_eq!(position.block_index().get(), block_index);
            assert_eq!(position.offset_in_block().get(), offset);
        }
    }

    #[test]
    fn token_offset_rejects_values_outside_block() {
        assert_eq!(TokenOffsetInBlock::new(0), Some(TokenOffsetInBlock(0)));
        assert_eq!(
            TokenOffsetInBlock::new(TOKENS_PER_BLOCK - 1),
            Some(TokenOffsetInBlock(TOKENS_PER_BLOCK - 1))
        );
        assert_eq!(TokenOffsetInBlock::new(TOKENS_PER_BLOCK), None);
    }

    #[test]
    fn block_table_maps_logical_blocks_to_physical_blocks() {
        let mut table = KvBlockTable::new();
        table.push(KvBlockId::new(7));
        table.push(KvBlockId::new(9));

        assert_eq!(
            table.block_for_token(LogicalTokenPos::new(15)),
            Ok(Some((KvBlockId::new(7), TokenOffsetInBlock(15))))
        );
        assert_eq!(
            table.block_for_token(LogicalTokenPos::new(16)),
            Ok(Some((KvBlockId::new(9), TokenOffsetInBlock(0))))
        );
        assert_eq!(table.block_for_token(LogicalTokenPos::new(32)), Ok(None));
    }
}
