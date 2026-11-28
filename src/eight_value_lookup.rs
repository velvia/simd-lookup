//! SIMD-accelerated lookup for finding positions in small u32 tables
//!
//! This module provides efficient position lookup for checking if a u32 value
//! exists in a table of up to 8 u32 values, returning the position (0-7) if found
//! or -1 if not found.

use wide::u32x8;

/// SIMD-accelerated position lookup for finding a u32 value in a table of up to 8 values
///
/// This is optimized for the common pattern of finding the index/position of a value
/// in a small lookup table, which is more useful than simple membership testing.
pub struct EightValueLookup {
    table: u32x8,
    count: usize, // Number of actual values (≤ 8)
}

impl EightValueLookup {
    /// Create a new position lookup table from a slice of u32 values
    ///
    /// # Panics
    /// Panics if more than 8 values are provided
    pub fn new(values: &[u32]) -> Self {
        assert!(
            values.len() <= 8,
            "EightValueLookup supports at most 8 values"
        );

        let mut array = [0u32; 8];
        array[..values.len()].copy_from_slice(values);

        Self {
            table: u32x8::from(array),
            count: values.len(),
        }
    }

    /// Find the position of a u32 value in the lookup table
    /// Returns the position (0-7) if found, or -1 if not found
    #[inline]
    pub fn find_position(&self, value: u32) -> i32 {
        if self.count == 0 {
            return -1;
        }

        let eq_mask = self.table.simd_eq(u32x8::splat(value)).to_bitmask();
        let valid_mask = (1u32 << self.count) - 1;
        let masked = eq_mask & valid_mask;
        if masked == 0 {
            -1
        } else {
            masked.trailing_zeros() as i32
        }
    }

    /// Find positions for multiple values at once using SIMD
    /// Returns an array of positions where each element is the position (0-7) or -1
    #[inline]
    pub fn find_positions_batch(&self, values: u32x8) -> [i32; 8] {
        if self.count == 0 {
            return [-1; 8];
        }

        let table_values = self.table.to_array();
        let mut result = [-1i32; 8];

        for (table_pos, &table_val) in table_values[..self.count].iter().enumerate() {
            let mut mask = values.simd_eq(u32x8::splat(table_val)).to_bitmask();
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                if result[lane] == -1 {
                    result[lane] = table_pos as i32;
                }
                mask &= mask - 1;
            }
        }

        result
    }

    /// Get the number of values in the lookup table
    pub fn len(&self) -> usize {
        self.count
    }

    /// Check if the lookup table is empty
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Get the underlying table as an array (includes padding zeros)
    pub fn as_array(&self) -> [u32; 8] {
        self.table.to_array()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_position_lookup() {
        let lookup = EightValueLookup::new(&[10, 20, 30, 40]);

        assert_eq!(lookup.find_position(10), 0);
        assert_eq!(lookup.find_position(20), 1);
        assert_eq!(lookup.find_position(30), 2);
        assert_eq!(lookup.find_position(40), 3);
        assert_eq!(lookup.find_position(0), -1); // padding zeros must not match
        assert_eq!(lookup.find_position(5), -1);
        assert_eq!(lookup.find_position(50), -1);
    }

    #[test]
    fn test_full_table() {
        let lookup = EightValueLookup::new(&[1, 2, 3, 4, 5, 6, 7, 8]);

        for i in 1..=8 {
            assert_eq!(lookup.find_position(i), (i - 1) as i32);
        }

        assert_eq!(lookup.find_position(0), -1);
        assert_eq!(lookup.find_position(9), -1);
    }

    #[test]
    fn test_empty_table() {
        let lookup = EightValueLookup::new(&[]);

        assert_eq!(lookup.find_position(0), -1);
        assert_eq!(lookup.find_position(1), -1);
        assert!(lookup.is_empty());
        assert_eq!(lookup.len(), 0);
    }

    #[test]
    fn test_single_value() {
        let lookup = EightValueLookup::new(&[42]);

        assert_eq!(lookup.find_position(42), 0);
        assert_eq!(lookup.find_position(41), -1);
        assert_eq!(lookup.find_position(43), -1);
        assert_eq!(lookup.len(), 1);
    }

    #[test]
    fn test_batch_position_lookup() {
        let lookup = EightValueLookup::new(&[10, 20, 30, 40, 50]);

        let test_values = u32x8::from([10, 15, 20, 25, 30, 35, 40, 45]);
        let results = lookup.find_positions_batch(test_values);

        let expected = [0, -1, 1, -1, 2, -1, 3, -1];
        assert_eq!(results, expected);
    }

    #[test]
    fn test_duplicates_return_first_position() {
        let lookup = EightValueLookup::new(&[10, 20, 10, 30, 20]);

        // Should return the first occurrence
        assert_eq!(lookup.find_position(10), 0);
        assert_eq!(lookup.find_position(20), 1);
        assert_eq!(lookup.find_position(30), 3);
    }

    #[test]
    fn test_large_values() {
        let lookup = EightValueLookup::new(&[
            u32::MAX - 7,
            u32::MAX - 5,
            u32::MAX - 3,
            u32::MAX - 1,
            u32::MAX,
        ]);

        assert_eq!(lookup.find_position(u32::MAX), 4);
        assert_eq!(lookup.find_position(u32::MAX - 1), 3);
        assert_eq!(lookup.find_position(u32::MAX - 3), 2);
        assert_eq!(lookup.find_position(u32::MAX - 5), 1);
        assert_eq!(lookup.find_position(u32::MAX - 7), 0);

        assert_eq!(lookup.find_position(u32::MAX - 2), -1);
        assert_eq!(lookup.find_position(u32::MAX - 4), -1);
    }

    #[test]
    fn test_batch_vs_single_consistency() {
        let lookup = EightValueLookup::new(&[5, 15, 25, 35, 45, 55, 65, 75]);

        let test_values = u32x8::from([5, 10, 15, 20, 25, 30, 35, 40]);
        let batch_results = lookup.find_positions_batch(test_values);

        let test_array = test_values.to_array();
        for (i, &test_val) in test_array.iter().enumerate() {
            let single_result = lookup.find_position(test_val);
            assert_eq!(
                batch_results[i], single_result,
                "Mismatch for value {} at index {}: batch={}, single={}",
                test_val, i, batch_results[i], single_result
            );
        }
    }

    #[test]
    #[should_panic(expected = "EightValueLookup supports at most 8 values")]
    fn test_too_many_values() {
        EightValueLookup::new(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn test_as_array() {
        let lookup = EightValueLookup::new(&[10, 20, 30]);
        let array = lookup.as_array();

        assert_eq!(array[0], 10);
        assert_eq!(array[1], 20);
        assert_eq!(array[2], 30);
        // Remaining elements should be 0 (padding)
        for i in 3..8 {
            assert_eq!(array[i], 0);
        }
    }
}
