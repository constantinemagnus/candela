//! Sequential stand-in for the subset of `rayon` that Candela's decoders use.
//!
//! Single-threaded targets such as `wasm32-wasip3` cannot run `rayon-core`'s
//! thread pool, so `Cargo.toml` renames this crate to `rayon` there. Upstream
//! decoder files then compile unchanged, and every "parallel" iterator runs on
//! the calling thread in source order.
//!
//! INVARIANT: method names and signatures mirror `rayon` 1.x for the calls the
//! decoders make. Native builds compile the same call sites against real
//! `rayon`, so a call this crate accepts but `rayon` rejects (or vice versa)
//! fails one of the two CI targets instead of diverging silently.

#![forbid(unsafe_code)]

/// Number of worker threads, always one: work runs on the calling thread.
#[must_use]
pub const fn current_num_threads() -> usize {
    1
}

pub mod iter {
    //! Sequential counterparts of `rayon::iter`.

    /// A "parallel" iterator that runs a standard iterator in order.
    ///
    /// It deliberately does not implement [`Iterator`], so the adaptors below
    /// never collide with the standard ones of the same name.
    #[derive(Clone, Debug)]
    #[must_use = "iterators do nothing unless consumed"]
    pub struct Seq<I>(I);

    impl<I: Iterator> Seq<I> {
        /// Wraps a standard iterator.
        pub const fn new(iter: I) -> Self {
            Self(iter)
        }

        /// Unwraps the standard iterator.
        pub fn into_inner(self) -> I {
            self.0
        }
    }

    /// Fallible results accepted by `try_*` combinators: the stable subset of
    /// `std::ops::Try` that rayon's bounds express.
    pub trait Try: Sized {
        /// The success value.
        type Output;
        /// The early-exit value.
        type Residual;

        /// Wraps a success value.
        fn from_output(output: Self::Output) -> Self;
        /// Rebuilds an early exit.
        fn from_residual(residual: Self::Residual) -> Self;
        /// Splits into a success value or an early exit.
        ///
        /// # Errors
        ///
        /// Returns the residual of an early exit.
        fn branch(self) -> Result<Self::Output, Self::Residual>;
    }

    impl<T, E> Try for Result<T, E> {
        type Output = T;
        type Residual = E;

        fn from_output(output: T) -> Self {
            Ok(output)
        }

        fn from_residual(residual: E) -> Self {
            Err(residual)
        }

        fn branch(self) -> Result<T, E> {
            self
        }
    }

    impl<T> Try for Option<T> {
        type Output = T;
        type Residual = ();

        fn from_output(output: T) -> Self {
            Some(output)
        }

        fn from_residual((): ()) -> Self {
            None
        }

        fn branch(self) -> Result<T, ()> {
            self.ok_or(())
        }
    }

    /// Sequential counterpart of `rayon::iter::ParallelIterator`.
    pub trait ParallelIterator: Sized {
        /// The type of item produced.
        type Item;
        /// The standard iterator that does the work.
        type Iter: Iterator<Item = Self::Item>;

        /// Converts into the standard iterator.
        fn into_seq(self) -> Self::Iter;

        /// Applies `op` to each item.
        fn map<R, F>(self, op: F) -> Seq<std::iter::Map<Self::Iter, F>>
        where
            F: Fn(Self::Item) -> R,
        {
            Seq(self.into_seq().map(op))
        }

        /// Keeps the items for which `predicate` holds.
        fn filter<P>(self, predicate: P) -> Seq<std::iter::Filter<Self::Iter, P>>
        where
            P: Fn(&Self::Item) -> bool,
        {
            Seq(self.into_seq().filter(predicate))
        }

        /// Applies `op` to each item.
        fn for_each<F>(self, op: F)
        where
            F: Fn(Self::Item),
        {
            self.into_seq().for_each(op);
        }

        /// Applies `op` to each item, stopping at the first early exit.
        fn try_for_each<F, R>(self, op: F) -> R
        where
            F: Fn(Self::Item) -> R,
            R: Try<Output = ()>,
        {
            for item in self.into_seq() {
                if let Err(residual) = op(item).branch() {
                    return R::from_residual(residual);
                }
            }
            R::from_output(())
        }

        /// Folds every item with `op`, starting from `identity()`.
        fn reduce<ID, F>(self, identity: ID, op: F) -> Self::Item
        where
            ID: Fn() -> Self::Item,
            F: Fn(Self::Item, Self::Item) -> Self::Item,
        {
            self.into_seq().fold(identity(), op)
        }

        /// Folds every success value with `op`, starting from `identity()` and
        /// stopping at the first early exit of an item or of `op`.
        fn try_reduce<T, ID, F>(self, identity: ID, op: F) -> Self::Item
        where
            Self::Item: Try<Output = T>,
            ID: Fn() -> T,
            F: Fn(T, T) -> Self::Item,
        {
            let mut accumulator = identity();
            for item in self.into_seq() {
                let value = match item.branch() {
                    Ok(value) => value,
                    Err(residual) => return Self::Item::from_residual(residual),
                };
                accumulator = match op(accumulator, value).branch() {
                    Ok(value) => value,
                    Err(residual) => return Self::Item::from_residual(residual),
                };
            }
            Self::Item::from_output(accumulator)
        }

        /// Collects every item, like [`Iterator::collect`].
        fn collect<C>(self) -> C
        where
            C: FromIterator<Self::Item>,
        {
            self.into_seq().collect()
        }

        /// Sums every item.
        fn sum<S>(self) -> S
        where
            S: std::iter::Sum<Self::Item>,
        {
            self.into_seq().sum()
        }

        /// Counts the items.
        fn count(self) -> usize {
            self.into_seq().count()
        }
    }

    /// Sequential counterpart of `rayon::iter::IndexedParallelIterator`.
    pub trait IndexedParallelIterator: ParallelIterator {
        /// Pairs each item with its index.
        fn enumerate(self) -> Seq<std::iter::Enumerate<Self::Iter>> {
            Seq(self.into_seq().enumerate())
        }

        /// Pairs items with those of `other`, stopping at the shorter one.
        fn zip<Z>(
            self,
            other: Z,
        ) -> Seq<std::iter::Zip<Self::Iter, <Z::Iter as ParallelIterator>::Iter>>
        where
            Z: IntoParallelIterator,
            Z::Iter: IndexedParallelIterator,
        {
            Seq(self.into_seq().zip(other.into_par_iter().into_seq()))
        }
    }

    impl<I: Iterator> ParallelIterator for Seq<I> {
        type Item = I::Item;
        type Iter = I;

        fn into_seq(self) -> I {
            self.0
        }
    }

    impl<I: ExactSizeIterator> IndexedParallelIterator for Seq<I> {}

    /// Sequential counterpart of `rayon::iter::IntoParallelIterator`.
    pub trait IntoParallelIterator {
        /// The resulting "parallel" iterator.
        type Iter: ParallelIterator<Item = Self::Item>;
        /// The type of item produced.
        type Item;

        /// Converts into a "parallel" iterator.
        fn into_par_iter(self) -> Self::Iter;
    }

    impl<T: IntoIterator> IntoParallelIterator for T {
        type Iter = Seq<T::IntoIter>;
        type Item = T::Item;

        fn into_par_iter(self) -> Self::Iter {
            Seq(self.into_iter())
        }
    }

    impl<I: Iterator> IntoParallelIterator for Seq<I> {
        type Iter = Self;
        type Item = I::Item;

        fn into_par_iter(self) -> Self {
            self
        }
    }

    /// Sequential counterpart of `rayon::iter::IntoParallelRefIterator`.
    pub trait IntoParallelRefIterator<'data> {
        /// The resulting "parallel" iterator.
        type Iter: ParallelIterator<Item = Self::Item>;
        /// The type of item produced.
        type Item: 'data;

        /// Iterates over shared references.
        fn par_iter(&'data self) -> Self::Iter;
    }

    impl<'data, T: ?Sized + 'data> IntoParallelRefIterator<'data> for T
    where
        &'data T: IntoIterator,
    {
        type Iter = Seq<<&'data T as IntoIterator>::IntoIter>;
        type Item = <&'data T as IntoIterator>::Item;

        fn par_iter(&'data self) -> Self::Iter {
            Seq(self.into_iter())
        }
    }

    /// Sequential counterpart of `rayon::iter::IntoParallelRefMutIterator`.
    pub trait IntoParallelRefMutIterator<'data> {
        /// The resulting "parallel" iterator.
        type Iter: ParallelIterator<Item = Self::Item>;
        /// The type of item produced.
        type Item: 'data;

        /// Iterates over exclusive references.
        fn par_iter_mut(&'data mut self) -> Self::Iter;
    }

    impl<'data, T: ?Sized + 'data> IntoParallelRefMutIterator<'data> for T
    where
        &'data mut T: IntoIterator,
    {
        type Iter = Seq<<&'data mut T as IntoIterator>::IntoIter>;
        type Item = <&'data mut T as IntoIterator>::Item;

        fn par_iter_mut(&'data mut self) -> Self::Iter {
            Seq(self.into_iter())
        }
    }
}

pub mod slice {
    //! Sequential counterparts of `rayon::slice`.

    use crate::iter::Seq;

    /// Sequential counterpart of `rayon::slice::ParallelSlice`.
    pub trait ParallelSlice<T: Sync> {
        /// The slice itself.
        fn as_parallel_slice(&self) -> &[T];

        /// Iterates over chunks of `chunk_size` elements, the last one shorter.
        ///
        /// # Panics
        ///
        /// Panics if `chunk_size` is zero, like `rayon`.
        fn par_chunks(&self, chunk_size: usize) -> Seq<std::slice::Chunks<'_, T>> {
            Seq::new(self.as_parallel_slice().chunks(chunk_size))
        }

        /// Iterates over chunks of exactly `chunk_size` elements, skipping the
        /// remainder.
        ///
        /// # Panics
        ///
        /// Panics if `chunk_size` is zero, like `rayon`.
        fn par_chunks_exact(&self, chunk_size: usize) -> Seq<std::slice::ChunksExact<'_, T>> {
            Seq::new(self.as_parallel_slice().chunks_exact(chunk_size))
        }
    }

    impl<T: Sync> ParallelSlice<T> for [T] {
        fn as_parallel_slice(&self) -> &[T] {
            self
        }
    }

    /// Sequential counterpart of `rayon::slice::ParallelSliceMut`.
    pub trait ParallelSliceMut<T: Send> {
        /// The slice itself.
        fn as_parallel_slice_mut(&mut self) -> &mut [T];

        /// Iterates over mutable chunks of `chunk_size` elements, the last one
        /// shorter.
        ///
        /// # Panics
        ///
        /// Panics if `chunk_size` is zero, like `rayon`.
        fn par_chunks_mut(&mut self, chunk_size: usize) -> Seq<std::slice::ChunksMut<'_, T>> {
            Seq::new(self.as_parallel_slice_mut().chunks_mut(chunk_size))
        }

        /// Iterates over mutable chunks of exactly `chunk_size` elements,
        /// skipping the remainder.
        ///
        /// # Panics
        ///
        /// Panics if `chunk_size` is zero, like `rayon`.
        fn par_chunks_exact_mut(
            &mut self,
            chunk_size: usize,
        ) -> Seq<std::slice::ChunksExactMut<'_, T>> {
            Seq::new(self.as_parallel_slice_mut().chunks_exact_mut(chunk_size))
        }
    }

    impl<T: Send> ParallelSliceMut<T> for [T] {
        fn as_parallel_slice_mut(&mut self) -> &mut [T] {
            self
        }
    }
}

pub mod prelude {
    //! Sequential counterpart of `rayon::prelude`.

    pub use crate::iter::{
        IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
        IntoParallelRefMutIterator, ParallelIterator,
    };
    pub use crate::slice::{ParallelSlice, ParallelSliceMut};
}

#[cfg(test)]
mod tests {
    use super::prelude::*;

    #[test]
    fn reports_one_thread() {
        assert_eq!(super::current_num_threads(), 1);
    }

    #[test]
    fn ranges_map_and_collect_in_order() {
        let squares = (0..5_u32)
            .into_par_iter()
            .map(|value| Ok::<_, ()>(value * value))
            .collect::<Result<Vec<_>, ()>>();
        assert_eq!(squares, Ok(vec![0, 1, 4, 9, 16]));
        let inclusive = (0..=u16::MAX).into_par_iter().count();
        assert_eq!(inclusive, 65_536);
    }

    #[test]
    fn try_for_each_stops_at_first_error() {
        let visited = std::cell::Cell::new(0);
        let result = (0..10_usize).into_par_iter().try_for_each(|index| {
            visited.set(visited.get() + 1);
            if index == 3 { Err(index) } else { Ok(()) }
        });
        assert_eq!(result, Err(3));
        assert_eq!(visited.get(), 4);
        let dynamic: &(dyn Fn(usize) -> Result<(), ()> + Sync) = &|_| Ok(());
        assert_eq!((0..4).into_par_iter().try_for_each(dynamic), Ok(()));
    }

    #[test]
    fn zipped_mutable_chunks_enumerate_and_try_reduce() {
        let mut samples = [1_u32; 10];
        let mut preview = [0_u32; 3];
        let total = samples
            .par_chunks_mut(4)
            .zip(preview.par_chunks_mut(1))
            .enumerate()
            .map(|(band, (samples, preview))| {
                for sample in samples.iter_mut() {
                    *sample += 1;
                }
                preview[0] = u32::try_from(band).map_err(|_| ())?;
                Ok::<_, ()>(samples.iter().sum::<u32>())
            })
            .try_reduce(|| 0, |left, right| Ok(left + right));
        assert_eq!(total, Ok(20));
        assert_eq!(samples, [2; 10]);
        assert_eq!(preview, [0, 1, 2]);
        let failed = samples
            .par_chunks(4)
            .map(|chunk| if chunk.len() < 4 { Err("short") } else { Ok(1) })
            .try_reduce(|| 0, |left, right| Ok(left + right));
        assert_eq!(failed, Err("short"));
    }

    #[test]
    fn reduce_folds_from_identity() {
        let values = [[1_u16, 2, 3, 4], [9, 0, 0, 0]];
        let max = values
            .par_iter()
            .map(|pixel| f32::from(pixel[0]))
            .reduce(|| 0.0, f32::max);
        assert!((max - 9.0).abs() < f32::EPSILON);
        let exact = [1_u8, 2, 3, 4, 5].par_chunks_exact(2).count();
        assert_eq!(exact, 2);
        let mut rows = [0_u8; 6];
        rows.par_chunks_mut(2)
            .enumerate()
            .for_each(|(row, chunk)| chunk.fill(u8::try_from(row).unwrap_or(0)));
        assert_eq!(rows, [0, 0, 1, 1, 2, 2]);
    }
}
