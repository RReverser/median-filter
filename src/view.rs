use std::cmp::{max, min};
use std::marker::PhantomData;
use std::ops::Range;
use std::ptr::NonNull;

/// Borrows a rectangle of a row-major image, each row of which is a slice.
#[derive(Clone, Copy)]
pub struct View<'a, T> {
    /// The image's pixels from the rectangle's first one on: empty without
    /// rows, and otherwise at least `(rows - 1) * stride + reach` long, with
    /// `cols <= stride` and `cols <= reach`. Every row below `rows`
    /// therefore lies within it.
    data: &'a [T],
    /// Distance in `data` between the starts of consecutive rows.
    stride: usize,
    /// How far `row_run` may read from the start of any row: past the row
    /// into the image's next rows, and past the last row into spare pixels.
    reach: usize,
    pub rows: usize,
    pub cols: usize,
}

impl<'a, T: Copy> View<'a, T> {
    /// Views all of `data` as rows of `cols` pixels.
    pub fn new(data: &'a [T], cols: usize) -> Self {
        let rows = data.len() / cols;
        Self {
            data: &data[..rows * cols],
            stride: cols,
            reach: cols,
            rows,
            cols,
        }
    }

    /// Views `data` as `rows` rows of `cols` pixels, with what follows them
    /// spare, for `row_run`.
    pub const fn with_spare(data: &'a [T], cols: usize, rows: usize) -> Self {
        let spare = data
            .len()
            .checked_sub(rows * cols)
            .expect("rows past the data");
        Self {
            data,
            stride: cols,
            // Without rows, `row_run` reads nothing.
            reach: if rows == 0 { 0 } else { cols + spare },
            rows,
            cols,
        }
    }

    /// Returns `len` pixels from column `start` of row `y`, which may run on
    /// past the row into the image's next ones, and past the last row into
    /// the spare pixels the view was made with.
    ///
    /// Checked against how far a run may reach, a value at hand, rather
    /// than against the data's length, which is the costlier check, as it
    /// is called for every span of every row's count update.
    pub fn row_run(self, y: usize, start: usize, len: usize) -> &'a [T] {
        assert!(y < self.rows && start <= self.reach && len <= self.reach - start);
        // SAFETY: `data` holds `reach` pixels from the start of every row
        // below `rows`.
        let start = y * self.stride + start;
        unsafe { self.data.get_unchecked(start..start + len) }
    }

    /// Returns row `y` of the rectangle.
    pub fn row(self, y: usize) -> &'a [T] {
        assert!(y < self.rows);
        let start = y * self.stride;
        // SAFETY: `data` holds every row below `rows` in full.
        unsafe { self.data.get_unchecked(start..start + self.cols) }
    }

    /// Iterates over the rectangle's rows from top to bottom.
    pub fn rows(self) -> impl ExactSizeIterator<Item = &'a [T]> {
        (0..self.rows).map(move |y| self.row(y))
    }

    /// Narrows the view to the given rows and columns.
    pub fn sub(self, rows: Range<usize>, cols: Range<usize>) -> Self {
        assert!(rows.start <= rows.end);
        assert!(rows.end <= self.rows);
        assert!(cols.start <= cols.end);
        assert!(cols.end <= self.cols);
        let start = rows.start * self.stride + cols.start;
        // Keeps what follows the rows too, for `row_run`; a view without
        // rows keeps nothing, as it may start past the end.
        let data = if rows.is_empty() {
            &[]
        } else {
            &self.data[start..]
        };
        Self {
            data,
            stride: self.stride,
            // `data` lost `cols.start` pixels from the start of each row.
            reach: self.reach - cols.start,
            rows: rows.len(),
            cols: cols.len(),
        }
    }

    /// Iterates over every run of `rows` consecutive rows, from top to bottom.
    pub fn row_windows(self, rows: usize) -> impl Iterator<Item = Self> {
        (rows..=self.rows).map(move |end| self.sub(end - rows..end, 0..self.cols))
    }
}

/// A rectangle of an image surrounded by a border of zeros, as if the image
/// had been copied into the middle of a larger zeroed one.
///
/// Positions are those in that larger image.
#[derive(Clone, Copy)]
pub struct PaddedView<'a, T> {
    image: View<'a, T>,
    /// Width of the zero border on every side.
    border: usize,
    top: usize,
    left: usize,
    pub rows: usize,
    pub cols: usize,
}

/// A row of a `PaddedView`: `before` zeros, then pixels of the image, then
/// zeros up to the rectangle's width.
#[derive(Clone, Copy)]
pub struct PaddedRow<'a, T> {
    pub before: usize,
    pub pixels: &'a [T],
}

impl<'a, T: Copy> PaddedView<'a, T> {
    /// Views all of `image` with a border of `border` zeros.
    pub const fn new(image: View<'a, T>, border: usize) -> Self {
        Self {
            image,
            border,
            top: 0,
            left: 0,
            rows: image.rows + 2 * border,
            cols: image.cols + 2 * border,
        }
    }

    /// Narrows the view to the given rows and columns.
    pub fn sub(self, rows: Range<usize>, cols: Range<usize>) -> Self {
        assert!(rows.start <= rows.end);
        assert!(rows.end <= self.rows);
        assert!(cols.start <= cols.end);
        assert!(cols.end <= self.cols);
        Self {
            top: self.top + rows.start,
            left: self.left + cols.start,
            rows: rows.len(),
            cols: cols.len(),
            ..self
        }
    }

    /// How many of the rectangle's pixels lie in the image; the rest are the
    /// border's zeros.
    ///
    /// Counted from the rectangle's position rather than over its rows,
    /// which leaves the compiler a loop of row bounds checks to vectorise.
    pub fn image_pixels(self) -> usize {
        // How much of `start..start + len` lies in the image's `extent`.
        let overlap = |start: usize, len: usize, extent: usize| {
            let image = self.border..self.border + extent;
            min(start + len, image.end).saturating_sub(max(start, image.start))
        };
        overlap(self.top, self.rows, self.image.rows)
            * overlap(self.left, self.cols, self.image.cols)
    }

    /// Splits the rectangle into its rows above the image, those that cross
    /// it, and those below.
    pub fn split(self) -> PaddedRows<'a, T> {
        // How much of `start..start + len` lies in the image's `extent`, as
        // a range of the image's own positions.
        let overlap = |start: usize, len: usize, extent: usize| {
            let first = max(start, self.border);
            let end = min(start + len, self.border + extent);
            (first < end).then(|| first - self.border..end - self.border)
        };
        let rows = overlap(self.top, self.rows, self.image.rows);
        let cols = overlap(self.left, self.cols, self.image.cols);
        // Without any, every row is above the image, and every pixel before.
        let (above, rows) = rows.map_or((self.rows, 0..0), |rows| {
            (rows.start + self.border - self.top, rows)
        });
        let (before, cols) = cols.map_or((self.cols, 0..0), |cols| {
            (cols.start + self.border - self.left, cols)
        });
        PaddedRows {
            above,
            below: self.rows - above - rows.len(),
            before,
            image: self.image.sub(rows, cols),
        }
    }

    /// Iterates over the rectangle's rows from top to bottom.
    pub fn rows(self) -> impl Iterator<Item = PaddedRow<'a, T>> {
        let PaddedRows {
            above,
            below,
            before,
            image,
        } = self.split();
        let border = PaddedRow {
            before: self.cols,
            pixels: &[],
        };
        let image = image.rows().map(move |pixels| PaddedRow { before, pixels });
        std::iter::repeat_n(border, above)
            .chain(image)
            .chain(std::iter::repeat_n(border, below))
    }
}

/// A `PaddedView`'s rows in three runs: only zeros, then crossing the image,
/// then only zeros again.
pub struct PaddedRows<'a, T> {
    /// Rows above the image.
    above: usize,
    /// Rows below the image.
    below: usize,
    /// Zeros before the image's pixels in each row that crosses it.
    before: usize,
    /// The image's pixels in the rows that cross it.
    pub image: View<'a, T>,
}

/// Mutably borrows a rectangle of a row-major image, as `View` does.
pub struct ViewMut<'a, T> {
    /// The rectangle's first pixel. Rows start `stride` apart and hold
    /// `cols <= stride` pixels each, all borrowed for `'a`.
    first: NonNull<T>,
    stride: usize,
    pub rows: usize,
    pub cols: usize,
    data: PhantomData<&'a mut [T]>,
}

// SAFETY: a `ViewMut` is a borrow of disjoint parts of a `&mut [T]`.
unsafe impl<T: Send> Send for ViewMut<'_, T> {}

impl<'a, T> ViewMut<'a, T> {
    /// Iterates over the rectangle's rows from top to bottom.
    pub fn into_rows(self) -> impl ExactSizeIterator<Item = &'a mut [T]> {
        (0..self.rows).map(move |y| {
            // SAFETY: each row lies within the view, rows do not overlap as
            // `cols <= stride`, and each is handed out once.
            unsafe {
                std::slice::from_raw_parts_mut(self.first.add(y * self.stride).as_ptr(), self.cols)
            }
        })
    }
}

/// A slice that tasks share, each reaching only parts of it that no other
/// task reaches meanwhile, as the order of the tasks ensures.
pub struct Shared<'a, T> {
    first: NonNull<T>,
    len: usize,
    data: PhantomData<&'a mut [T]>,
}

// SAFETY: as a `&mut [T]` split between the tasks, each of which reaches its
// parts alone.
unsafe impl<T: Send> Send for Shared<'_, T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for Shared<'_, T> {}

impl<'a, T> Shared<'a, T> {
    pub fn new(data: &'a mut [T]) -> Self {
        Self {
            len: data.len(),
            first: NonNull::from(data).cast(),
            data: PhantomData,
        }
    }

    /// Reads part of the slice.
    ///
    /// # Safety
    ///
    /// No task may write `range` while the result is in use.
    pub unsafe fn get(&self, range: Range<usize>) -> &'a [T] {
        assert!(range.start <= range.end);
        assert!(range.end <= self.len);
        // SAFETY: within the slice, and unwritten, as the caller guarantees.
        unsafe { std::slice::from_raw_parts(self.first.add(range.start).as_ptr(), range.len()) }
    }

    /// Writes part of the slice.
    ///
    /// # Safety
    ///
    /// No other task may reach `range` while the result is in use.
    pub unsafe fn get_mut(&self, range: Range<usize>) -> &'a mut [T] {
        assert!(range.start <= range.end);
        assert!(range.end <= self.len);
        // SAFETY: within the slice, and only the caller's, as it guarantees.
        unsafe { std::slice::from_raw_parts_mut(self.first.add(range.start).as_ptr(), range.len()) }
    }

    /// Writes a rectangle of `rows` rows of `cols` from `first`, the rows
    /// `stride` apart.
    ///
    /// # Safety
    ///
    /// No other task may reach the rectangle while the result is in use.
    pub unsafe fn view_mut(
        &self,
        first: usize,
        stride: usize,
        rows: usize,
        cols: usize,
    ) -> ViewMut<'a, T> {
        assert!(cols > 0 && cols <= stride);
        assert!(rows == 0 || first + (rows - 1) * stride + cols <= self.len);
        ViewMut {
            // SAFETY: within the slice, as checked.
            first: unsafe { self.first.add(first) },
            stride,
            rows,
            cols,
            data: PhantomData,
        }
    }
}
