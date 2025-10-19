use bitvec::prelude::*;
use std::convert::TryFrom;

pub type BitVector = BitVec<u8, Lsb0>;
pub const WORD_SIZE: usize = 32;

/// WaveletMatrix specialized for u16 values and usize indices (suitable for image X indices).
pub struct WaveletMatrix {
    size: usize,
    bit_len: usize,
    // S holds preconstructed values, then is reused during construction and cleared
    s: Vec<u16>,
    bv: Vec<BitVector>,
}

impl WaveletMatrix {
    pub fn new(n: usize) -> Self {
        // pad size to multiple of WORD_SIZE to match C++ sizing behavior
        let size = (n + WORD_SIZE - 1) / WORD_SIZE * WORD_SIZE;
        Self {
            size,
            bit_len: 0,
            s: vec![0u16; size],
            bv: Vec::new(),
        }
    }

    pub fn get_bit_len(val: u32) -> usize {
        if val == 0 {
            0
        } else {
            32usize - val.leading_zeros() as usize
        }
    }

    pub fn set_preconstruct(&mut self, i: usize, val: u16) {
        self.s[i] = val;
    }

    pub fn construct(&mut self, data_bit_len: usize) {
        self.bit_len = data_bit_len;
        self.bv = (0..data_bit_len)
            .map(|_| {
                let mut b = BitVec::<u8, Lsb0>::with_capacity(self.size);
                b.resize(self.size, false);
                b
            })
            .collect();

        let mut first: Vec<u16> = Vec::with_capacity(self.size);
        let mut last: Vec<u16> = Vec::with_capacity(self.size);

        for i in (0..data_bit_len).rev() {
            first.clear();
            last.clear();
            let bvi = &mut self.bv[i];
            for j in 0..self.size {
                let v = self.s[j];
                if ((v >> i) & 1u16) == 0 {
                    bvi.set(j, true);
                    first.push(v);
                } else {
                    last.push(v);
                }
            }
            // rebuild s as first + last, pad if necessary
            self.s.clear();
            self.s.extend(&first);
            self.s.extend(&last);
            // pad to size with zeros to keep indices valid
            if self.s.len() < self.size {
                self.s.resize(self.size, 0);
            }
        }
        // free s as C++ does
        self.s.clear();
    }

    /// Number of values in interval [L, R) which is less than x
    pub fn less_freq(&self, mut L: usize, mut R: usize, x: u16) -> usize {
        assert!(L <= self.size && R <= self.size);
        assert!((x as u32) < (1u32 << self.bit_len));
        let mut res = 0usize;
        for i in (0..self.bit_len).rev() {
            if ((x >> i) & 1u16) == 0 {
                L = self.bv[i][..L].count_ones();
                R = self.bv[i][..R].count_ones();
            } else {
                let r_r = self.bv[i][..R].count_ones();
                let r_l = self.bv[i][..L].count_ones();
                res += r_r.wrapping_sub(r_l);
                let zeros = self.bv[i].count_ones();
                L = L - r_l + zeros;
                R = R - r_r + zeros;
            }
        }
        res
    }

    /// Number of values contained in interval [x0, x1) in the value range of [y0, y1)
    pub fn range_freq(&self, x0: usize, x1: usize, y0: u16, y1: u16) -> usize {
        let a = self.less_freq(x0, x1, y1);
        let b = self.less_freq(x0, x1, y0);
        a - b
    }
}

/// 2D median using wavelet matrices translated from the C++ implementation.
pub struct WM2D {
    // X_wm[i] corresponds to bit i
    x_wm: Vec<WaveletMatrix>,
    val_bit_len: usize,
    h: usize,
    w: usize,
}

impl WM2D {
    pub fn new() -> Self {
        Self {
            x_wm: Vec::new(),
            val_bit_len: 0,
            h: 0,
            w: 0,
        }
    }

    /// src: row-major pixels with stride `src_step` (in pixels), values are u8
    pub fn construct(
        &mut self,
        src: &[u8],
        h: usize,
        w: usize,
        src_step: usize,
        val_bit_len: usize,
    ) {
        self.val_bit_len = val_bit_len;
        self.h = h;
        self.w = w;
        let hw = h * w;
        let w_bit_len = WaveletMatrix::get_bit_len(w as u32);
        assert!(w < 65535);

        // I is vector of (val, x)
        let mut i_vec: Vec<(u8, u16)> = Vec::with_capacity(hw);
        for y in 0..h {
            for x in 0..w {
                let v = src[y * src_step + x];
                i_vec.push((v, u16::try_from(x).unwrap_or(0)));
            }
        }

        self.x_wm = Vec::with_capacity(val_bit_len);
        for _ in 0..val_bit_len {
            self.x_wm.push(WaveletMatrix::new(hw));
        }
        let mut first: Vec<(u8, u16)> = Vec::with_capacity(hw);
        let mut last: Vec<(u8, u16)> = Vec::with_capacity(hw);

        for bit in (0..val_bit_len).rev() {
            first.clear();
            last.clear();
            let wm = &mut self.x_wm[bit];
            *wm = WaveletMatrix::new(hw);
            for j in 0..hw {
                let v = i_vec[j].0;
                let x = i_vec[j].1;
                if ((v >> bit) & 1u8) == 0 {
                    wm.set_preconstruct(j, x);
                    first.push((v, x));
                } else {
                    wm.set_preconstruct(j, u16::try_from(w).unwrap_or(0));
                    last.push((v, x));
                }
            }
            // reorder
            i_vec.clear();
            i_vec.extend(&first);
            i_vec.extend(&last);
            wm.construct(w_bit_len);
        }
    }

    /// [x0, x1), [y0, y1)
    pub fn quantile2d(&self, x0: u16, x1: u16, y0: usize, y1: usize, mut k: isize) -> u8 {
        assert!((x0 as usize) <= self.w && (x1 as usize) <= self.w);
        assert!(y0 <= self.h && y1 <= self.h);
        let mut L = y0 * self.w;
        let mut R = y1 * self.w;
        let mut res: u8 = 0;
        for i in (0..self.val_bit_len).rev() {
            let L_num = self.x_wm[i].range_freq(0, L, 0, u16::try_from(self.w).unwrap_or(0));
            let R_num = self.x_wm[i].range_freq(0, R, 0, u16::try_from(self.w).unwrap_or(0));
            let num = self.x_wm[i].range_freq(L, R, x0, x1);
            if k < (num as isize) {
                L = L_num;
                R = R_num;
            } else {
                k -= num as isize;
                let zeros = self.x_wm[i].range_freq(
                    0,
                    self.h * self.w,
                    0,
                    u16::try_from(self.w).unwrap_or(0),
                );
                L = L - L_num + zeros;
                R = R - R_num + zeros;
                res |= (1u8 << i) as u8;
            }
        }
        res
    }

    pub fn median_cut_border(&self, r: usize, dst: &mut [u8], dst_step: usize) {
        let diameter = 2 * r + 1;
        let median_idx = diameter * diameter / 2;
        for y in 0..=self.h.saturating_sub(diameter) {
            for x in 0..=self.w.saturating_sub(diameter) {
                let val = self.quantile2d(
                    x as u16,
                    (x + diameter) as u16,
                    y,
                    y + diameter,
                    median_idx as isize,
                );
                dst[y * dst_step + x] = val;
            }
        }
    }
}
