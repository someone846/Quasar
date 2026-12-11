//! Shared arithmetic for the same-field CPU PCS benchmarks.
//! Extension wrappers implement ff::Field, deliberately NOT ff::PrimeField.
use ark_ff::AdditiveGroup;
use ark_ff::{
    BigInteger, Field as ArkField, Fp128, Fp2, Fp2Config, Fp3, Fp3Config, Fp64, MontBackend, MontConfig, MontFp,
    PrimeField as ArkPrimeField,
};
use ark_std::UniformRand;
use ff::Field;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::{
    iter::{Product, Sum},
    ops::*,
};
use subtle::{Choice, ConditionallySelectable, ConstantTimeEq, CtOption};

#[derive(MontConfig)]
#[modulus = "18446744069414584321"]
#[generator = "7"]
pub struct GoldConfig;
pub type Gold = Fp64<MontBackend<GoldConfig, 1>>;
pub struct Gold2Config;
impl Fp2Config for Gold2Config {
    type Fp = Gold;
    const NONRESIDUE: Gold = MontFp!("7");
    const FROBENIUS_COEFF_FP2_C1: &'static [Gold] =
        &[MontFp!("1"), MontFp!("18446744069414584320")];
}
pub type ArkGold2 = Fp2<Gold2Config>;

/// Goldilocks cubic extension with u^3 = -3.
pub struct Gold3Config;
impl Fp3Config for Gold3Config {
    type Fp = Gold;
    const NONRESIDUE: Gold = MontFp!("-3");
    const FROBENIUS_COEFF_FP3_C1: &'static [Gold] = &[MontFp!("1"), MontFp!("4294967295"), MontFp!("18446744065119617025")];
    const FROBENIUS_COEFF_FP3_C2: &'static [Gold] = &[MontFp!("1"), MontFp!("18446744065119617025"), MontFp!("4294967295")];
    const TWO_ADICITY: u32 = 32;
    const TRACE_MINUS_ONE_DIV_TWO: &'static [u64] = &[9223372049739677694, 9223372049739677692, 2147483646];
    const QUADRATIC_NONRESIDUE_TO_T: Fp3<Self> = Fp3::new(MontFp!("3607031617444012685"), MontFp!("0"), MontFp!("0"));
}
pub type ArkGold3 = Fp3<Gold3Config>;

#[derive(MontConfig)]
#[modulus = "170141183460469231731687303715884105727"]
#[generator = "7"]
pub struct M127Config;
pub type M127 = Fp128<MontBackend<M127Config, 2>>;
pub struct M1272Config;
impl Fp2Config for M1272Config {
    type Fp = M127;
    const NONRESIDUE: M127 = MontFp!("-1");
    const FROBENIUS_COEFF_FP2_C1: &'static [M127] = &[MontFp!("1"), MontFp!("-1")];
}
pub type ArkM1272 = Fp2<M1272Config>;

macro_rules! wrapper {
    ($name:ident, $ark:ty, $base:ty, $len:literal, $base_len:literal) => {
        #[derive(Copy, Clone, Default, Debug, PartialEq, Eq)]
        #[repr(transparent)]
        pub struct $name(pub $ark);
        impl $name {
            pub fn to_bytes(self) -> [u8; $len] {
                let mut bytes = [0; $len];
                for (chunk, limb) in bytes[..$base_len].chunks_exact_mut(8).zip(self.0.c0.into_bigint().as_ref()) {
                    chunk.copy_from_slice(&limb.to_le_bytes());
                }
                for (chunk, limb) in bytes[$base_len..].chunks_exact_mut(8).zip(self.0.c1.into_bigint().as_ref()) {
                    chunk.copy_from_slice(&limb.to_le_bytes());
                }
                bytes
            }
            pub fn from_bytes(bytes: [u8; $len]) -> Option<Self> {
                let a = <$base>::from_le_bytes_mod_order(&bytes[..$base_len]);
                let b = <$base>::from_le_bytes_mod_order(&bytes[$base_len..]);
                let value = Self(<$ark>::new(a, b));
                (value.to_bytes() == bytes).then_some(value)
            }
            /// Reduce the full hash modulo p^2, then use radix-p coefficients.
            /// This avoids reducing short hash halves over Goldilocks.
            pub fn from_hash(bytes: &[u8]) -> Self {
                let p = num_bigint::BigUint::from_bytes_le(&<$base>::MODULUS.to_bytes_le());
                let x = num_bigint::BigUint::from_bytes_le(bytes) % (&p * &p);
                Self(<$ark>::new(
                    <$base>::from_le_bytes_mod_order(&(&x % &p).to_bytes_le()),
                    <$base>::from_le_bytes_mod_order(&(x / &p).to_bytes_le()),
                ))
            }
        }
        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                self.to_bytes().serialize(s)
            }
        }
        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                Self::from_bytes(<[u8; $len]>::deserialize(d)?)
                    .ok_or_else(|| serde::de::Error::custom("noncanonical extension element"))
            }
        }
        impl ConstantTimeEq for $name {
            fn ct_eq(&self, other: &Self) -> Choice {
                self.0.c0.0.0.ct_eq(&other.0.c0.0.0) & self.0.c1.0.0.ct_eq(&other.0.c1.0.0)
            }
        }
        impl ConditionallySelectable for $name {
            fn conditional_select(a: &Self, b: &Self, choice: Choice) -> Self {
                // Benchmark adapter; no constant-time claim for Arkworks arithmetic.
                if bool::from(choice) {
                    *b
                } else {
                    *a
                }
            }
        }
        impl From<u64> for $name {
            fn from(x: u64) -> Self {
                Self(<$ark>::from(x))
            }
        }
        impl Neg for $name {
            type Output = Self;
            fn neg(self) -> Self {
                Self(-self.0)
            }
        }
        impl Add for $name {
            type Output = Self;
            fn add(self, b: Self) -> Self {
                Self(self.0 + b.0)
            }
        }
        impl Sub for $name {
            type Output = Self;
            fn sub(self, b: Self) -> Self {
                Self(self.0 - b.0)
            }
        }
        impl Mul for $name {
            type Output = Self;
            fn mul(self, b: Self) -> Self {
                Self(self.0 * b.0)
            }
        }
        impl<'a> Add<&'a Self> for $name {
            type Output = Self;
            fn add(self, b: &Self) -> Self {
                self + *b
            }
        }
        impl<'a> Sub<&'a Self> for $name {
            type Output = Self;
            fn sub(self, b: &Self) -> Self {
                self - *b
            }
        }
        impl<'a> Mul<&'a Self> for $name {
            type Output = Self;
            fn mul(self, b: &Self) -> Self {
                self * *b
            }
        }
        impl AddAssign for $name {
            fn add_assign(&mut self, b: Self) {
                self.0 += b.0;
            }
        }
        impl SubAssign for $name {
            fn sub_assign(&mut self, b: Self) {
                self.0 -= b.0;
            }
        }
        impl MulAssign for $name {
            fn mul_assign(&mut self, b: Self) {
                self.0 *= b.0;
            }
        }
        impl<'a> AddAssign<&'a Self> for $name {
            fn add_assign(&mut self, b: &Self) {
                *self += *b;
            }
        }
        impl<'a> SubAssign<&'a Self> for $name {
            fn sub_assign(&mut self, b: &Self) {
                *self -= *b;
            }
        }
        impl<'a> MulAssign<&'a Self> for $name {
            fn mul_assign(&mut self, b: &Self) {
                *self *= *b;
            }
        }
        impl Sum for $name {
            fn sum<I: Iterator<Item = Self>>(it: I) -> Self {
                it.fold(Self::ZERO, |a, b| a + b)
            }
        }
        impl Product for $name {
            fn product<I: Iterator<Item = Self>>(it: I) -> Self {
                it.fold(Self::ONE, |a, b| a * b)
            }
        }
        impl<'a> Sum<&'a Self> for $name {
            fn sum<I: Iterator<Item = &'a Self>>(it: I) -> Self {
                it.copied().sum()
            }
        }
        impl<'a> Product<&'a Self> for $name {
            fn product<I: Iterator<Item = &'a Self>>(it: I) -> Self {
                it.copied().product()
            }
        }
        impl Field for $name {
            const ZERO: Self = Self(<$ark>::ZERO);
            const ONE: Self = Self(<$ark>::ONE);
            fn random(mut rng: impl rand::RngCore) -> Self {
                Self(<$ark>::rand(&mut rng))
            }
            fn square(&self) -> Self {
                Self(self.0.square())
            }
            fn double(&self) -> Self {
                Self(self.0.double())
            }
            fn invert(&self) -> CtOption<Self> {
                let value = self.0.inverse();
                CtOption::new(
                    value.map(Self).unwrap_or(Self::ZERO),
                    Choice::from(value.is_some() as u8),
                )
            }
            fn sqrt(&self) -> CtOption<Self> {
                let value = self.0.sqrt();
                CtOption::new(
                    value.map(Self).unwrap_or(Self::ZERO),
                    Choice::from(value.is_some() as u8),
                )
            }
            fn sqrt_ratio(num: &Self, div: &Self) -> (Choice, Self) {
                if *num == Self::ZERO {
                    return (Choice::from(1), Self::ZERO);
                }
                let Some(inv) = div.0.inverse() else {
                    return (Choice::from(0), Self::ZERO);
                };
                let ratio = num.0 * inv;
                if let Some(root) = ratio.sqrt() {
                    return (Choice::from(1), Self(root));
                }
                let mut z = <$ark>::new(<$base>::ONE, <$base>::ONE);
                while !z.legendre().is_qnr() {
                    z.c0 += <$base>::ONE;
                }
                (Choice::from(0), Self((ratio * z).sqrt().unwrap()))
            }
        }
    };
}
macro_rules! wrapper3 {
    ($name:ident, $ark:ty, $base:ty, $len:literal, $base_len:literal) => {
        #[derive(Copy, Clone, Default, Debug, PartialEq, Eq)]
        #[repr(transparent)]
        pub struct $name(pub $ark);
        impl $name {
            pub fn to_bytes(self) -> [u8; $len] {
                let mut bytes = [0; $len];
                for (chunk, limb) in bytes[..$base_len].chunks_exact_mut(8).zip(self.0.c0.into_bigint().as_ref()) {
                    chunk.copy_from_slice(&limb.to_le_bytes());
                }
                for (chunk, limb) in bytes[$base_len..2*$base_len].chunks_exact_mut(8).zip(self.0.c1.into_bigint().as_ref()) {
                    chunk.copy_from_slice(&limb.to_le_bytes());
                }
                for (chunk, limb) in bytes[2*$base_len..].chunks_exact_mut(8).zip(self.0.c2.into_bigint().as_ref()) {
                    chunk.copy_from_slice(&limb.to_le_bytes());
                }
                bytes
            }
            pub fn from_bytes(bytes: [u8; $len]) -> Option<Self> {
                let a = <$base>::from_le_bytes_mod_order(&bytes[..$base_len]);
                let b = <$base>::from_le_bytes_mod_order(&bytes[$base_len..2*$base_len]);
                let c = <$base>::from_le_bytes_mod_order(&bytes[2*$base_len..]);
                let value = Self(<$ark>::new(a, b, c));
                (value.to_bytes() == bytes).then_some(value)
            }
            /// Reduce the input modulo p^3, then use radix-p coefficients.
            pub fn from_hash(bytes: &[u8]) -> Self {
                let p = num_bigint::BigUint::from_bytes_le(&<$base>::MODULUS.to_bytes_le());
                let x = num_bigint::BigUint::from_bytes_le(bytes) % (&p * &p * &p);
                Self(<$ark>::new(
                    <$base>::from_le_bytes_mod_order(&(&x % &p).to_bytes_le()),
                    <$base>::from_le_bytes_mod_order(&((&x / &p) % &p).to_bytes_le()),
                    <$base>::from_le_bytes_mod_order(&(x / (&p * &p)).to_bytes_le()),
                ))
            }
        }
        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                self.to_bytes().serialize(s)
            }
        }
        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                Self::from_bytes(<[u8; $len]>::deserialize(d)?)
                    .ok_or_else(|| serde::de::Error::custom("noncanonical extension element"))
            }
        }
        impl ConstantTimeEq for $name {
            fn ct_eq(&self, other: &Self) -> Choice {
                self.0.c0.0.0.ct_eq(&other.0.c0.0.0) & self.0.c1.0.0.ct_eq(&other.0.c1.0.0) & self.0.c2.0.0.ct_eq(&other.0.c2.0.0)
            }
        }
        impl ConditionallySelectable for $name {
            fn conditional_select(a: &Self, b: &Self, choice: Choice) -> Self {
                // Benchmark adapter; no constant-time claim for Arkworks arithmetic.
                if bool::from(choice) {
                    *b
                } else {
                    *a
                }
            }
        }
        impl From<u64> for $name {
            fn from(x: u64) -> Self {
                Self(<$ark>::from(x))
            }
        }
        impl Neg for $name {
            type Output = Self;
            fn neg(self) -> Self {
                Self(-self.0)
            }
        }
        impl Add for $name {
            type Output = Self;
            fn add(self, b: Self) -> Self {
                Self(self.0 + b.0)
            }
        }
        impl Sub for $name {
            type Output = Self;
            fn sub(self, b: Self) -> Self {
                Self(self.0 - b.0)
            }
        }
        impl Mul for $name {
            type Output = Self;
            fn mul(self, b: Self) -> Self {
                Self(self.0 * b.0)
            }
        }
        impl<'a> Add<&'a Self> for $name {
            type Output = Self;
            fn add(self, b: &Self) -> Self {
                self + *b
            }
        }
        impl<'a> Sub<&'a Self> for $name {
            type Output = Self;
            fn sub(self, b: &Self) -> Self {
                self - *b
            }
        }
        impl<'a> Mul<&'a Self> for $name {
            type Output = Self;
            fn mul(self, b: &Self) -> Self {
                self * *b
            }
        }
        impl AddAssign for $name {
            fn add_assign(&mut self, b: Self) {
                self.0 += b.0;
            }
        }
        impl SubAssign for $name {
            fn sub_assign(&mut self, b: Self) {
                self.0 -= b.0;
            }
        }
        impl MulAssign for $name {
            fn mul_assign(&mut self, b: Self) {
                self.0 *= b.0;
            }
        }
        impl<'a> AddAssign<&'a Self> for $name {
            fn add_assign(&mut self, b: &Self) {
                *self += *b;
            }
        }
        impl<'a> SubAssign<&'a Self> for $name {
            fn sub_assign(&mut self, b: &Self) {
                *self -= *b;
            }
        }
        impl<'a> MulAssign<&'a Self> for $name {
            fn mul_assign(&mut self, b: &Self) {
                *self *= *b;
            }
        }
        impl Sum for $name {
            fn sum<I: Iterator<Item = Self>>(it: I) -> Self {
                it.fold(Self::ZERO, |a, b| a + b)
            }
        }
        impl Product for $name {
            fn product<I: Iterator<Item = Self>>(it: I) -> Self {
                it.fold(Self::ONE, |a, b| a * b)
            }
        }
        impl<'a> Sum<&'a Self> for $name {
            fn sum<I: Iterator<Item = &'a Self>>(it: I) -> Self {
                it.copied().sum()
            }
        }
        impl<'a> Product<&'a Self> for $name {
            fn product<I: Iterator<Item = &'a Self>>(it: I) -> Self {
                it.copied().product()
            }
        }
        impl Field for $name {
            const ZERO: Self = Self(<$ark>::ZERO);
            const ONE: Self = Self(<$ark>::ONE);
            fn random(mut rng: impl rand::RngCore) -> Self {
                Self(<$ark>::rand(&mut rng))
            }
            fn square(&self) -> Self {
                Self(self.0.square())
            }
            fn double(&self) -> Self {
                Self(self.0.double())
            }
            fn invert(&self) -> CtOption<Self> {
                let value = self.0.inverse();
                CtOption::new(
                    value.map(Self).unwrap_or(Self::ZERO),
                    Choice::from(value.is_some() as u8),
                )
            }
            fn sqrt(&self) -> CtOption<Self> {
                let value = self.0.sqrt();
                CtOption::new(
                    value.map(Self).unwrap_or(Self::ZERO),
                    Choice::from(value.is_some() as u8),
                )
            }
            fn sqrt_ratio(num: &Self, div: &Self) -> (Choice, Self) {
                if *num == Self::ZERO {
                    return (Choice::from(1), Self::ZERO);
                }
                let Some(inv) = div.0.inverse() else {
                    return (Choice::from(0), Self::ZERO);
                };
                let ratio = num.0 * inv;
                if let Some(root) = ratio.sqrt() {
                    return (Choice::from(1), Self(root));
                }
                let mut z = <$ark>::new(<$base>::ONE, <$base>::ONE, <$base>::ZERO);
                while !z.legendre().is_qnr() {
                    z.c0 += <$base>::ONE;
                }
                (Choice::from(0), Self((ratio * z).sqrt().unwrap()))
            }
        }
    };
}
macro_rules! wrapper1 {
    ($name:ident, $ark:ty, $base:ty, $len:literal, $base_len:literal) => {
        #[derive(Copy, Clone, Default, Debug, PartialEq, Eq)]
        #[repr(transparent)]
        pub struct $name(pub $ark);
        impl $name {
            pub fn to_bytes(self) -> [u8; $len] {
                let mut bytes = [0; $len];
                for (chunk, limb) in bytes.chunks_exact_mut(8).zip(self.0.into_bigint().as_ref()) { chunk.copy_from_slice(&limb.to_le_bytes()); }
                bytes
            }
            pub fn from_bytes(bytes: [u8; $len]) -> Option<Self> {
                let x=<$base>::from_le_bytes_mod_order(&bytes);
                let value=Self(x);
                (value.to_bytes()==bytes).then_some(value)
            }
            pub fn from_hash(bytes: &[u8]) -> Self { Self(<$base>::from_le_bytes_mod_order(bytes)) }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                self.to_bytes().serialize(s)
            }
        }
        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                Self::from_bytes(<[u8; $len]>::deserialize(d)?)
                    .ok_or_else(|| serde::de::Error::custom("noncanonical extension element"))
            }
        }
        impl ConstantTimeEq for $name {
            fn ct_eq(&self, other: &Self) -> Choice {
                self.0.0.0.ct_eq(&other.0.0.0)
            }
        }
        impl ConditionallySelectable for $name {
            fn conditional_select(a: &Self, b: &Self, choice: Choice) -> Self {
                // Benchmark adapter; no constant-time claim for Arkworks arithmetic.
                if bool::from(choice) {
                    *b
                } else {
                    *a
                }
            }
        }
        impl From<u64> for $name {
            fn from(x: u64) -> Self {
                Self(<$ark>::from(x))
            }
        }
        impl Neg for $name {
            type Output = Self;
            fn neg(self) -> Self {
                Self(-self.0)
            }
        }
        impl Add for $name {
            type Output = Self;
            fn add(self, b: Self) -> Self {
                Self(self.0 + b.0)
            }
        }
        impl Sub for $name {
            type Output = Self;
            fn sub(self, b: Self) -> Self {
                Self(self.0 - b.0)
            }
        }
        impl Mul for $name {
            type Output = Self;
            fn mul(self, b: Self) -> Self {
                Self(self.0 * b.0)
            }
        }
        impl<'a> Add<&'a Self> for $name {
            type Output = Self;
            fn add(self, b: &Self) -> Self {
                self + *b
            }
        }
        impl<'a> Sub<&'a Self> for $name {
            type Output = Self;
            fn sub(self, b: &Self) -> Self {
                self - *b
            }
        }
        impl<'a> Mul<&'a Self> for $name {
            type Output = Self;
            fn mul(self, b: &Self) -> Self {
                self * *b
            }
        }
        impl AddAssign for $name {
            fn add_assign(&mut self, b: Self) {
                self.0 += b.0;
            }
        }
        impl SubAssign for $name {
            fn sub_assign(&mut self, b: Self) {
                self.0 -= b.0;
            }
        }
        impl MulAssign for $name {
            fn mul_assign(&mut self, b: Self) {
                self.0 *= b.0;
            }
        }
        impl<'a> AddAssign<&'a Self> for $name {
            fn add_assign(&mut self, b: &Self) {
                *self += *b;
            }
        }
        impl<'a> SubAssign<&'a Self> for $name {
            fn sub_assign(&mut self, b: &Self) {
                *self -= *b;
            }
        }
        impl<'a> MulAssign<&'a Self> for $name {
            fn mul_assign(&mut self, b: &Self) {
                *self *= *b;
            }
        }
        impl Sum for $name {
            fn sum<I: Iterator<Item = Self>>(it: I) -> Self {
                it.fold(Self::ZERO, |a, b| a + b)
            }
        }
        impl Product for $name {
            fn product<I: Iterator<Item = Self>>(it: I) -> Self {
                it.fold(Self::ONE, |a, b| a * b)
            }
        }
        impl<'a> Sum<&'a Self> for $name {
            fn sum<I: Iterator<Item = &'a Self>>(it: I) -> Self {
                it.copied().sum()
            }
        }
        impl<'a> Product<&'a Self> for $name {
            fn product<I: Iterator<Item = &'a Self>>(it: I) -> Self {
                it.copied().product()
            }
        }
        impl Field for $name {
            const ZERO: Self = Self(<$ark>::ZERO);
            const ONE: Self = Self(<$ark>::ONE);
            fn random(mut rng: impl rand::RngCore) -> Self {
                Self(<$ark>::rand(&mut rng))
            }
            fn square(&self) -> Self {
                Self(self.0.square())
            }
            fn double(&self) -> Self {
                Self(self.0.double())
            }
            fn invert(&self) -> CtOption<Self> {
                let value = self.0.inverse();
                CtOption::new(
                    value.map(Self).unwrap_or(Self::ZERO),
                    Choice::from(value.is_some() as u8),
                )
            }
            fn sqrt(&self) -> CtOption<Self> {
                let value = self.0.sqrt();
                CtOption::new(
                    value.map(Self).unwrap_or(Self::ZERO),
                    Choice::from(value.is_some() as u8),
                )
            }
            fn sqrt_ratio(num: &Self, div: &Self) -> (Choice, Self) {
                if *num == Self::ZERO {
                    return (Choice::from(1), Self::ZERO);
                }
                let Some(inv) = div.0.inverse() else {
                    return (Choice::from(0), Self::ZERO);
                };
                let ratio = num.0 * inv;
                if let Some(root) = ratio.sqrt() {
                    return (Choice::from(1), Self(root));
                }
                let mut z = <$base>::from(7u64);
                while !z.legendre().is_qnr() {
                    z += <$base>::ONE;
                }
                (Choice::from(0), Self((ratio * z).sqrt().unwrap()))
            }
        }
    };
}
wrapper1!(Gold64, Gold, Gold, 8, 8);
wrapper3!(Gold3, ArkGold3, Gold, 24, 8);
wrapper!(Gold2, ArkGold2, Gold, 16, 8);
wrapper!(Mersenne1272, ArkM1272, M127, 32, 16);

#[cfg(test)]
mod tests {
    use super::*;
    fn check<F: Field + From<u64>>() {
        let mut rng = rand::thread_rng();
        for _ in 0..100 {
            let a = F::random(&mut rng);
            let b = F::random(&mut rng);
            assert_eq!((a + b) - b, a);
            assert_eq!(a.square(), a * a);
            if a != F::ZERO {
                assert_eq!(a * a.invert().unwrap(), F::ONE);
            }
            let s = a.square().sqrt().unwrap();
            assert_eq!(s.square(), a.square());
            let (ok, s) = F::sqrt_ratio(&a.square(), &F::ONE);
            assert!(bool::from(ok));
            assert_eq!(s.square(), a.square());
        }
    }
    #[test]
    fn arithmetic_and_encoding() {
        check::<Gold64>();
        check::<Gold3>();
        check::<Gold2>();
        check::<Mersenne1272>();
        let a = Gold2::from_hash(&[77; 32]);
        assert_eq!(Gold2::from_bytes(a.to_bytes()), Some(a));
        let c = Gold3::challenge_from_bytes(&[9; 32]);
        assert_eq!(Gold3::from_bytes(c.to_bytes()), Some(c));
        assert!(Gold3::from_bytes([255; 24]).is_none());
        assert_ne!(c, Gold3::challenge_from_bytes(&[10; 32]));
        let b = Mersenne1272::from_hash(&[88; 32]);
        assert_eq!(Mersenne1272::from_bytes(b.to_bytes()), Some(b));
        assert!(Gold2::from_bytes([255; 16]).is_none());
        assert!(Mersenne1272::from_bytes([255; 32]).is_none());
    }
}

use ff::PrimeField;
pub trait PcsField: Field + From<u64> {
    type Repr: Copy + Default + Send + Sync + AsRef<[u8]> + AsMut<[u8]>;
    const NUM_BITS: u32;
    fn to_repr(&self) -> Self::Repr;
    fn from_repr_vartime(repr: Self::Repr) -> Option<Self>;
    fn challenge_from_bytes(bytes: &[u8]) -> Self;
}

impl<F: PrimeField> PcsField for F {
    type Repr = <F as PrimeField>::Repr;
    const NUM_BITS: u32 = <F as PrimeField>::NUM_BITS;
    fn to_repr(&self) -> Self::Repr {
        <F as PrimeField>::to_repr(self)
    }
    fn from_repr_vartime(repr: Self::Repr) -> Option<Self> {
        <F as PrimeField>::from_repr_vartime(repr)
    }
    fn challenge_from_bytes(bytes: &[u8]) -> Self {
        {
            let modulus = num_bigint::BigUint::from_bytes_le((-F::ONE).to_repr().as_ref()) + 1u64;
            let reduced = (num_bigint::BigUint::from_bytes_le(bytes) % modulus).to_bytes_le();
            let mut repr = <F as PrimeField>::Repr::default();
            repr.as_mut()[..reduced.len()].copy_from_slice(&reduced);
            <F as PrimeField>::from_repr_vartime(repr).unwrap()
        }
    }
}

macro_rules! extension {
    ($f:ty, $len:literal, $bits:literal) => {
        impl PcsField for $f {
            type Repr = [u8; $len];
            const NUM_BITS: u32 = $bits;
            fn to_repr(&self) -> Self::Repr {
                self.to_bytes()
            }
            fn from_repr_vartime(repr: Self::Repr) -> Option<Self> {
                Self::from_bytes(repr)
            }
            fn challenge_from_bytes(bytes: &[u8]) -> Self {
                Self::from_hash(bytes)
            }
        }
    };
}
impl PcsField for Gold3 {
    type Repr = [u8; 24];
    const NUM_BITS: u32 = 192;
    fn to_repr(&self) -> Self::Repr { self.to_bytes() }
    fn from_repr_vartime(repr: Self::Repr) -> Option<Self> { Self::from_bytes(repr) }
    fn challenge_from_bytes(bytes: &[u8]) -> Self {
        // Rejection sampling avoids the 2^-64 statistical bias from reducing
        // a single 256-bit digest modulo the approximately 192-bit field.
        let p = num_bigint::BigUint::from_bytes_le(&Gold::MODULUS.to_bytes_le());
        let q = &p * &p * &p;
        let space = num_bigint::BigUint::from(1u8) << 256;
        let limit = &space - (&space % &q);
        for counter in 0u64.. {
            let mut h = blake3::Hasher::new();
            h.update(b"qabase-gold3-challenge-v1");
            h.update(bytes);
            h.update(&counter.to_le_bytes());
            let x = num_bigint::BigUint::from_bytes_le(h.finalize().as_bytes());
            if x < limit { return Self::from_hash(&x.to_bytes_le()); }
        }
        unreachable!()
    }
}
extension!(Gold64, 8, 64);
extension!(Gold2, 16, 128);
extension!(Mersenne1272, 32, 254);
