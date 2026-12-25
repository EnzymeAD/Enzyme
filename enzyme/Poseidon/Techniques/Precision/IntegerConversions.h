//===- IntegerConversions.h - FP64 conversions without FP64 instructions --===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The conversions between FP64 and FP32, or a pair of FP32 values, in 32-bit
// integer and FP32 arithmetic, for a device that converts on few FP64 units.
// They are written once over the arithmetic they run on:
// Techniques/Precision/ConversionLowering.cpp emits them through an IRBuilder,
// and tools/calibrate/ops_gpu.cu measures them. Every operation is bound to a
// local, so that instructions are created in the order written.
//
// Arith supplies the types Word (a 32-bit unsigned integer), Float (FP32) and
// Bool with the operators of C++, and the operations asFloat and asWord
// (reinterpretation), wordOf (0 or 1), select, fromSigned (the FP32 nearest to
// a signed word), nearestSigned (the signed word nearest to an FP32), addSigned
// (a signed word added to the 64-bit integer of two words), max and fma.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_TECHNIQUES_PRECISION_INTEGER_CONVERSIONS_H
#define POSEIDON_TECHNIQUES_PRECISION_INTEGER_CONVERSIONS_H

#if defined(__CUDACC__) || defined(__HIP__)
#define POSEIDON_CONVERSION __host__ __device__ inline
#else
#define POSEIDON_CONVERSION inline
#endif

namespace poseidon {

/// The conversions over the arithmetic `Arith`, which the file comment
/// specifies. Each computes what the FP64 instructions it stands for do, but
/// for the payload of a NaN and the sign of a zero.
template <typename Arith> class IntegerConversions {
public:
  using Word = typename Arith::Word;
  using Float = typename Arith::Float;
  using Bool = typename Arith::Bool;
  /// An FP64 value by its words.
  struct Double {
    Word High, Low;
  };
  /// A two-component expansion.
  struct Pair {
    Float High, Low;
  };

  /// The conversions over `A`, which they copy.
  POSEIDON_CONVERSION explicit IntegerConversions(Arith A) : A(A) {}

  /// `V` rounded to FP32.
  POSEIDON_CONVERSION Float narrow(Double V) const {
    Rounded R = round(V);
    return A.asFloat(R.Magnitude32 | R.Sign);
  }

  /// `V` in FP64.
  POSEIDON_CONVERSION Double widen(Float V) const {
    Word Bits = A.asWord(V);
    Word Magnitude = Bits & 0x7fffffffu;
    Word Sign = Bits & kSign;
    Double Finite = widenMagnitude(Magnitude);
    Word Top = Finite.High | 0x7ff00000u;
    Bool Special = Magnitude >= kInfinity;
    Word High = A.select(Special, Top, Finite.High);
    return {High | Sign, Finite.Low};
  }

  /// `V` as an expansion: its rounding to FP32, and the rounding of the rest,
  /// which is a NaN for a V that FP32 does not hold and may be off by one in
  /// the last place where it is below the normal range.
  POSEIDON_CONVERSION Pair split(Double V) const {
    Rounded R = round(V);
    // What the rounding took off, in units of the last place of V.
    Word Dropped = V.Low & 0x1fffffffu;
    Word Added = R.Up << 29;
    Word Rest = Dropped - Added;
    Float Fraction = A.fromSigned(Rest) * 0x1p-52f;
    // The power of two of V, with its sign.
    Word Exponent = R.Magnitude & 0x7ff00000u;
    Word Rebiased = Exponent - kBiasChange;
    Word Field = Rebiased << 3;
    Word Power = Field | R.Sign;
    // Adding zero makes the rest of an exact rounding +0.
    Float Product = Fraction * A.asFloat(Power);
    Float Low = Product + 0.0f;
    // Half a unit in the last place of a V below the normal range is zero.
    Float Kept = A.select(R.Small, A.asFloat(A.word(0)), Low);
    Bool Huge = R.Magnitude32 >= kInfinity;
    return {A.asFloat(R.Magnitude32 | R.Sign),
            A.select(Huge, A.asFloat(A.word(kNaN)), Kept)};
  }

  /// The sum of the components of `P`, rounded once; the low one is at most
  /// half a unit in the last place of the high one.
  POSEIDON_CONVERSION Double join(Pair P) const {
    Word High = A.asWord(P.High);
    Word Low = A.asWord(P.Low);
    Word Magnitude = High & 0x7fffffffu;
    Word Sign = High & kSign;
    // The low component in units of the last place of the sum, which is half
    // as large when the sum falls below a power of two. There is none beside a
    // high component below the normal range.
    Word Exponent = Magnitude & kInfinity;
    Word Reciprocal = kInfinity - Exponent;
    Word Power = Reciprocal | Sign;
    Float Scaled = P.Low * A.asFloat(Power);
    Float Units = Scaled * 0x1p51f;
    Word Mantissa = High & 0x007fffffu;
    Bool PowerOfTwo = Mantissa == 0u;
    Word Signs = High ^ Low;
    Bool Opposed = Signs >= kSign;
    Bool Below = PowerOfTwo & Opposed;
    Float Doubled = Units + Units;
    Word Units32 = A.nearestSigned(A.select(Below, Doubled, Units));
    Bool Small = Magnitude < kLeastNormal;
    Word Rest = A.select(Small, A.word(0), Units32);
    Double Sum = A.addSigned(widenMagnitude(Magnitude), Rest);
    // An infinity stays one unless the low component makes it a NaN.
    Float Special = P.High + P.Low;
    Word SpecialBits = A.asWord(Special);
    Word SpecialShifted = SpecialBits >> 3;
    Word SpecialHigh = SpecialShifted | 0x7ff00000u;
    Bool Huge = Magnitude >= kInfinity;
    Word FiniteHigh = A.select(Huge, SpecialHigh, Sum.High);
    Word FiniteLow = A.select(Huge, A.word(0), Sum.Low);
    return {FiniteHigh | Sign, FiniteLow};
  }

private:
  static constexpr unsigned kSign = 0x80000000u;
  // FP32 magnitudes.
  static constexpr unsigned kLeastNormal = 0x00800000u;
  static constexpr unsigned kInfinity = 0x7f800000u;
  static constexpr unsigned kNaN = 0x7fc00000u;
  static constexpr unsigned kTwoTo23 = 0x4b000000u;
  // The difference of the exponent biases, in the high word of an FP64 value.
  static constexpr unsigned kBiasChange = 896u << 20;

  // An FP64 value and its rounding to FP32, ties to even. `Up` is one if the
  // magnitude was rounded up, for a value that is not Small, which is below the
  // normal range of FP32.
  struct Rounded {
    Word Magnitude, Sign, Magnitude32, Up;
    Bool Small;
  };

  POSEIDON_CONVERSION Rounded round(Double V) const {
    Word Magnitude = V.High & 0x7fffffffu;
    Word Sign = V.High & kSign;
    // A Small value is scaled by 2^149, which makes the spacing of its results
    // one; far below the least result, any other value rounds to zero as well.
    Bool Small = Magnitude < (897u << 20);
    Word Bias = A.select(Small, A.word(747u << 20), A.word(kBiasChange));
    Word Bounded = A.max(Magnitude, A.word(760u << 20));
    Word Rebiased = Bounded - Bias;
    Word Top = Rebiased << 3;
    Word Bottom = V.Low >> 29;
    Word Kept = Top | Bottom;
    // Above half a unit, or at half a unit of an odd number.
    Word Dropped = V.Low << 3;
    Word Odd = Kept & 1u;
    Word Sticky = Dropped | Odd;
    Word Up = A.wordOf(Sticky > kSign);
    Word Normal = Kept + Up;
    // The scaled value lies between Kept and the next FP32 value unless it is
    // Kept, and so does the product: 2^23 plus either rounds alike.
    Bool Inexact = Dropped > 0u;
    Word Above = Kept + A.wordOf(Inexact);
    Float Below = A.select(Inexact, A.asFloat(A.word(0x3f7fffffu)),
                           A.asFloat(A.word(0x3f800000u)));
    Float Shifted = A.fma(A.asFloat(Above), Below, A.asFloat(A.word(kTwoTo23)));
    Word Subnormal = A.asWord(Shifted) - kTwoTo23;
    // A NaN's payload may lie in the low word alone.
    Bool HasLow = V.Low > 0u;
    Word LowBit = A.wordOf(HasLow);
    Word Special = Magnitude | LowBit;
    Bool IsNaN = Special > 0x7ff00000u;
    Word Unheld = A.select(IsNaN, A.word(kNaN), A.word(kInfinity));
    Bool Large = Magnitude >= (1151u << 20);
    Word Finite = A.select(Small, Subnormal, Normal);
    return {Magnitude, Sign, A.select(Large, Unheld, Finite), Up, Small};
  }

  // The finite FP32 magnitude `V` in FP64.
  POSEIDON_CONVERSION Double widenMagnitude(Word V) const {
    // A value below the normal range is scaled by 2^24 into it.
    Bool Small = V < kLeastNormal;
    Float Scaled = A.asFloat(V) * 0x1p24f;
    Word Normal = A.select(Small, A.asWord(Scaled), V);
    Word Bias = A.select(Small, A.word(872u << 20), A.word(kBiasChange));
    Word Shifted = Normal >> 3;
    Word High = Shifted + Bias;
    Bool Zero = V == 0u;
    return {A.select(Zero, A.word(0), High), Normal << 29};
  }

  Arith A;
};

} // namespace poseidon

#undef POSEIDON_CONVERSION

#endif // POSEIDON_TECHNIQUES_PRECISION_INTEGER_CONVERSIONS_H
