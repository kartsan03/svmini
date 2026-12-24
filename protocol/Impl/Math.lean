/-
  Impl.Math
  Independent pure-integer arithmetic and largest-remainder pro-rata allocation for svmini.v1.
  Zero floating-point operations; checked UInt64 storage bounds and widened Nat intermediates.
-/
import Impl.Types

namespace SVMini.Impl

def ofNatChecked (n : Nat) : Except ProtoErr UInt64 :=
  if n ≤ u64MaxNat then
    .ok (UInt64.ofNat n)
  else
    .error .arithmeticOverflow

def checkedAdd (a b : UInt64) : Except ProtoErr UInt64 :=
  ofNatChecked (a.toNat + b.toNat)

def checkedSub (a b : UInt64) (err : ProtoErr := .insufficientBalance) : Except ProtoErr UInt64 :=
  if b.toNat ≤ a.toNat then
    .ok (UInt64.ofNat (a.toNat - b.toNat))
  else
    .error err

def checkedMul (a b : UInt64) : Except ProtoErr UInt64 :=
  ofNatChecked (a.toNat * b.toNat)

def ceilDivNat (num denom : Nat) : Nat :=
  if denom == 0 || num == 0 then 0 else (num + denom - 1) / denom

def ceilDivChecked (num denom : Nat) : Except ProtoErr UInt64 :=
  if denom == 0 then
    .error .arithmeticOverflow
  else
    ofNatChecked (ceilDivNat num denom)

def floorDivChecked (num denom : Nat) : Except ProtoErr UInt64 :=
  if denom == 0 then
    .error .arithmeticOverflow
  else
    ofNatChecked (num / denom)

def notional (q p k : UInt64) : Except ProtoErr UInt64 :=
  if q == 0 || p == 0 then .error .invalidFormat
  else if k == 0 then .error .invalidMarketParams
  else ofNatChecked (q.toNat * p.toNat * k.toNat)

def openingMargin (q p k leverage : UInt64) : Except ProtoErr UInt64 := do
  if leverage == 0 || leverage > maxLeverageCap then
    throw .invalidMarketParams
  let n ← notional q p k
  ceilDivChecked n.toNat leverage.toNat

def tradingFee (q p k feeBps : UInt64) : Except ProtoErr UInt64 := do
  if feeBps < minFeeBps || feeBps > maxFeeBps then
    throw .invalidMarketParams
  let n ← notional q p k
  ceilDivChecked (n.toNat * feeBps.toNat) bpsDenom.toNat

def maintenanceMargin (q mark k maxLeverage : UInt64) : Except ProtoErr UInt64 := do
  if maxLeverage == 0 || maxLeverage > maxLeverageCap then
    throw .invalidMarketParams
  let n ← notional q mark k
  ceilDivChecked n.toNat (2 * maxLeverage.toNat)

/-- FIFO partial-close margin release: floor(m_rem * q_close / q_rem), or full m_rem on final slice. -/
def partialCloseMarginRelease (marginRem qtyRem qtyClose : UInt64) : Except ProtoErr UInt64 := do
  if qtyRem.toNat == 0 || qtyClose.toNat == 0 || qtyClose.toNat > qtyRem.toNat then
    throw .invalidFormat
  if qtyClose == qtyRem then
    return marginRem
  else
    floorDivChecked (marginRem.toNat * qtyClose.toNat) qtyRem.toNat

/-- Compare unsigned ticks first, then compute signed gross PnL with Int128 intermediate check. -/
def grossPnl (side : Side) (q k entry exit : UInt64) : Except ProtoErr SignedNat := do
  let (diff, isGain) :=
    if exit.toNat ≥ entry.toNat then
      (exit.toNat - entry.toNat, side == .long)
    else
      (entry.toNat - exit.toNat, side == .short)
  let mag := q.toNat * k.toNat * diff
  if mag > i128MaxNat then
    throw .arithmeticOverflow
  return { neg := (!isGain) && (mag > 0), mag := mag }

/-- Exact signed addition of non-negative `margin` and `SignedNat` open PnL. -/
def computeEquity (margin : UInt64) (pnl : SignedNat) : SignedNat :=
  if pnl.neg then
    if pnl.mag > margin.toNat then
      { neg := true, mag := pnl.mag - margin.toNat }
    else
      { neg := false, mag := margin.toNat - pnl.mag }
  else
    { neg := false, mag := margin.toNat + pnl.mag }

/-- Strict inequality: `equity < maintenance`. -/
def isEquityBelow (equity : SignedNat) (maintenance : UInt64) : Bool :=
  if equity.neg then
    true
  else
    equity.mag < maintenance.toNat

/-! ### Largest-Remainder Pro-Rata Allocator -/

structure WinnerInput where
  lotId : UInt64
  owner : UInt64
  claim : UInt64
  deriving Repr, BEq, DecidableEq

structure AllocRow where
  lotId : UInt64
  owner : UInt64
  claim : UInt64
  base : Nat
  rem : Nat
  deriving Repr, BEq, DecidableEq

/-- Priority order for distributing residual micro-USDC: higher remainder first, tie-break by lower lotId. -/
def allocPriorityBefore (a b : AllocRow) : Bool :=
  (a.rem > b.rem) || (a.rem == b.rem && a.lotId.toNat < b.lotId.toNat)

def insertByOrder {α : Type} (lt : α → α → Bool) (x : α) : List α → List α
  | [] => [x]
  | y :: ys =>
    if lt x y then x :: y :: ys
    else y :: insertByOrder lt x ys

def sortByOrder {α : Type} (lt : α → α → Bool) : List α → List α
  | [] => []
  | x :: xs => insertByOrder lt x (sortByOrder lt xs)

def sumWinnerClaims : List WinnerInput → Nat
  | [] => 0
  | w :: ws => w.claim.toNat + sumWinnerClaims ws

def sumAllocBase : List AllocRow → Nat
  | [] => 0
  | r :: rs => r.base + sumAllocBase rs

def sumPayoutEntries : List PayoutEntry → Nat
  | [] => 0
  | e :: es => e.payout.toNat + sumPayoutEntries es

def addResidual (remCount : Nat) : List AllocRow → List AllocRow
  | [] => []
  | r :: rs =>
    match remCount with
    | 0 => r :: rs
    | n + 1 => { r with base := r.base + 1 } :: addResidual n rs

def payoutEntryLotBefore (a b : PayoutEntry) : Bool :=
  a.lotId.toNat < b.lotId.toNat

/-- Allocate `pool` across `winners` using largest-remainder floor + residual tie-break by ascending `lotId`.
    Safe for `W = 0` (skips division and returns `[]`). Requires `pool ≤ W` for UInt64 output bounds. -/
def allocateProRata (pool : UInt64) (winners : List WinnerInput) : List PayoutEntry :=
  let positiveWinners := winners.filter (fun w => w.claim.toNat > 0)
  let totalW := sumWinnerClaims positiveWinners
  if totalW == 0 then
    []
  else
    let effectiveP := Nat.min pool.toNat totalW
    let rows := positiveWinners.map (fun w =>
      let prod := effectiveP * w.claim.toNat
      { lotId := w.lotId
        owner := w.owner
        claim := w.claim
        base := prod / totalW
        rem := prod % totalW })
    let sumBase := sumAllocBase rows
    let residual := effectiveP - sumBase
    let prioritized := sortByOrder allocPriorityBefore rows
    let bumped := addResidual residual prioritized
    let entries := bumped.map (fun r =>
      { lotId := r.lotId
        owner := r.owner
        claim := r.claim
        payout := UInt64.ofNat r.base
        claimed := false })
    sortByOrder payoutEntryLotBefore entries

end SVMini.Impl
