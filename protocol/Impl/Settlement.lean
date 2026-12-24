/-
  Impl.Settlement
  Executable Lean 4 settlement core: liquidation evaluation, shortfall settlement finalization,
  single-claim payouts, market closing, and global vault conservation accounting.
-/
import Impl.Types
import Impl.Math

namespace SVMini.Impl

/-! ### Account & Market Table Helpers -/

def getBalance (accts : List AccountBalance) (id : UInt64) : UInt64 :=
  match accts with
  | [] => 0
  | a :: rest => if a.accountId == id then a.freeBalance else getBalance rest id

def creditAccount (accts : List AccountBalance) (id : UInt64) (amt : UInt64) :
    Except ProtoErr (List AccountBalance) :=
  match accts with
  | [] => .ok [{ accountId := id, freeBalance := amt }]
  | a :: rest =>
    if a.accountId == id then do
      let nextBal ← checkedAdd a.freeBalance amt
      return { a with freeBalance := nextBal } :: rest
    else do
      let rest' ← creditAccount rest id amt
      return a :: rest'

def debitAccount (accts : List AccountBalance) (id : UInt64) (amt : UInt64) :
    Except ProtoErr (List AccountBalance) :=
  match accts with
  | [] =>
    if amt.toNat == 0 then .ok []
    else .error .insufficientBalance
  | a :: rest =>
    if a.accountId == id then do
      let nextBal ← checkedSub a.freeBalance amt .insufficientBalance
      return { a with freeBalance := nextBal } :: rest
    else do
      let rest' ← debitAccount rest id amt
      return a :: rest'

def findMarket (markets : List MarketState) (mid : UInt64) : Option MarketState :=
  match markets with
  | [] => none
  | m :: rest => if m.marketId == mid then some m else findMarket rest mid

def replaceMarket (markets : List MarketState) (updated : MarketState) : List MarketState :=
  match markets with
  | [] => [updated]
  | m :: rest =>
    if m.marketId == updated.marketId then updated :: rest
    else m :: replaceMarket rest updated

/-! ### Global Accounting Totals (G01) -/

def sumFreeBalances : List AccountBalance → Nat
  | [] => 0
  | a :: rest => a.freeBalance.toNat + sumFreeBalances rest

def sumLotMargins : List Lot → Nat
  | [] => 0
  | l :: rest => l.margin.toNat + sumLotMargins rest

def sumMarketLocked : List MarketState → Nat
  | [] => 0
  | m :: rest => sumLotMargins m.lots + sumMarketLocked rest

def sumMarketPools : List MarketState → Nat
  | [] => 0
  | m :: rest => m.settlementPool.toNat + sumMarketPools rest

def totalVaultValue (st : SettlementState) : Nat :=
  sumFreeBalances st.accounts +
  sumMarketLocked st.markets +
  sumMarketPools st.markets +
  st.insuranceFund.toNat +
  st.feeVault.toNat +
  st.penaltyVault.toNat

def mirrored (a b : Lot) : Bool :=
  a.pairId == b.pairId && a.lotId != b.lotId && a.owner != b.owner &&
  a.side != b.side && a.qty == b.qty && a.entryPrice == b.entryPrice

def checkLot (lot : Lot) (k maxLev : UInt64) : Except ProtoErr Unit := do
  if lot.lotId == 0 || lot.leverage == 0 || lot.leverage > maxLev then
    throw .invalidFormat
  let _ ← notional lot.qty lot.entryPrice k

/-- Validate the bounded input before computing any settlement or allocating funds. -/
def checkSnapshot (m : MarketState) : Except ProtoErr Unit := do
  if m.k == 0 || m.maxLeverage == 0 || m.maxLeverage > maxLeverageCap ||
      m.feeBps < minFeeBps || m.feeBps > maxFeeBps || m.liqPenaltyBps != liqPenaltyBpsDefault then
    throw .invalidMarketParams
  if m.lots.length > 2 * maxActivePairs then
    throw .pairLimitExceeded
  if m.settlementPool != 0 || !m.payoutTable.isEmpty || !m.nonWinnerOwners.isEmpty then
    throw .invariantViolation
  for lot in m.lots do
    checkLot lot m.k m.maxLeverage
    if (m.lots.filter (·.lotId == lot.lotId)).length != 1 ||
        (m.lots.filter (·.pairId == lot.pairId)).length != 2 ||
        !m.lots.any (mirrored lot) then
      throw .invariantViolation

/-! ### Liquidation Evaluation -/

/-- Evaluate forced liquidation at `mark` for a lot and its mirrored counterparty lot.
    Equality (`equity == M_maint`) is NOT liquidatable. Close fee is 0. -/
def evalLiquidation (k maxLeverage liqPenaltyBps : UInt64)
    (lot cpLot : Lot) (mark : UInt64) : Except ProtoErr LiquidationResult := do
  if mark.toNat == 0 || lot.qty.toNat == 0 then
    throw .invalidFormat
  if liqPenaltyBps != liqPenaltyBpsDefault then throw .invalidMarketParams
  checkLot lot k maxLeverage
  checkLot cpLot k maxLeverage
  if !mirrored lot cpLot then throw .invariantViolation
  let maint ← maintenanceMargin lot.qty mark k maxLeverage
  let openPnl ← grossPnl lot.side lot.qty k lot.entryPrice mark
  let equity := computeEquity lot.margin openPnl
  let liq := isEquityBelow equity maint
  let nMark ← notional lot.qty mark k
  let rawPenalty ← ceilDivChecked (nMark.toNat * liqPenaltyBps.toNat) bpsDenom.toNat
  if !liq then
    let remaining ← ofNatChecked equity.mag
    return {
      liquidatable := false
      openPnl := openPnl
      equity := equity
      maintenanceMargin := maint
      coveredLoss := 0
      remainingPositiveEquity := remaining
      rawPenalty := rawPenalty
      penalty := 0
      takerReturned := 0
      counterpartyReturned := 0
      closeFee := 0
    }
  let (coveredLossNat, remPosEqNat, cpReturnedNat) :=
    if openPnl.neg then
      let cov := Nat.min lot.margin.toNat openPnl.mag
      let rem := lot.margin.toNat - cov
      (cov, rem, cpLot.margin.toNat + cov)
    else
      let cpCov := Nat.min cpLot.margin.toNat openPnl.mag
      let rem := lot.margin.toNat + cpCov
      (cpCov, rem, cpLot.margin.toNat - cpCov)
  let coveredLoss ← ofNatChecked coveredLossNat
  let remPosEq ← ofNatChecked remPosEqNat
  let cpReturned ← ofNatChecked cpReturnedNat
  let penaltyNat := Nat.min remPosEqNat rawPenalty.toNat
  let penalty ← ofNatChecked penaltyNat
  let takerReturned ← ofNatChecked (remPosEqNat - penaltyNat)
  return {
    liquidatable := true
    openPnl := openPnl
    equity := equity
    maintenanceMargin := maint
    coveredLoss := coveredLoss
    remainingPositiveEquity := remPosEq
    rawPenalty := rawPenalty
    penalty := penalty
    takerReturned := takerReturned
    counterpartyReturned := cpReturned
    closeFee := 0
  }

/-! ### Finalize Settlement -/

structure LotEval where
  lot : Lot
  collected : UInt64
  unused : UInt64
  claim : UInt64
  deriving Repr, BEq, DecidableEq

def evalLotAtFinal (k finalVal : UInt64) (lot : Lot) : Except ProtoErr LotEval := do
  let pnl ← grossPnl lot.side lot.qty k lot.entryPrice finalVal
  if pnl.neg then
    let collNat := Nat.min lot.margin.toNat pnl.mag
    let coll ← ofNatChecked collNat
    let unused ← ofNatChecked (lot.margin.toNat - collNat)
    return { lot := lot, collected := coll, unused := unused, claim := 0 }
  else
    let cl ← ofNatChecked pnl.mag
    return { lot := lot, collected := 0, unused := lot.margin, claim := cl }

def evalLotsAtFinal (k finalVal : UInt64) : List Lot → Except ProtoErr (List LotEval)
  | [] => .ok []
  | l :: ls => do
    let e ← evalLotAtFinal k finalVal l
    let rest ← evalLotsAtFinal k finalVal ls
    return e :: rest

def sumCollected : List LotEval → Nat
  | [] => 0
  | e :: es => e.collected.toNat + sumCollected es

def sumUnused : List LotEval → Nat
  | [] => 0
  | e :: es => e.unused.toNat + sumUnused es

def sumClaimsEval : List LotEval → Nat
  | [] => 0
  | e :: es => e.claim.toNat + sumClaimsEval es

def creditUnusedMargins (accts : List AccountBalance) :
    List LotEval → Except ProtoErr (List AccountBalance)
  | [] => .ok accts
  | e :: es => do
    let accts' ←
      if e.unused.toNat > 0 then
        creditAccount accts e.lot.owner e.unused
      else
        .ok accts
    creditUnusedMargins accts' es

/-- Execute `finalize_settlement` on a `Proposed` market:
    1. Compute per-lot losses (capped at margin), unused margins, and gross claims.
    2. Validate explicit insurance contribution `<= min(insuranceFund, shortfall)`.
    3. Return unused margins directly to owners' free balances.
    4. Move collected losses + insurance contribution into `market.settlementPool`.
    5. Freeze largest-remainder payout table and transition `Proposed → Final`.
    Repeated calls on `Final`/`Closed` fail with `ERR_ALREADY_FINALIZED` (G13). -/
def finalizeSettlement (st : SettlementState) (marketId : UInt64)
    (insuranceContribution : UInt64) : Except ProtoErr (SettlementState × FinalizeSummary) := do
  let some m := findMarket st.markets marketId
    | throw .marketNotFound
  if m.status == .final || m.status == .closed then
    throw .alreadyFinalized
  if m.status != .proposed then
    throw .invalidStateTransition
  let some finalVal := m.finalValue
    | throw .invalidStateTransition
  checkSnapshot m
  let evals ← evalLotsAtFinal m.k finalVal m.lots
  let totalCollected ← ofNatChecked (sumCollected evals)
  let grossClaims ← ofNatChecked (sumClaimsEval evals)
  let shortfallNat := if grossClaims.toNat > totalCollected.toNat then grossClaims.toNat - totalCollected.toNat else 0
  let shortfall ← ofNatChecked shortfallNat
  if insuranceContribution.toNat > st.insuranceFund.toNat || insuranceContribution.toNat > shortfallNat then
    throw .insuranceExceedsLimit
  let available ← checkedAdd totalCollected insuranceContribution
  let payoutPoolNat := Nat.min grossClaims.toNat available.toNat
  let payoutPool ← ofNatChecked payoutPoolNat
  if totalCollected > grossClaims then throw .invariantViolation
  let newInsuranceFund ← checkedSub st.insuranceFund insuranceContribution .insuranceExceedsLimit
  let winners := evals.filterMap (fun e =>
    if e.claim.toNat > 0 then
      some { lotId := e.lot.lotId, owner := e.lot.owner, claim := e.claim : WinnerInput }
    else
      none)
  let table := allocateProRata payoutPool winners
  let accounts' ← creditUnusedMargins st.accounts evals
  let m' : MarketState := {
    m with
    status := .final
    settlementPool := payoutPool
    nonWinnerOwners := evals.filterMap fun e =>
      if e.claim == 0 then some (e.lot.lotId, e.lot.owner) else none
    lots := []
    payoutTable := table
  }
  let st' : SettlementState := {
    st with
    accounts := accounts'
    markets := replaceMarket st.markets m'
    insuranceFund := newInsuranceFund
  }
  let summary : FinalizeSummary := {
    grossClaimsTotal := grossClaims
    collectedLossesTotal := totalCollected
    shortfall := shortfall
    insuranceContribution := insuranceContribution
    payoutPool := payoutPool
    payoutTable := table
  }
  return (st', summary)

/-! ### Claim Payout & Close Market -/

def findPayoutEntry (table : List PayoutEntry) (lotId : UInt64) : Option PayoutEntry :=
  match table with
  | [] => none
  | e :: rest => if e.lotId == lotId then some e else findPayoutEntry rest lotId

def markPayoutClaimed (table : List PayoutEntry) (lotId : UInt64) : List PayoutEntry :=
  match table with
  | [] => []
  | e :: rest =>
    if e.lotId == lotId then { e with claimed := true } :: rest
    else e :: markPayoutClaimed rest lotId

/-- Claim frozen payout for `lotId` in a `Final` market. Authorized owner only; at most once (G04). -/
def claimPayout (st : SettlementState) (marketId lotId actor : UInt64) :
    Except ProtoErr (SettlementState × UInt64) := do
  let some m := findMarket st.markets marketId
    | throw .marketNotFound
  if m.status != .final then
    throw .invalidStateTransition
  let some entry := findPayoutEntry m.payoutTable lotId
    | match m.nonWinnerOwners.lookup lotId with
      | none => throw .lotNotFound
      | some owner => throw (if owner == actor then .nothingToClaim else .unauthorized)
  if entry.owner != actor then
    throw .unauthorized
  if entry.claimed then
    throw .alreadyClaimed
  if entry.payout.toNat == 0 then
    throw .nothingToClaim
  let newPool ← checkedSub m.settlementPool entry.payout .invariantViolation
  let accounts' ← creditAccount st.accounts actor entry.payout
  let m' : MarketState := {
    m with
    settlementPool := newPool
    payoutTable := markPayoutClaimed m.payoutTable lotId
  }
  let st' : SettlementState := {
    st with
    accounts := accounts'
    markets := replaceMarket st.markets m'
  }
  return (st', entry.payout)

def allPositiveClaimed : List PayoutEntry → Bool
  | [] => true
  | e :: rest => (e.payout.toNat == 0 || e.claimed) && allPositiveClaimed rest

/-- Close a `Final` market once every positive payout is claimed and `settlementPool == 0`. -/
def closeMarket (st : SettlementState) (marketId : UInt64) : Except ProtoErr SettlementState := do
  let some m := findMarket st.markets marketId
    | throw .marketNotFound
  if m.status != .final then
    throw .invalidStateTransition
  if m.settlementPool.toNat != 0 || !allPositiveClaimed m.payoutTable then
    throw .unclaimedPayouts
  let m' : MarketState := { m with status := .closed }
  return { st with markets := replaceMarket st.markets m' }

/-- Run a sequence of `(lotId, actor)` claims against a finalized market. -/
def claimMany (st : SettlementState) (marketId : UInt64) :
    List (UInt64 × UInt64) → Except ProtoErr (SettlementState × List (UInt64 × UInt64))
  | [] => .ok (st, [])
  | (lid, actor) :: rest => do
    let (st1, paid) ← claimPayout st marketId lid actor
    let (st2, more) ← claimMany st1 marketId rest
    return (st2, (lid, paid) :: more)

end SVMini.Impl
