/-
  Impl.Lifecycle
  Executable Lean 4 full 18-action lifecycle state machine for svmini.v1.
  Pure integer arithmetic (zero floats), checked UInt64 bounds, deterministic two-maker RFQ,
  FIFO partial/full close, forced liquidation, oracle resolution, shortfall settlement,
  and single-claim payouts layered directly over Impl.Settlement.
-/
import Impl.Settlement

namespace SVMini.Impl

abbrev rfqTtlSeconds : UInt64 := 30
abbrev quoteTtlSeconds : UInt64 := 10

structure MakerOverride where
  marketId : UInt64
  enabled : Bool := true
  bidOverride : Option UInt64 := none
  askOverride : Option UInt64 := none
  makerLevOverride : Option UInt64 := none
  deriving Repr, BEq, DecidableEq

structure MakerConfig where
  makerId : UInt64
  enabled : Bool := true
  bidOffsetTicks : UInt64 := 0
  askOffsetTicks : UInt64 := 0
  makerLeverage : UInt64 := 5
  overrides : List MakerOverride := []
  deriving Repr, BEq, DecidableEq

structure CloseSlice where
  lotId : UInt64
  qty : UInt64
  exitPrice : UInt64
  deriving Repr, BEq, DecidableEq

structure Quote where
  quoteId : UInt64
  marketId : UInt64
  requester : UInt64
  isOpen : Bool
  side : Side
  qty : UInt64
  leverage : UInt64
  limitPrice : UInt64
  makerId : UInt64
  makerLeverage : UInt64
  price : UInt64
  marketVersion : UInt64
  createdAt : UInt64
  rfqExpiresAt : UInt64
  quoteExpiresAt : UInt64
  consumed : Bool
  closeSlices : List CloseSlice
  deriving Repr, BEq, DecidableEq

structure MarketMeta where
  marketId : UInt64
  closeOnlyAt : UInt64
  cutoff : UInt64
  version : UInt64
  rulesHash : UInt64
  takerLots : List (UInt64 × UInt64 × UInt64) := []
  retiredLots : List (UInt64 × UInt64) := []
  deriving Repr, BEq, DecidableEq

structure LifecycleState where
  core : SettlementState
  clockTs : UInt64
  makers : List MakerConfig
  marketMetas : List MarketMeta
  quotes : List Quote
  nextLotId : UInt64
  nextPairId : UInt64
  nextQuoteId : UInt64
  simActors : List UInt64
  keeperActors : List UInt64
  oracleActors : List UInt64
  resolverActors : List UInt64
  deriving Repr, BEq, DecidableEq

inductive Action where
  | deposit (actor account amount : UInt64)
  | withdraw (actor account amount : UInt64)
  | fundInsurance (actor amount : UInt64)
  | createMarket (actor marketId k maxLev feeBps liqPenBps closeOnlyAt cutoff rulesHash : UInt64)
  | activateMarket (actor marketId initialMark : UInt64)
  | advanceClock (actor newTs : UInt64)
  | updateMark (actor marketId mark : UInt64)
  | requestQuote (actor marketId : UInt64) (isOpen : Bool) (side : Side) (qty leverage limitPrice : UInt64)
  | openPosition (actor marketId quoteId : UInt64) (side : Side) (qty leverage limitPrice : UInt64)
  | addMargin (actor marketId lotId amount : UInt64)
  | removeMargin (actor marketId lotId amount : UInt64)
  | closePosition (actor marketId quoteId qty limitPrice : UInt64)
  | liquidatePosition (actor marketId lotId : UInt64)
  | proposeResolution (actor marketId finalValue rulesHash pubTs : UInt64) (evidenceValid : Bool)
  | holdResolution (actor marketId : UInt64)
  | finalizeSettlement (actor marketId insContrib : UInt64)
  | claimPayout (actor marketId lotId : UInt64)
  | closeMarket (actor marketId : UInt64)
  deriving Repr, BEq, DecidableEq

def Action.targetMarket : Action → Option UInt64
  | .deposit _ _ _ => none
  | .withdraw _ _ _ => none
  | .fundInsurance _ _ => none
  | .createMarket _ mid _ _ _ _ _ _ _ => some mid
  | .activateMarket _ mid _ => some mid
  | .advanceClock _ _ => none
  | .updateMark _ mid _ => some mid
  | .requestQuote _ mid _ _ _ _ _ => some mid
  | .openPosition _ mid _ _ _ _ _ => some mid
  | .addMargin _ mid _ _ => some mid
  | .removeMargin _ mid _ _ => some mid
  | .closePosition _ mid _ _ _ => some mid
  | .liquidatePosition _ mid _ => some mid
  | .proposeResolution _ mid _ _ _ _ => some mid
  | .holdResolution _ mid => some mid
  | .finalizeSettlement _ mid _ => some mid
  | .claimPayout _ mid _ => some mid
  | .closeMarket _ mid => some mid

def emptyLifecycleState (clockTs : UInt64) (makers : List MakerConfig)
    (simActors keeperActors oracleActors resolverActors : List UInt64) : LifecycleState :=
  { core := {
      accounts := []
      markets := []
      insuranceFund := 0
      feeVault := 0
      penaltyVault := 0
      totalExternalDeposits := 0
      totalExternalWithdrawals := 0
    }
    clockTs := clockTs
    makers := makers
    marketMetas := []
    quotes := []
    nextLotId := 1
    nextPairId := 1
    nextQuoteId := 1
    simActors := simActors
    keeperActors := keeperActors
    oracleActors := oracleActors
    resolverActors := resolverActors }

/-! ### Lookup & Mutation Helpers -/

def priceWithinMarkBand (price mark : UInt64) : Bool :=
  5 * price.toNat ≥ 4 * mark.toNat && 5 * price.toNat ≤ 6 * mark.toNat

def findMarketMeta (metas : List MarketMeta) (mid : UInt64) : Option MarketMeta :=
  match metas with
  | [] => none
  | m :: rest => if m.marketId == mid then some m else findMarketMeta rest mid

def replaceMarketMeta (metas : List MarketMeta) (updated : MarketMeta) : List MarketMeta :=
  match metas with
  | [] => [updated]
  | m :: rest =>
    if m.marketId == updated.marketId then updated :: rest
    else m :: replaceMarketMeta rest updated

def findQuote (qs : List Quote) (qid : UInt64) : Option Quote :=
  match qs with
  | [] => none
  | q :: rest => if q.quoteId == qid then some q else findQuote rest qid

def markQuoteConsumed (qs : List Quote) (qid : UInt64) : List Quote :=
  match qs with
  | [] => []
  | q :: rest =>
    if q.quoteId == qid then { q with consumed := true } :: rest
    else q :: markQuoteConsumed rest qid

def findLot (lots : List Lot) (lid : UInt64) : Option Lot :=
  match lots with
  | [] => none
  | l :: rest => if l.lotId == lid then some l else findLot rest lid

def findCounterparty (lots : List Lot) (pairId lotId : UInt64) : Option Lot :=
  match lots with
  | [] => none
  | l :: rest =>
    if l.pairId == pairId && l.lotId != lotId then some l
    else findCounterparty rest pairId lotId

def setLotMargin (lots : List Lot) (lid newMargin : UInt64) : List Lot :=
  match lots with
  | [] => []
  | l :: rest =>
    if l.lotId == lid then { l with margin := newMargin } :: rest
    else l :: setLotMargin rest lid newMargin

def setLotQtyMargin (lots : List Lot) (lid newQty newMargin : UInt64) : List Lot :=
  match lots with
  | [] => []
  | l :: rest =>
    if l.lotId == lid then { l with qty := newQty, margin := newMargin } :: rest
    else l :: setLotQtyMargin rest lid newQty newMargin

def eraseFirstLot (lots : List Lot) (lid : UInt64) : List Lot :=
  match lots with
  | [] => []
  | l :: rest =>
    if l.lotId == lid then rest
    else l :: eraseFirstLot rest lid

def findMakerOverride (ovs : List MakerOverride) (mid : UInt64) : Option MakerOverride :=
  match ovs with
  | [] => none
  | o :: rest => if o.marketId == mid then some o else findMakerOverride rest mid

def makerQuotePrice (mk : MakerConfig) (m : MarketState) (isBuy : Bool) : Option UInt64 :=
  if !mk.enabled || m.mark == 0 then
    none
  else
    match findMakerOverride mk.overrides m.marketId with
    | some ov =>
      if !ov.enabled then none
      else if isBuy then
        match ov.askOverride with
        | some p => some p
        | none =>
          if m.mark.toNat + mk.askOffsetTicks.toNat ≤ u64MaxNat then
            some (UInt64.ofNat (m.mark.toNat + mk.askOffsetTicks.toNat))
          else none
      else
        match ov.bidOverride with
        | some p => some p
        | none =>
          if mk.bidOffsetTicks.toNat ≤ m.mark.toNat then
            some (UInt64.ofNat (m.mark.toNat - mk.bidOffsetTicks.toNat))
          else none
    | none =>
      if isBuy then
        if m.mark.toNat + mk.askOffsetTicks.toNat ≤ u64MaxNat then
          some (UInt64.ofNat (m.mark.toNat + mk.askOffsetTicks.toNat))
        else none
      else
        if mk.bidOffsetTicks.toNat ≤ m.mark.toNat then
          some (UInt64.ofNat (m.mark.toNat - mk.bidOffsetTicks.toNat))
        else none

def makerEffectiveLeverage (mk : MakerConfig) (m : MarketState) : UInt64 :=
  match findMakerOverride mk.overrides m.marketId with
  | some ov =>
    match ov.makerLevOverride with
    | some lv => lv
    | none => if mk.makerLeverage ≤ m.maxLeverage then mk.makerLeverage else m.maxLeverage
  | none => if mk.makerLeverage ≤ m.maxLeverage then mk.makerLeverage else m.maxLeverage

def isTakerLot (mm : MarketMeta) (lid : UInt64) : Bool :=
  mm.takerLots.any (fun t => t.1 == lid)

def makerOfTakerLot (mm : MarketMeta) (lid : UInt64) : Option UInt64 :=
  (mm.takerLots.find? (fun t => t.1 == lid)).map (fun t => t.2.2)

def lotIdBefore (a b : Lot) : Bool := a.lotId.toNat < b.lotId.toNat

def collectFifoSlices (rem : UInt64) : List Lot → List (UInt64 × UInt64)
  | [] => []
  | l :: rest =>
    if rem == 0 then []
    else
      let take := if rem ≤ l.qty then rem else l.qty
      let rem' := rem - take
      if rem' == 0 then [(l.lotId, take)]
      else (l.lotId, take) :: collectFifoSlices rem' rest

def sumSliceQty : List (UInt64 × UInt64) → Nat
  | [] => 0
  | (_, q) :: rest => q.toNat + sumSliceQty rest

def fifoSlices (m : MarketState) (mm : MarketMeta) (actor : UInt64) (side : Side) (qty : UInt64) :
    List (UInt64 × UInt64) :=
  let eligible := (sortByOrder lotIdBefore m.lots).filter (fun l =>
    l.owner == actor && isTakerLot mm l.lotId && l.side == side)
  let slices := collectFifoSlices qty eligible
  if sumSliceQty slices == qty.toNat then slices else []

structure MakerCand where
  makerId : UInt64
  price : UInt64
  makerLev : UInt64
  deriving Repr, BEq, DecidableEq

def findCand (cs : List MakerCand) (mid : UInt64) : Option MakerCand :=
  match cs with
  | [] => none
  | c :: rest => if c.makerId == mid then some c else findCand rest mid

def evalMakerCandidates (accts : List AccountBalance) (m : MarketState)
    (actor : UInt64) (isOpen isBuy : Bool) (qty limitPrice : UInt64) :
    List MakerConfig → (List MakerCand × Bool)
  | [] => ([], false)
  | mk :: rest =>
    let (tailCands, tailOv) := evalMakerCandidates accts m actor isOpen isBuy qty limitPrice rest
    if mk.makerId == actor then
      (tailCands, tailOv)
    else
      match makerQuotePrice mk m isBuy with
      | none => (tailCands, tailOv)
      | some price =>
        if price == 0 || !priceWithinMarkBand price m.mark then
          (tailCands, tailOv)
        else if (isBuy && price > limitPrice) || (!isBuy && price < limitPrice) then
          (tailCands, tailOv)
        else
          let mLev := makerEffectiveLeverage mk m
          if mLev == 0 || mLev > m.maxLeverage then
            (tailCands, tailOv)
          else if isOpen then
            match openingMargin qty price m.k mLev with
            | .error .arithmeticOverflow => (tailCands, true)
            | .error _ => (tailCands, tailOv)
            | .ok mMargin =>
              if getBalance accts mk.makerId ≥ mMargin then
                ({ makerId := mk.makerId, price := price, makerLev := mLev } :: tailCands, tailOv)
              else
                (tailCands, tailOv)
          else
            ({ makerId := mk.makerId, price := price, makerLev := mLev } :: tailCands, tailOv)

def candBetter (preferLower : Bool) (a b : MakerCand) : Bool :=
  if preferLower then
    a.price < b.price || (a.price == b.price && a.makerId < b.makerId)
  else
    a.price > b.price || (a.price == b.price && a.makerId < b.makerId)

def bestCand (preferLower : Bool) : List MakerCand → Option MakerCand
  | [] => none
  | [c] => some c
  | c :: rest =>
    match bestCand preferLower rest with
    | none => some c
    | some b => if candBetter preferLower c b then some c else some b

def buildCloseSlices (mm : MarketMeta) (cands : List MakerCand) :
    List (UInt64 × UInt64) → Option (List CloseSlice × List MakerCand)
  | [] => some ([], [])
  | (lid, take) :: rest =>
    match makerOfTakerLot mm lid with
    | none => none
    | some mid =>
      match findCand cands mid with
      | none => none
      | some c =>
        match buildCloseSlices mm cands rest with
        | none => none
        | some (slRest, cRest) =>
          some ({ lotId := lid, qty := take, exitPrice := c.price } :: slRest, c :: cRest)

def sumCloseNotional (k : UInt64) : List CloseSlice → Except ProtoErr UInt64
  | [] => .ok 0
  | s :: rest => do
    let n ← notional s.qty s.exitPrice k
    let restN ← sumCloseNotional k rest
    checkedAdd n restN

/-! ### Voluntary Close Slice Application -/

structure CloseSliceOutcome where
  lots : List Lot
  takerLots : List (UInt64 × UInt64 × UInt64)
  retiredLots : List (UInt64 × UInt64)
  takerReturn : UInt64
  makerOwner : UInt64
  makerReturn : UInt64
  sliceFee : UInt64
  relTaker : UInt64
  relMaker : UInt64
  deriving Repr, BEq, DecidableEq

def settleCloseSlicePnl (mRelT mRelM : UInt64) (pnlT : SignedNat) :
    Except ProtoErr (UInt64 × UInt64) :=
  if pnlT.neg then do
    if pnlT.mag > mRelT.toNat then
      throw .insufficientCollateral
    let loss ← ofNatChecked pnlT.mag
    let tr ← checkedSub mRelT loss .insufficientCollateral
    let mr ← checkedAdd mRelM loss
    return (tr, mr)
  else do
    if pnlT.mag > mRelM.toNat then
      throw .insufficientCollateral
    let gain ← ofNatChecked pnlT.mag
    let tr ← checkedAdd mRelT gain
    let mr ← checkedSub mRelM gain .insufficientCollateral
    return (tr, mr)

def applyCloseSlice (k feeBps : UInt64) (lots : List Lot)
    (takerLots : List (UInt64 × UInt64 × UInt64)) (retiredLots : List (UInt64 × UInt64))
    (sl : CloseSlice) : Except ProtoErr CloseSliceOutcome := do
  let some lt := findLot lots sl.lotId
    | throw .lotNotFound
  let some cp := findCounterparty lots lt.pairId lt.lotId
    | throw .lotNotFound
  if lt.qty ≠ cp.qty ∨ findLot lots cp.lotId ≠ some cp then
    throw .invariantViolation
  let mRelT ← partialCloseMarginRelease lt.margin lt.qty sl.qty
  let mRelM ← partialCloseMarginRelease cp.margin cp.qty sl.qty
  let sliceFee ← tradingFee sl.qty sl.exitPrice k feeBps
  let pnlT ← grossPnl lt.side sl.qty k lt.entryPrice sl.exitPrice
  let (tRet, mRet) ← settleCloseSlicePnl mRelT mRelM pnlT
  let newQtyT ← checkedSub lt.qty sl.qty .invalidFormat
  let newMarginT ← checkedSub lt.margin mRelT .invariantViolation
  let newQtyC ← checkedSub cp.qty sl.qty .invalidFormat
  let newMarginC ← checkedSub cp.margin mRelM .invariantViolation
  let (lots', takerLots', retired') :=
    if newQtyT == 0 then
      let l1 := eraseFirstLot lots lt.lotId
      let l2 := eraseFirstLot l1 cp.lotId
      let tl' := takerLots.filter (fun t => t.1 != lt.lotId)
      let ret' := (lt.lotId, lt.owner) :: (cp.lotId, cp.owner) :: retiredLots
      (l2, tl', ret')
    else
      let l1 := setLotQtyMargin lots lt.lotId newQtyT newMarginT
      let l2 := setLotQtyMargin l1 cp.lotId newQtyC newMarginC
      (l2, takerLots, retiredLots)
  return {
    lots := lots'
    takerLots := takerLots'
    retiredLots := retired'
    takerReturn := tRet
    makerOwner := cp.owner
    makerReturn := mRet
    sliceFee := sliceFee
    relTaker := mRelT
    relMaker := mRelM
  }

structure CloseAcc where
  lots : List Lot
  takerLots : List (UInt64 × UInt64 × UInt64)
  retiredLots : List (UInt64 × UInt64)
  accounts : List AccountBalance
  totalTakerLockedRel : UInt64
  totalTakerProceeds : UInt64
  totalCloseFee : UInt64
  makerLockedRel : List (UInt64 × UInt64)
  makerProceeds : List (UInt64 × UInt64)
  deriving Repr, BEq, DecidableEq

def addPairBucket (xs : List (UInt64 × UInt64)) (key amt : UInt64) :
    Except ProtoErr (List (UInt64 × UInt64)) :=
  match xs with
  | [] => .ok [(key, amt)]
  | (k, v) :: rest =>
    if k == key then do
      let v' ← checkedAdd v amt
      return (k, v') :: rest
    else do
      let rest' ← addPairBucket rest key amt
      return (k, v) :: rest'

def creditMakerBuckets (accts : List AccountBalance) :
    List (UInt64 × UInt64) → Except ProtoErr (List AccountBalance)
  | [] => .ok accts
  | (owner, amt) :: rest => do
    let accts' ← if amt.toNat > 0 then creditAccount accts owner amt else .ok accts
    creditMakerBuckets accts' rest

def applyCloseSlices (k feeBps : UInt64) (acc : CloseAcc) :
    List CloseSlice → Except ProtoErr CloseAcc
  | [] => .ok acc
  | sl :: rest => do
    let out ← applyCloseSlice k feeBps acc.lots acc.takerLots acc.retiredLots sl
    let totRel ← checkedAdd acc.totalTakerLockedRel out.relTaker
    let totProc ← checkedAdd acc.totalTakerProceeds out.takerReturn
    let totFee ← checkedAdd acc.totalCloseFee out.sliceFee
    let mRel' ← addPairBucket acc.makerLockedRel out.makerOwner out.relMaker
    let mProc' ← addPairBucket acc.makerProceeds out.makerOwner out.makerReturn
    let acc' : CloseAcc := {
      lots := out.lots
      takerLots := out.takerLots
      retiredLots := out.retiredLots
      accounts := acc.accounts
      totalTakerLockedRel := totRel
      totalTakerProceeds := totProc
      totalCloseFee := totFee
      makerLockedRel := mRel'
      makerProceeds := mProc'
    }
    applyCloseSlices k feeBps acc' rest

def creditIfPos (accts : List AccountBalance) (id amt : UInt64) :
    Except ProtoErr (List AccountBalance) :=
  if amt.toNat > 0 then creditAccount accts id amt else .ok accts

def applyTakerCloseNet (accts : List AccountBalance) (actor proceeds fee : UInt64) :
    Except ProtoErr (List AccountBalance) :=
  if proceeds ≥ fee then
    creditIfPos accts actor (proceeds - fee)
  else
    match debitAccount accts actor (fee - proceeds) with
    | .ok a => .ok a
    | .error _ => .error .insufficientCollateral

def selectQuoteResult (m : MarketState) (mm : MarketMeta) (isOpen isBuy : Bool)
    (cands : List MakerCand) (fifo : List (UInt64 × UInt64)) :
    Except ProtoErr (MakerCand × List CloseSlice) :=
  if isOpen then do
    let some best := bestCand isBuy cands | throw .noQuote
    pure (best, [])
  else do
    let some (cls, reqCands) := buildCloseSlices mm cands fifo | throw .noQuote
    let some worst := bestCand (!isBuy) reqCands | throw .noQuote
    let _ ← sumCloseNotional m.k cls
    pure (worst, cls)

def advanceMarketClock (metas : List MarketMeta) (newTs : UInt64) (m : MarketState) : MarketState :=
  match findMarketMeta metas m.marketId with
  | none => m
  | some mm =>
    if m.status == .openMarket && mm.closeOnlyAt ≤ newTs && newTs < mm.cutoff then
      { m with status := .closeOnly }
    else if (m.status == .openMarket || m.status == .closeOnly) && mm.cutoff ≤ newTs then
      { m with status := .locked }
    else
      m

/-! ### Executable 18-Action Transition Function -/

def lifecycleStep (st : LifecycleState) (act : Action) : Except ProtoErr LifecycleState :=
  match act with
  | .deposit actor account amount => do
    if amount == 0 then throw .invalidFormat
    if actor != account then throw .unauthorized
    let accts' ← creditAccount st.core.accounts account amount
    let extDep' ← checkedAdd st.core.totalExternalDeposits amount
    return { st with core := { st.core with accounts := accts', totalExternalDeposits := extDep' } }

  | .withdraw actor account amount => do
    if amount == 0 then throw .invalidFormat
    if actor != account then throw .unauthorized
    let accts' ← debitAccount st.core.accounts account amount
    let extWdr' ← checkedAdd st.core.totalExternalWithdrawals amount
    return { st with core := { st.core with accounts := accts', totalExternalWithdrawals := extWdr' } }

  | .fundInsurance actor amount => do
    if amount == 0 then throw .invalidFormat
    if !st.simActors.contains actor then throw .unauthorized
    let ins' ← checkedAdd st.core.insuranceFund amount
    let extDep' ← checkedAdd st.core.totalExternalDeposits amount
    return { st with core := { st.core with insuranceFund := ins', totalExternalDeposits := extDep' } }

  | .createMarket actor marketId k maxLev feeBps liqPenBps closeOnlyAt cutoff rulesHash => do
    if !st.simActors.contains actor then throw .unauthorized
    if marketId == 0 then throw .invalidFormat
    if (findMarket st.core.markets marketId).isSome then throw .marketExists
    if k == 0 then throw .invalidFormat
    if maxLev == 0 || maxLev > maxLeverageCap || feeBps < minFeeBps || feeBps > maxFeeBps ||
        liqPenBps != liqPenaltyBpsDefault || closeOnlyAt ≥ cutoff then
      throw .invalidMarketParams
    let m : MarketState := {
      marketId := marketId, k := k, maxLeverage := maxLev, feeBps := feeBps,
      liqPenaltyBps := liqPenBps, status := .created, mark := 0, finalValue := none,
      settlementPool := 0, lots := [], payoutTable := [], nonWinnerOwners := []
    }
    let mm : MarketMeta := {
      marketId := marketId, closeOnlyAt := closeOnlyAt, cutoff := cutoff,
      version := 0, rulesHash := rulesHash, takerLots := [], retiredLots := []
    }
    return {
      st with
      core := { st.core with markets := m :: st.core.markets }
      marketMetas := mm :: st.marketMetas
    }

  | .activateMarket actor marketId initialMark => do
    if !st.simActors.contains actor then throw .unauthorized
    let some m := findMarket st.core.markets marketId | throw .marketNotFound
    let some mm := findMarketMeta st.marketMetas marketId | throw .marketNotFound
    if m.status != .created then throw .rulesImmutable
    if initialMark == 0 then throw .invalidFormat
    if st.clockTs ≥ mm.closeOnlyAt then throw .invalidStateTransition
    let m' : MarketState := { m with mark := initialMark, status := .openMarket }
    let mm' : MarketMeta := { mm with version := 1 }
    return {
      st with
      core := { st.core with markets := replaceMarket st.core.markets m' }
      marketMetas := replaceMarketMeta st.marketMetas mm'
    }

  | .advanceClock actor newTs => do
    if !st.simActors.contains actor then throw .unauthorized
    if newTs < st.clockTs then throw .clockRegression
    let markets' := st.core.markets.map (advanceMarketClock st.marketMetas newTs)
    return { st with core := { st.core with markets := markets' }, clockTs := newTs }

  | .updateMark actor marketId mark => do
    if !st.simActors.contains actor then throw .unauthorized
    let some m := findMarket st.core.markets marketId | throw .marketNotFound
    let some mm := findMarketMeta st.marketMetas marketId | throw .marketNotFound
    if m.status == .locked || st.clockTs ≥ mm.cutoff then throw .marketLocked
    if m.status != .openMarket && m.status != .closeOnly then throw .invalidStateTransition
    if mark == 0 then throw .invalidFormat
    let nextVer ← checkedAdd mm.version 1
    let m' : MarketState := { m with mark := mark }
    let mm' : MarketMeta := { mm with version := nextVer }
    return {
      st with
      core := { st.core with markets := replaceMarket st.core.markets m' }
      marketMetas := replaceMarketMeta st.marketMetas mm'
    }

  | .requestQuote actor marketId isOpen side qty leverage limitPrice => do
    let some m := findMarket st.core.markets marketId | throw .marketNotFound
    let some mm := findMarketMeta st.marketMetas marketId | throw .marketNotFound
    if m.status == .locked || st.clockTs ≥ mm.cutoff then throw .marketLocked
    if m.status != .openMarket && m.status != .closeOnly then throw .invalidStateTransition
    if isOpen && (m.status == .closeOnly || st.clockTs ≥ mm.closeOnlyAt) then throw .marketCloseOnly
    if qty == 0 then throw .invalidFormat
    if leverage == 0 || leverage > m.maxLeverage then throw .invalidMarketParams
    if limitPrice == 0 then throw .invalidFormat
    let fifo := if isOpen then [] else fifoSlices m mm actor side qty
    if !isOpen && fifo.isEmpty then throw .lotNotFound
    let isBuy := (isOpen && side == .long) || (!isOpen && side == .short)
    let (cands, sawOv) := evalMakerCandidates st.core.accounts m actor isOpen isBuy qty limitPrice st.makers
    if cands.isEmpty && sawOv then throw .arithmeticOverflow
    if cands.isEmpty then throw .noQuote
    let (chosen, closeSlices) ← selectQuoteResult m mm isOpen isBuy cands fifo
    let rfqExp ← checkedAdd st.clockTs rfqTtlSeconds
    let qExp ← checkedAdd st.clockTs quoteTtlSeconds
    let nextQid ← checkedAdd st.nextQuoteId 1
    let q : Quote := {
      quoteId := st.nextQuoteId
      marketId := marketId
      requester := actor
      isOpen := isOpen
      side := side
      qty := qty
      leverage := leverage
      limitPrice := limitPrice
      makerId := chosen.makerId
      makerLeverage := chosen.makerLev
      price := chosen.price
      marketVersion := mm.version
      createdAt := st.clockTs
      rfqExpiresAt := rfqExp
      quoteExpiresAt := qExp
      consumed := false
      closeSlices := closeSlices
    }
    return { st with quotes := q :: st.quotes, nextQuoteId := nextQid }

  | .openPosition actor marketId quoteId side qty leverage limitPrice => do
    let some m := findMarket st.core.markets marketId | throw .marketNotFound
    let some mm := findMarketMeta st.marketMetas marketId | throw .marketNotFound
    if m.status == .locked || st.clockTs ≥ mm.cutoff then throw .marketLocked
    if m.status == .closeOnly || st.clockTs ≥ mm.closeOnlyAt then throw .marketCloseOnly
    if m.status != .openMarket then throw .invalidStateTransition
    if qty == 0 then throw .invalidFormat
    if leverage == 0 || leverage > m.maxLeverage then throw .invalidMarketParams
    if limitPrice == 0 then throw .invalidFormat
    let some q := findQuote st.quotes quoteId | throw .quoteExpired
    if q.consumed || st.clockTs ≥ q.rfqExpiresAt || st.clockTs ≥ q.quoteExpiresAt then
      throw .quoteExpired
    if q.requester != actor then throw .unauthorized
    if q.marketId != marketId || !q.isOpen || q.side != side || q.qty != qty || q.leverage != leverage then
      throw .invalidFormat
    if q.marketVersion != mm.version then throw .marketVersionMismatch
    if !priceWithinMarkBand q.price m.mark then throw .priceOutOfBand
    let isBuy := side == .long
    if (isBuy && q.price > limitPrice) || (!isBuy && q.price < limitPrice) then
      throw .priceOutOfBand
    if m.lots.length + 2 > 2 * maxActivePairs then throw .pairLimitExceeded
    let oppSide := match side with | .long => Side.short | .short => Side.long
    if m.lots.any (fun l => l.owner == actor && isTakerLot mm l.lotId && l.side == oppSide) then
      throw .oppositeSideOpen
    if q.makerId == actor then throw .unauthorized
    let _ ← notional qty q.price m.k
    let takerMargin ← openingMargin qty q.price m.k leverage
    let openFee ← tradingFee qty q.price m.k m.feeBps
    let makerMargin ← openingMargin qty q.price m.k q.makerLeverage
    let takerNeed ← checkedAdd takerMargin openFee
    let accts1 ← debitAccount st.core.accounts actor takerNeed
    let accts2 ← debitAccount accts1 q.makerId makerMargin
    let feeVault' ← checkedAdd st.core.feeVault openFee
    let takerLotId := st.nextLotId
    let makerLotId ← checkedAdd st.nextLotId 1
    let nextLotId' ← checkedAdd makerLotId 1
    let pairId := st.nextPairId
    let nextPairId' ← checkedAdd st.nextPairId 1
    let takerLot : Lot := {
      lotId := takerLotId, pairId := pairId, owner := actor, side := side,
      qty := qty, entryPrice := q.price, leverage := leverage,
      margin := takerMargin, openFeePaid := openFee
    }
    let makerLot : Lot := {
      lotId := makerLotId, pairId := pairId, owner := q.makerId, side := oppSide,
      qty := qty, entryPrice := q.price, leverage := q.makerLeverage,
      margin := makerMargin, openFeePaid := 0
    }
    let m' : MarketState := { m with lots := takerLot :: makerLot :: m.lots }
    let mm' : MarketMeta := { mm with takerLots := (takerLotId, makerLotId, q.makerId) :: mm.takerLots }
    return {
      st with
      core := {
        st.core with
        accounts := accts2
        markets := replaceMarket st.core.markets m'
        feeVault := feeVault'
      }
      marketMetas := replaceMarketMeta st.marketMetas mm'
      quotes := markQuoteConsumed st.quotes quoteId
      nextLotId := nextLotId'
      nextPairId := nextPairId'
    }

  | .addMargin actor marketId lotId amount => do
    if lotId == 0 || amount == 0 then throw .invalidFormat
    let some m := findMarket st.core.markets marketId | throw .marketNotFound
    let some mm := findMarketMeta st.marketMetas marketId | throw .marketNotFound
    if m.status == .locked || st.clockTs ≥ mm.cutoff then throw .marketLocked
    if m.status != .openMarket && m.status != .closeOnly then throw .invalidStateTransition
    let some lt := findLot m.lots lotId | throw .lotNotFound
    if lt.owner != actor then throw .unauthorized
    let accts' ← debitAccount st.core.accounts actor amount
    let newMargin ← checkedAdd lt.margin amount
    let m' : MarketState := { m with lots := setLotMargin m.lots lotId newMargin }
    return {
      st with
      core := { st.core with accounts := accts', markets := replaceMarket st.core.markets m' }
    }

  | .removeMargin actor marketId lotId amount => do
    if lotId == 0 || amount == 0 then throw .invalidFormat
    let some m := findMarket st.core.markets marketId | throw .marketNotFound
    let some mm := findMarketMeta st.marketMetas marketId | throw .marketNotFound
    if m.status == .locked || st.clockTs ≥ mm.cutoff then throw .marketLocked
    if m.status != .openMarket && m.status != .closeOnly then throw .invalidStateTransition
    let some lt := findLot m.lots lotId | throw .lotNotFound
    if lt.owner != actor then throw .unauthorized
    let newMargin ← checkedSub lt.margin amount .insufficientCollateral
    let reqInit ← openingMargin lt.qty lt.entryPrice m.k lt.leverage
    if newMargin < reqInit then throw .insufficientCollateral
    let openPnl ← grossPnl lt.side lt.qty m.k lt.entryPrice m.mark
    let maint ← maintenanceMargin lt.qty m.mark m.k m.maxLeverage
    if isEquityBelow (computeEquity newMargin openPnl) maint then throw .insufficientCollateral
    let accts' ← creditAccount st.core.accounts actor amount
    let m' : MarketState := { m with lots := setLotMargin m.lots lotId newMargin }
    return {
      st with
      core := { st.core with accounts := accts', markets := replaceMarket st.core.markets m' }
    }

  | .closePosition actor marketId quoteId qty limitPrice => do
    if qty == 0 || limitPrice == 0 then throw .invalidFormat
    let some m := findMarket st.core.markets marketId | throw .marketNotFound
    let some mm := findMarketMeta st.marketMetas marketId | throw .marketNotFound
    if m.status == .locked || st.clockTs ≥ mm.cutoff then throw .marketLocked
    if m.status != .openMarket && m.status != .closeOnly then throw .invalidStateTransition
    let some q := findQuote st.quotes quoteId | throw .quoteExpired
    if q.consumed || st.clockTs ≥ q.rfqExpiresAt || st.clockTs ≥ q.quoteExpiresAt then
      throw .quoteExpired
    if q.requester != actor then throw .unauthorized
    if q.marketId != marketId || q.isOpen || q.qty != qty then throw .invalidFormat
    if q.marketVersion != mm.version then throw .marketVersionMismatch
    if !priceWithinMarkBand q.price m.mark then throw .priceOutOfBand
    let isBuy := q.side == .short
    if (isBuy && q.price > limitPrice) || (!isBuy && q.price < limitPrice) then
      throw .priceOutOfBand
    let fifo := fifoSlices m mm actor q.side qty
    if fifo.isEmpty || fifo != q.closeSlices.map (fun s => (s.lotId, s.qty)) then
      throw .quoteExpired
    let initAcc : CloseAcc := {
      lots := m.lots
      takerLots := mm.takerLots
      retiredLots := mm.retiredLots
      accounts := st.core.accounts
      totalTakerLockedRel := 0
      totalTakerProceeds := 0
      totalCloseFee := 0
      makerLockedRel := []
      makerProceeds := []
    }
    let acc ← applyCloseSlices m.k m.feeBps initAcc q.closeSlices
    let accts1 ← applyTakerCloseNet st.core.accounts actor acc.totalTakerProceeds acc.totalCloseFee
    let accts2 ← creditMakerBuckets accts1 acc.makerProceeds
    let feeVault' ← checkedAdd st.core.feeVault acc.totalCloseFee
    let m' : MarketState := { m with lots := acc.lots }
    let mm' : MarketMeta := { mm with takerLots := acc.takerLots, retiredLots := acc.retiredLots }
    return {
      st with
      core := {
        st.core with
        accounts := accts2
        markets := replaceMarket st.core.markets m'
        feeVault := feeVault'
      }
      marketMetas := replaceMarketMeta st.marketMetas mm'
      quotes := markQuoteConsumed st.quotes quoteId
    }

  | .liquidatePosition actor marketId lotId => do
    if !st.keeperActors.contains actor then throw .unauthorized
    if lotId == 0 then throw .invalidFormat
    let some m := findMarket st.core.markets marketId | throw .marketNotFound
    let some mm := findMarketMeta st.marketMetas marketId | throw .marketNotFound
    if m.status == .locked || st.clockTs ≥ mm.cutoff then throw .marketLocked
    if m.status != .openMarket && m.status != .closeOnly then throw .invalidStateTransition
    let some lt := findLot m.lots lotId | throw .lotNotFound
    let some cp := findCounterparty m.lots lt.pairId lt.lotId | throw .lotNotFound
    if findLot m.lots cp.lotId ≠ some cp then throw .invariantViolation
    let res ← evalLiquidation m.k m.maxLeverage m.liqPenaltyBps lt cp m.mark
    if !res.liquidatable then throw .notLiquidatable
    let accts1 ← creditIfPos st.core.accounts lt.owner res.takerReturned
    let accts2 ← creditIfPos accts1 cp.owner res.counterpartyReturned
    let penVault' ← checkedAdd st.core.penaltyVault res.penalty
    let lots1 := eraseFirstLot m.lots lt.lotId
    let lots2 := eraseFirstLot lots1 cp.lotId
    let tl' := mm.takerLots.filter (fun t => t.1 != lt.lotId && t.1 != cp.lotId)
    let ret' := (lt.lotId, lt.owner) :: (cp.lotId, cp.owner) :: mm.retiredLots
    let m' : MarketState := { m with lots := lots2 }
    let mm' : MarketMeta := { mm with takerLots := tl', retiredLots := ret' }
    return {
      st with
      core := {
        st.core with
        accounts := accts2
        markets := replaceMarket st.core.markets m'
        penaltyVault := penVault'
      }
      marketMetas := replaceMarketMeta st.marketMetas mm'
    }

  | .proposeResolution actor marketId finalValue rulesHash pubTs evidenceValid => do
    if !st.oracleActors.contains actor then throw .unauthorized
    let some m := findMarket st.core.markets marketId | throw .marketNotFound
    let some mm := findMarketMeta st.marketMetas marketId | throw .marketNotFound
    if m.status != .locked && m.status != .hold then throw .invalidStateTransition
    if !evidenceValid || rulesHash != mm.rulesHash || pubTs < mm.cutoff || pubTs > st.clockTs then
      throw .oracleInvalidEvidence
    let m' : MarketState := { m with status := .proposed, finalValue := some finalValue }
    return { st with core := { st.core with markets := replaceMarket st.core.markets m' } }

  | .holdResolution actor marketId => do
    if !st.oracleActors.contains actor && !st.resolverActors.contains actor then throw .unauthorized
    let some m := findMarket st.core.markets marketId | throw .marketNotFound
    if m.status != .locked && m.status != .proposed then throw .invalidStateTransition
    let m' : MarketState := { m with status := .hold, finalValue := none }
    return { st with core := { st.core with markets := replaceMarket st.core.markets m' } }

  | .finalizeSettlement actor marketId insContrib => do
    if !st.resolverActors.contains actor then throw .unauthorized
    let (core', _) ← finalizeSettlement st.core marketId insContrib
    let metas' := match findMarketMeta st.marketMetas marketId with
      | some mm => replaceMarketMeta st.marketMetas { mm with takerLots := [] }
      | none => st.marketMetas
    return { st with core := core', marketMetas := metas' }

  | .claimPayout actor marketId lotId => do
    if lotId == 0 then throw .invalidFormat
    match claimPayout st.core marketId lotId actor with
    | .ok (core', _) => return { st with core := core' }
    | .error .lotNotFound =>
      match findMarketMeta st.marketMetas marketId with
      | some mm =>
        match mm.retiredLots.lookup lotId with
        | some owner => throw (if owner == actor then .nothingToClaim else .unauthorized)
        | none => throw .lotNotFound
      | none => throw .lotNotFound
    | .error e => throw e

  | .closeMarket actor marketId => do
    if !st.resolverActors.contains actor && !st.simActors.contains actor then throw .unauthorized
    let core' ← closeMarket st.core marketId
    return { st with core := core' }

def lifecycleStepMany (st : LifecycleState) : List Action → Except ProtoErr LifecycleState
  | [] => .ok st
  | act :: rest => do
    let st' ← lifecycleStep st act
    lifecycleStepMany st' rest

end SVMini.Impl
