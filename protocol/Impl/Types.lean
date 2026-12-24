/-
  Impl.Types
  Core pure-integer data structures and error codes for svmini.v1.
  Zero floating-point types; all stored amounts are UInt64 micro-USDC or integer ticks.
-/

namespace SVMini.Impl

abbrev u64MaxNat : Nat := 18446744073709551615
abbrev i128MaxNat : Nat := 170141183460469231731687303715884105727
abbrev maxLeverageCap : UInt64 := 5
abbrev minFeeBps : UInt64 := 40
abbrev maxFeeBps : UInt64 := 80
abbrev liqPenaltyBpsDefault : UInt64 := 1000
abbrev bpsDenom : UInt64 := 10000
abbrev maxActivePairs : Nat := 8

inductive Side where
  | long
  | short
  deriving Repr, BEq, DecidableEq

inductive MarketStatus where
  | created
  | openMarket
  | closeOnly
  | locked
  | proposed
  | hold
  | final
  | closed
  deriving Repr, BEq, DecidableEq

inductive ProtoErr where
  | invalidFormat
  | unauthorized
  | arithmeticOverflow
  | insufficientBalance
  | insufficientCollateral
  | marketExists
  | marketNotFound
  | invalidMarketParams
  | invalidStateTransition
  | marketCloseOnly
  | marketLocked
  | clockRegression
  | noQuote
  | quoteExpired
  | priceOutOfBand
  | marketVersionMismatch
  | oppositeSideOpen
  | pairLimitExceeded
  | lotNotFound
  | notLiquidatable
  | oracleInvalidEvidence
  | insuranceExceedsLimit
  | alreadyFinalized
  | alreadyClaimed
  | nothingToClaim
  | unclaimedPayouts
  | rulesImmutable
  | invariantViolation
  deriving Repr, BEq, DecidableEq

def ProtoErr.code : ProtoErr → String
  | .invalidFormat => "ERR_INVALID_FORMAT"
  | .unauthorized => "ERR_UNAUTHORIZED"
  | .arithmeticOverflow => "ERR_ARITHMETIC_OVERFLOW"
  | .insufficientBalance => "ERR_INSUFFICIENT_BALANCE"
  | .insufficientCollateral => "ERR_INSUFFICIENT_COLLATERAL"
  | .marketExists => "ERR_MARKET_EXISTS"
  | .marketNotFound => "ERR_MARKET_NOT_FOUND"
  | .invalidMarketParams => "ERR_INVALID_MARKET_PARAMS"
  | .invalidStateTransition => "ERR_INVALID_STATE_TRANSITION"
  | .marketCloseOnly => "ERR_MARKET_CLOSE_ONLY"
  | .marketLocked => "ERR_MARKET_LOCKED"
  | .clockRegression => "ERR_CLOCK_REGRESSION"
  | .noQuote => "ERR_NO_QUOTE"
  | .quoteExpired => "ERR_QUOTE_EXPIRED"
  | .priceOutOfBand => "ERR_PRICE_OUT_OF_BAND"
  | .marketVersionMismatch => "ERR_MARKET_VERSION_MISMATCH"
  | .oppositeSideOpen => "ERR_OPPOSITE_SIDE_OPEN"
  | .pairLimitExceeded => "ERR_PAIR_LIMIT_EXCEEDED"
  | .lotNotFound => "ERR_LOT_NOT_FOUND"
  | .notLiquidatable => "ERR_NOT_LIQUIDATABLE"
  | .oracleInvalidEvidence => "ERR_ORACLE_INVALID_EVIDENCE"
  | .insuranceExceedsLimit => "ERR_INSURANCE_EXCEEDS_LIMIT"
  | .alreadyFinalized => "ERR_ALREADY_FINALIZED"
  | .alreadyClaimed => "ERR_ALREADY_CLAIMED"
  | .nothingToClaim => "ERR_NOTHING_TO_CLAIM"
  | .unclaimedPayouts => "ERR_UNCLAIMED_PAYOUTS"
  | .rulesImmutable => "ERR_RULES_IMMUTABLE"
  | .invariantViolation => "ERR_INVARIANT_VIOLATION"

/-- Signed exact magnitude (loss when `neg = true`, gain/zero when `neg = false`).
    Canonical zero has `neg = false` and `mag = 0`. -/
structure SignedNat where
  neg : Bool
  mag : Nat
  deriving Repr, BEq, DecidableEq

structure Lot where
  lotId : UInt64
  pairId : UInt64
  owner : UInt64
  side : Side
  qty : UInt64
  entryPrice : UInt64
  leverage : UInt64
  margin : UInt64
  openFeePaid : UInt64
  deriving Repr, BEq, DecidableEq

structure PayoutEntry where
  lotId : UInt64
  owner : UInt64
  claim : UInt64
  payout : UInt64
  claimed : Bool
  deriving Repr, BEq, DecidableEq

structure AccountBalance where
  accountId : UInt64
  freeBalance : UInt64
  deriving Repr, BEq, DecidableEq

structure MarketState where
  marketId : UInt64
  k : UInt64
  maxLeverage : UInt64
  feeBps : UInt64
  liqPenaltyBps : UInt64
  status : MarketStatus
  mark : UInt64
  finalValue : Option UInt64
  settlementPool : UInt64
  lots : List Lot
  payoutTable : List PayoutEntry
  nonWinnerOwners : List (UInt64 × UInt64) := []
  deriving Repr, BEq, DecidableEq

structure SettlementState where
  accounts : List AccountBalance
  markets : List MarketState
  insuranceFund : UInt64
  feeVault : UInt64
  penaltyVault : UInt64
  totalExternalDeposits : UInt64
  totalExternalWithdrawals : UInt64
  deriving Repr, BEq, DecidableEq

structure FinalizeSummary where
  grossClaimsTotal : UInt64
  collectedLossesTotal : UInt64
  shortfall : UInt64
  insuranceContribution : UInt64
  payoutPool : UInt64
  payoutTable : List PayoutEntry
  deriving Repr, BEq, DecidableEq

structure LiquidationResult where
  liquidatable : Bool
  openPnl : SignedNat
  equity : SignedNat
  maintenanceMargin : UInt64
  coveredLoss : UInt64
  remainingPositiveEquity : UInt64
  rawPenalty : UInt64
  penalty : UInt64
  takerReturned : UInt64
  counterpartyReturned : UInt64
  closeFee : UInt64
  deriving Repr, BEq, DecidableEq

end SVMini.Impl
