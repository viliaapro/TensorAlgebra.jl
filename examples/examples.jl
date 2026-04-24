include("../src/TensorAlgebra.jl")
using .TensorAlgebra

import Base: +, *, zero, one, iszero, show

# ── Semirings ─────────────────────────────────────────────────────────────────

struct PlusTimes{T} <: Semiring
    val::T
end

+(a::PlusTimes{T}, b::PlusTimes{T}) where T = PlusTimes(a.val + b.val)
*(a::PlusTimes{T}, b::PlusTimes{T}) where T = PlusTimes(a.val * b.val)
zero(::Type{PlusTimes{T}}) where T          = PlusTimes(zero(T))
one(::Type{PlusTimes{T}}) where T           = PlusTimes(one(T))
iszero(a::PlusTimes)                        = iszero(a.val)
show(io::IO, a::PlusTimes)                  = print(io, a.val)

struct Boolean <: Semiring
    val::Bool
end

+(a::Boolean, b::Boolean) = Boolean(a.val || b.val)
*(a::Boolean, b::Boolean) = Boolean(a.val && b.val)
zero(::Type{Boolean})     = Boolean(false)
one(::Type{Boolean})      = Boolean(true)
iszero(a::Boolean)        = !a.val
show(io::IO, a::Boolean)  = print(io, a.val)

# ── Helper ────────────────────────────────────────────────────────────────────
# leaf(s) — wrap a semiring scalar as a rank-0 Tensor

leaf(s::S) where {S<:Semiring} = Tensor(s, Dict{Symbol, Tensor{Symbol,S}}())

# ── Addition and outer product ────────────────────────────────────────────────
#
# t1 and t2 are rank-1 tensors (sparse vectors over PlusTimes).
# + is union of keys, summing values on shared keys.
# * is outer product: each key of t1 paired with each key of t2, rank-2 result.

println("=== Addition and outer product (PlusTimes{Float64}) ===\n")

t1 = Tensor(PlusTimes(0.0), Dict{Symbol, Tensor{Symbol, PlusTimes{Float64}}}(
    :a => leaf(PlusTimes(1.0)),
    :b => leaf(PlusTimes(2.0))))

t2 = Tensor(PlusTimes(0.0), Dict{Symbol, Tensor{Symbol, PlusTimes{Float64}}}(
    :b => leaf(PlusTimes(3.0)),
    :c => leaf(PlusTimes(4.0))))

println("t1      = ", t1)
println("t2      = ", t2)
println("t1 + t2 = ", t1 + t2)   # :a=>1, :b=>5, :c=>4
println("t1 * t2 = ", t1 * t2)   # rank-2: :a=>{:b=>3,:c=>4}, :b=>{:b=>6,:c=>8}

# ── Dot ───────────────────────────────────────────────────────────────────────
#
# dot contracts matching leading keys, multiplying values and summing with ⊕.
# On two rank-1 tensors: shared keys contribute scalar * scalar, summed.
# Result is a rank-0 tensor (scalar part only).
# Here: only :b is shared, contributing 2*3=6.

println("\n=== Dot on rank-1 tensors (PlusTimes{Float64}) ===\n")

println("dot(t1, t2) = ", dot(t1, t2))   # scalar part: 6.0

# ── Dot on mixed rank ─────────────────────────────────────────────────────────
#
# t3 is rank-2, t2 is rank-1.
# dot contracts the first level (shared keys), leaving rank-1 remainder.
# :b is shared: t3[:b] is a rank-1 tensor, scaled by t2[:b]=3.
# Result is a rank-1 tensor.

println("\n=== Dot on rank-2 and rank-1 (PlusTimes{Float64}) ===\n")

t3 = Tensor(PlusTimes(0.0), Dict{Symbol, Tensor{Symbol, PlusTimes{Float64}}}(
    :b => Tensor(PlusTimes(0.0), Dict{Symbol, Tensor{Symbol, PlusTimes{Float64}}}(
        :x => leaf(PlusTimes(10.0)),
        :y => leaf(PlusTimes(20.0)))),
    :c => Tensor(PlusTimes(0.0), Dict{Symbol, Tensor{Symbol, PlusTimes{Float64}}}(
        :x => leaf(PlusTimes(30.0))))))

println("t3         = ", t3)
println("dot(t3,t2) = ", dot(t3, t2))  # :b and :c both match; :b contributes :x=>30,:y=>60 and :c contributes :x=>120; sum gives :x=>150,:y=>60

# ── Boolean dot ───────────────────────────────────────────────────────────────
#
# Two rank-1 Boolean tensors.
# dot returns true in scalar part iff any key is shared (logical AND then OR).

println("\n=== Dot on rank-1 tensors (Boolean) ===\n")

b1 = Tensor(Boolean(false), Dict{Symbol, Tensor{Symbol, Boolean}}(
    :a => leaf(Boolean(true)),
    :b => leaf(Boolean(true))))

b2 = Tensor(Boolean(false), Dict{Symbol, Tensor{Symbol, Boolean}}(
    :b => leaf(Boolean(true)),
    :c => leaf(Boolean(true))))

println("b1          = ", b1)
println("b2          = ", b2)
println("dot(b1, b2) = ", dot(b1, b2))  # scalar: true (:b shared)
