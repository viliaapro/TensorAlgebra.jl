module TensorAlgebra

import Base: +, *, zero, one, iszero, show

export Semiring, Tensor, dot

# ── Semiring ──────────────────────────────────────────────────────────────────
#
# Instances must define:
#   +(a::S, b::S)::S          additive operation (⊕)
#   *(a::S, b::S)::S          multiplicative operation (⊗)
#   zero(::Type{S})::S        additive identity
#   one(::Type{S})::S         multiplicative identity
#   iszero(a::S)::Bool        true iff a is the additive identity
#
# Note: * need not be commutative.

abstract type Semiring end

# ── Tensor ────────────────────────────────────────────────────────────────────
#
# A graded algebraic structure over a semiring S with keys of type K.
# Each node holds:
#   scalar  — the grade-0 (scalar) component
#   dict    — a dict mapping keys to child Tensors (grade > 0 components)
#
# Invariant: no child in dict is zero (iszero). Maintained by + and dot.

struct Tensor{K, S<:Semiring}
    scalar::S
    dict::Dict{K, Tensor{K,S}}
end

zero(::Type{Tensor{K,S}}) where {K,S<:Semiring} =
    Tensor(zero(S), Dict{K,Tensor{K,S}}())

one(::Type{Tensor{K,S}}) where {K,S<:Semiring} =
    Tensor(one(S), Dict{K,Tensor{K,S}}())

iszero(t::Tensor) = iszero(t.scalar) && isempty(t.dict)

# ── Addition ──────────────────────────────────────────────────────────────────
#
# Componentwise ⊕ at every grade. Union of keys; shared keys recurse.
# Prunes keys whose children sum to zero.

function +(a::Tensor{K,S}, b::Tensor{K,S}) where {K,S<:Semiring}
    merged = copy(a.dict)
    for (k, v) in b.dict
        merged[k] = haskey(merged, k) ? merged[k] + v : v
    end
    filter!(kv -> !iszero(kv.second), merged)
    Tensor(a.scalar + b.scalar, merged)
end

+(a::S, t::Tensor{K,S}) where {K,S<:Semiring} = Tensor(a + t.scalar, t.dict)
+(t::Tensor{K,S}, a::S) where {K,S<:Semiring} = Tensor(t.scalar + a, t.dict)

# ── Outer product ─────────────────────────────────────────────────────────────
#
# Tensor product with no contraction. Grade(a*b) = Grade(a) + Grade(b).
# Distributes over addition; extends the trie of a with b hanging beneath
# each leaf.

function *(a::Tensor{K,S}, b::Tensor{K,S}) where {K,S<:Semiring}
    ss = a.scalar * b.scalar
    st = Dict{K,Tensor{K,S}}(k => a.scalar * v for (k, v) in b.dict)
    ts = Dict{K,Tensor{K,S}}(k => v * b.scalar for (k, v) in a.dict)
    tt = Dict{K,Tensor{K,S}}(k => v * b        for (k, v) in a.dict)
    Tensor(ss, merge(+, st, ts, tt))
end

*(a::S, t::Tensor{K,S}) where {K,S<:Semiring} =
    Tensor(a * t.scalar, Dict{K,Tensor{K,S}}(k => a * v for (k, v) in t.dict))

*(t::Tensor{K,S}, a::S) where {K,S<:Semiring} =
    Tensor(t.scalar * a, Dict{K,Tensor{K,S}}(k => v * a for (k, v) in t.dict))

# ── Dot (contracted product) ─────────────────────────────────────────────────
#
# Contracts matching leading key levels, accumulating with ⊕.
# At each level, scalar parts multiply, scalar-times-dict parts scale,
# and shared dict keys are summed away. Pruning is inherited from +.

function dot(a::Tensor{K,S}, b::Tensor{K,S}) where {K,S<:Semiring}
    ss = a.scalar * b.scalar
    st = Dict{K,Tensor{K,S}}(k => a.scalar * v for (k, v) in b.dict)
    ts = Dict{K,Tensor{K,S}}(k => v * b.scalar for (k, v) in a.dict)
    tt = reduce(+,
            (dot(a.dict[k], b.dict[k]) for k in intersect(keys(a.dict), keys(b.dict)));
            init=zero(Tensor{K,S}))
    tt + Tensor(ss, merge(+, st, ts))
end


# ── Display ───────────────────────────────────────────────────────────────────

function show(io::IO, t::Tensor)
    if !iszero(t.scalar)
        print(io, t.scalar)
        isempty(t.dict) || print(io, " + ")
    end
    if !isempty(t.dict)
        print(io, "{")
        first = true
        for (k, v) in t.dict
            first || print(io, ", ")
            print(io, k, ": ", v)
            first = false
        end
        print(io, "}")
    end
    iszero(t.scalar) && isempty(t.dict) && print(io, t.scalar)
end

end # module
