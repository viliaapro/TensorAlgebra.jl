# TensorAlgebra.jl

A Julia library for sparse tensors over arbitrary semirings, with symbolic (CURIE-ready) keys.

## Concepts

### Semiring

A semiring is a set with two operations ⊕ (addition) and ⊗ (multiplication), additive identity `zero`, and multiplicative identity `one`. Multiplication need not be commutative. Define a semiring by subtyping `Semiring` and extending `+`, `*`, `zero`, `one`, `iszero`:

```julia
struct PlusTimes{T} <: Semiring
    val::T
end

+(a::PlusTimes{T}, b::PlusTimes{T}) where T = PlusTimes(a.val + b.val)
*(a::PlusTimes{T}, b::PlusTimes{T}) where T = PlusTimes(a.val * b.val)
zero(::Type{PlusTimes{T}}) where T          = PlusTimes(zero(T))
one(::Type{PlusTimes{T}}) where T           = PlusTimes(one(T))
```

### Tensor

A `Tensor{K,S}` is a graded algebraic structure: a direct sum of components of all ranks, stored as a trie. Each node holds:

- `scalar::S` — the grade-0 component
- `dict::Dict{K, Tensor{K,S}}` — the grade > 0 components, keyed by `K`

Keys are arbitrary (`Symbol`, `String`, URI, CURIE, ...). A pure scalar is `Tensor(s, Dict{K,Tensor{K,S}}())`. A pure rank-N tensor has `zero(S)` as scalar and non-empty dict, each child a rank-(N-1) tensor.

### Operations

**Addition** (`+`) — componentwise ⊕ at every grade. Union of keys; shared keys recurse:

```julia
t1 + t2
```

**Outer product** (`*`) — tensor product with no contraction. Grade adds:

```julia
t1 * t2   # rank-M × rank-N → rank-(M+N)
```

Scalar-tensor scaling is a special case (`S * Tensor` or `Tensor * S`).

**Dot** — contracted product. Contracts matching leading key levels, accumulates with ⊕:

```julia
dot(t1, t2)
```

At each level, scalar parts multiply, scalar-times-dict parts scale, and shared dict keys recurse. The rank asymmetry dissolves naturally: when one argument is a pure scalar (empty dict), only the scalar and scaling terms contribute.

## Usage

```julia
include("src/TensorAlgebra.jl")
using .TensorAlgebra
```

See `examples/examples.jl` for semiring definitions and worked examples including:

- `PlusTimes{Float64}` — standard arithmetic
- `TropicalMin{Float64}` — shortest path semiring
- `Boolean` — reachability semiring

## Example

```julia
# Boolean reachability over a graph
edge = Tensor(Boolean(false), Dict{Symbol, Tensor{Symbol, Boolean}}(
    :a => Tensor(Boolean(false), Dict{Symbol, Tensor{Symbol, Boolean}}(:b => leaf(Boolean(true)))),
    :b => Tensor(Boolean(false), Dict{Symbol, Tensor{Symbol, Boolean}}(:c => leaf(Boolean(true))))))

dot(edge, edge)  # paths of length 2: a -> c
```

## Design notes

- Keys are generic (`K`), making the structure suitable for semantic web applications where keys are URIs or CURIEs
- The semiring is baked into the scalar type `S<:Semiring`, so `+` and `*` dispatch correctly with no runtime semiring argument
- Multiple dispatch handles all cases (scalar×scalar, scalar×tensor, tensor×tensor) without explicit case splitting
- `zero` and `one` on `Tensor` integrate with Julia's standard numeric tower

## License

MIT
