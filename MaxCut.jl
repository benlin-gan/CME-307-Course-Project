using LinearAlgebra
using Arpack
using NPZ
using SparseArrays
using JuMP
import ProxSDP

include("ALM.jl")

function create_maxcut_model(W::AbstractMatrix)
    n, n2 = size(W)
    @assert n == n2 "W must be square"

    Wsym = 0.5 * (W + W')
    Wsym[diagind(Wsym)] .= 0.0

    model = Model()

    @variable(model, X[1:n, 1:n], PSD)

    @constraint(model, [i=1:n], X[i, i] == 1)

    @objective(model, Max,
        (1/4) * sum(Wsym[i, j] * (1 - X[i, j]) for i in 1:n, j in 1:n if i < j)
    )

    return model
end

function evaluate_solvers_maxcut()
    optimizers = [
        ("ProxSDP", ProxSDP.Optimizer),
    ]

    W = npzread("dimacs/chesapeake.npy")

    model = create_maxcut_model(W)
    set_silent(model)

    for (name, optimizer) in optimizers
        set_optimizer(model, optimizer)
        optimize!(model)
        println("$name: SDP max-cut value = $(objective_value(model)) in $(solve_time(model)) s")
    end
end
evaluate_solvers_maxcut()
A = npzread("dimacs/chesapeake.npy")
A_adj = A
n = size(A_adj, 1)

d = vec(sum(A_adj, dims=2))
D = spdiagm(0 => d)
L = D - sparse(A_adj)

C = -0.25 * Matrix(L)    
C = Symmetric(C)

A_op(X) = diag(X)

Astar_op(y) = Diagonal(y)

b = ones(n)

r0 = 1

t0 = time()
X_opt, F_opt, y_opt = alora(A_op, Astar_op, C, b, n, r0)
t1 = time()
println("time:", t1-t0, "s")
println(size(y_opt))


function maxcut_value_from_X(W, X)
    n = size(W, 1)
    val = 0.0
    for i in 1:n-1, j in i+1:n
        val += W[i, j] * (1 - X[i, j])
    end
    return 0.25 * val
end

obj = maxcut_value_from_X(A, X_opt)
println("Max-Cut SDP objective ≈ $obj")
