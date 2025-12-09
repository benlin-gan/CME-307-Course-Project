using LinearAlgebra
using Arpack
using ArnoldiMethod
using Base: @kwdef

@kwdef mutable struct ALORAOptions
    rho::Float64           = 1.0
    epsilon::Float64       = 1e-6
    max_iters::Int         = 200
    neg_curv_eigs::Int     = 3
    inner_gd_iters::Int    = 50
    gd_stepsize::Float64   = 1e-2
    gd_tol::Float64        = 1e-4
    eig_tol::Float64       = 1e-4
    max_rank::Int          = 100

    use_second_order::Bool = false
    use_hdm::Bool          = false

    hdm_eta_p::Float64     = 0.1      
    hdm_eta_b::Float64     = 5.0      
    hdm_tau::Float64       = 0.1      
    hdm_p_min::Float64     = 0.0      
    hdm_p_max::Float64     = 1.0      
    hdm_beta_init::Float64 = 0.9 
    
    use_adam::Bool = false

    adam_stepsize::Float64 = 1e-2
    adam_beta1::Float64 = 0.9
    adam_beta2::Float64 = 0.999
    adam_epsilon::Float64 = 1e-8

    use_adagrad::Bool      = false

    adagrad_stepsize::Float64 = 1e-2
    adagrad_epsilon::Float64  = 1e-8


    verbose::Bool = false
    out_stream::IO = stdout
    log_freq::Int = 100
end

"""
    Lrho_F(A, Astar, C, b, rho, F, y)

Compute the augmented Lagrangian objective function evaluated at the factorized form F,
where X = F*F'.

# Arguments
- `A`: Linear operator mapping matrices to vectors (primal constraints)
- `Astar`: Adjoint of the linear operator A
- `C`: Cost matrix in the SDP objective
- `b`: Right-hand side vector of constraints
- `rho`: Penalty parameter
- `F`: Factor matrix (X = F*F')
- `y`: Dual variables (Lagrange multipliers)

# Returns
- Scalar value of the augmented Lagrangian: L_ρ(F,y) = ⟨C,X⟩ + ⟨y,b-A(X)⟩ + (ρ/2)||A(X)-b||²
"""
function Lrho_F(A, Astar, C, b, rho, F, y)
    X = Symmetric(F * F')
    r = A(X) .- b
    return dot(C, X) + dot(y, b .- A(X)) + (rho/2) * dot(r, r)
end

"""
    gradLrho_X(A, Astar, C, b, rho, X, y)

Compute the gradient of the augmented Lagrangian with respect to the primal variable X.

# Arguments
- `A`: Linear operator mapping matrices to vectors
- `Astar`: Adjoint of A
- `C`: Cost matrix
- `b`: Constraint right-hand side
- `rho`: Penalty parameter
- `X`: Primal variable (positive semidefinite matrix)
- `y`: Dual variables

# Returns
- Gradient matrix: ∇_X L_ρ = C - A*(y) + ρ*A*(A(X)-b)
"""
function gradLrho_X(A, Astar, C, b, rho, X, y)
    r = A(X) .- b
    return C .- Astar(y) + rho * Astar(r)
end

"""
    gradLrho_F(A, Astar, C, b, rho, F, y)

Compute the gradient of the augmented Lagrangian with respect to the factor F,
where X = F*F'.

# Arguments
- `A`: Linear operator
- `Astar`: Adjoint of A
- `C`: Cost matrix
- `b`: Constraint right-hand side
- `rho`: Penalty parameter
- `F`: Factor matrix
- `y`: Dual variables

# Returns
- Gradient matrix: ∇_F L_ρ = 2*(∇_X L_ρ)*F
"""
function gradLrho_F(A, Astar, C, b, rho, F, y)
    GX = gradLrho_X(A, Astar, C, b, rho, Symmetric(F * F'), y)
    return 2 * GX * F
end

"""
    armijo_stepsize(A, Astar, C, b, rho, F, y, grad, direction; 
                    alpha_init=1.0, beta=0.5, c=1e-4)

Perform backtracking line search using the Armijo rule to find a suitable step size.

# Arguments
- `A`: Linear operator
- `Astar`: Adjoint of A
- `C`: Cost matrix
- `b`: Constraint right-hand side
- `rho`: Penalty parameter
- `F`: Current factor matrix
- `y`: Dual variables
- `grad`: Gradient at current point
- `direction`: Search direction

# Keyword Arguments
- `alpha_init::Float64 = 1.0`: Initial step size
- `beta::Float64 = 0.5`: Backtracking factor (step size reduction)
- `c::Float64 = 1e-4`: Armijo constant for sufficient decrease

# Returns
- Step size α satisfying Armijo condition, or 0.0 if no valid step size found
"""
function armijo_stepsize(A, Astar, C, b, rho, F, y, grad, direction;
                         alpha_init=1.0, beta=0.5, c=1e-4)

    f0 = Lrho_F(A, Astar, C, b, rho, F, y)
    slope0 = dot(grad, direction)

    if slope0 ≥ 0
        return 0.0
    end

    alpha = alpha_init
    while true
        Fnew = F .+ alpha .* direction
        fnew = Lrho_F(A, Astar, C, b, rho, Fnew, y)

        if fnew ≤ f0 + c * alpha * slope0
            return alpha
        end

        alpha *= beta
        if alpha < 1e-12
            return 0.0
        end
    end
end

"""
    solve_BM_subproblem_cg(A, Astar, C, b, rho, y, F0, opt::ALORAOptions)

Solve the Burer-Monteiro subproblem using nonlinear conjugate gradient method
with Polak-Ribière formula for computing the conjugate direction.

# Arguments
- `A`: Linear operator
- `Astar`: Adjoint of A
- `C`: Cost matrix
- `b`: Constraint right-hand side
- `rho`: Penalty parameter
- `y`: Dual variables
- `F0`: Initial factor matrix
- `opt`: Algorithm options

# Returns
- Updated factor matrix F minimizing the augmented Lagrangian
"""
function solve_BM_subproblem_cg(A, Astar, C, b, rho, y, F0, opt::ALORAOptions)
    F = copy(F0)
    G = gradLrho_F(A, Astar, C, b, rho, F, y)
    D = -G

    for k in 1:opt.inner_gd_iters
        if norm(G)/(1+norm(F)) < opt.gd_tol
            break
        end

        if dot(G, D) ≥ 0
            D = -G
        end

        alpha = armijo_stepsize(A,Astar,C,b,rho,F,y,G,D;
            alpha_init=opt.gd_stepsize)

        if alpha ≤ 0
            D = -G
            alpha = armijo_stepsize(A,Astar,C,b,rho,F,y,G,D;
                alpha_init=opt.gd_stepsize)
            if alpha ≤ 0
                break
            end
        end

        F_new = F .+ alpha.*D
        G_new = gradLrho_F(A,Astar,C,b,rho,F_new,y)

        beta_pr = dot(G_new, G_new .- G) / (dot(G,G) + 1e-16)
        beta_pr = max(beta_pr, 0.0)

        D = -G_new .+ beta_pr .* D
        F = F_new
        G = G_new
    end

    return F
end

"""
    solve_BM_subproblem_adagrad(A, Astar, C, b, rho, y, F0, opt::ALORAOptions)

Solve the Burer-Monteiro subproblem using the Adagrad adaptive learning rate method.

# Arguments
- `A`: Linear operator
- `Astar`: Adjoint of A
- `C`: Cost matrix
- `b`: Constraint right-hand side
- `rho`: Penalty parameter
- `y`: Dual variables
- `F0`: Initial factor matrix
- `opt`: Algorithm options (uses adagrad_stepsize and adagrad_epsilon)

# Returns
- Updated factor matrix F
"""
function solve_BM_subproblem_adagrad(A, Astar, C, b, rho, y, F0, opt::ALORAOptions)
    F = copy(F0)

    G_acc = zeros(size(F))

    alpha   = opt.adagrad_stepsize
    eps = opt.adagrad_epsilon

    for k in 1:opt.inner_gd_iters
        G = gradLrho_F(A, Astar, C, b, rho, F, y)

        if norm(G)/(1 + norm(F)) < opt.gd_tol
            break
        end

        G_acc .+= G.^2

        F .-= alpha .* G ./ (sqrt.(G_acc) .+ eps)
    end

    return F
end


"""
    solve_BM_subproblem_adam(A, Astar, C, b, rho, y, F0, opt::ALORAOptions)

Solve the Burer-Monteiro subproblem using the Adam (Adaptive Moment Estimation) optimizer.

# Arguments
- `A`: Linear operator
- `Astar`: Adjoint of A
- `C`: Cost matrix
- `b`: Constraint right-hand side
- `rho`: Penalty parameter
- `y`: Dual variables
- `F0`: Initial factor matrix
- `opt`: Algorithm options (uses adam_stepsize, adam_beta1, adam_beta2, adam_epsilon)

# Returns
- Updated factor matrix F

"""
function solve_BM_subproblem_adam(A, Astar, C, b, rho, y, F0, opt::ALORAOptions)
    F = copy(F0)

    m = zeros(size(F))
    v = zeros(size(F))

    beta_1 = opt.adam_beta1
    beta_2 = opt.adam_beta2
    alpha  = opt.adam_stepsize
    eps = opt.adam_epsilon

    t = 0

    for k in 1:opt.inner_gd_iters
        t += 1

        G = gradLrho_F(A, Astar, C, b, rho, F, y)

        if norm(G)/(1+norm(F)) < opt.gd_tol
            break
        end

        m .= beta_1 .* m .+ (1-beta_1) .* G
        v .= beta_2 .* v .+ (1-beta_2) .* (G .* G)

        mhat = m ./ (1 - beta_1^t)
        vhat = v ./ (1 - beta_2^t)

        step = alpha .* mhat ./ (sqrt.(vhat) .+ eps)

        F .-= step
    end

    return F
end


"""
    solve_BM_subproblem_gd(A, Astar, C, b, rho, y, F0, opt::ALORAOptions)

Solve the Burer-Monteiro subproblem using standard gradient descent with Armijo line search.

# Arguments
- `A`: Linear operator
- `Astar`: Adjoint of A
- `C`: Cost matrix
- `b`: Constraint right-hand side
- `rho`: Penalty parameter
- `y`: Dual variables
- `F0`: Initial factor matrix
- `opt`: Algorithm options

# Returns
- Updated factor matrix F
"""
function solve_BM_subproblem_gd(A,Astar,C,b,rho,y,F0,opt::ALORAOptions)
    F = copy(F0)
    for k in 1:opt.inner_gd_iters
        G = gradLrho_F(A,Astar,C,b,rho,F,y)
        if norm(G)/(1+norm(F)) < opt.gd_tol
            break
        end

        D = -G
        alpha = armijo_stepsize(A,Astar,C,b,rho,F,y,G,D;
                                alpha_init=opt.gd_stepsize)
        if alpha ≤ 0
            break
        end
        F .+= alpha .* D
    end
    return F
end

"""
    solve_BM_subproblem_hdm(A, Astar, C, b, rho, y, F0, opt::ALORAOptions)

Solve the Burer-Monteiro subproblem using Hypergradient Descent with Momentum (HDM).

# Arguments
- `A`: Linear operator
- `Astar`: Adjoint of A
- `C`: Cost matrix
- `b`: Constraint right-hand side
- `rho`: Penalty parameter
- `y`: Dual variables
- `F0`: Initial factor matrix
- `opt`: Algorithm options (uses HDM-specific parameters)

# Returns
- Updated factor matrix F
"""
function solve_BM_subproblem_hdm(A, Astar, C, b, rho, y, F0, opt::ALORAOptions)
    F_shape = size(F0)
    nvars   = length(F0)

    f_of(F) = Lrho_F(A,Astar,C,b,rho,F,y)
    g_of(F) = gradLrho_F(A,Astar,C,b,rho,F,y)

    x      = vec(copy(F0))
    x_prev = copy(x)

    g = vec(g_of(reshape(x, F_shape)))

    p = fill(opt.gd_stepsize, nvars)

    beta = opt.hdm_beta_init
    U = zeros(nvars)
    v = 0.0
    tau = opt.hdm_tau

    for k in 1:opt.inner_gd_iters
        if norm(g)/(1+norm(x)) < opt.gd_tol
            break
        end

        x_half = x .- p .* g .+ beta*(x .- x_prev)

        F_half = reshape(x_half, F_shape)
        g_half = vec(g_of(F_half))

        for i in 1:nvars
            d_i = g_half[i] - g[i]
            U[i] += d_i^2
            v = max(v, U[i])
        end

        h = (g_half .- g) ./ (x_half .- x .+ 1e-16)

        h_bar = sum(h .* (g .^ 2)) / (sum(g .^ 2) + 1e-16)

        for i in 1:nvars
            p_new = max(opt.hdm_p_min, min(opt.hdm_p_max, p[i] * (1 + opt.hdm_eta_p * h[i])))
            p[i] = p_new
        end

        beta_new = max(0.0, min(1.0, beta * (1 + opt.hdm_eta_b * h_bar)))
        beta = beta_new

        x_prev = x
        x      = x_half
        g      = g_half
    end

    return reshape(x, F_shape)
end

"""
    solve_BM_subproblem(A, Astar, C, b, rho, y, F0, opt::ALORAOptions)

Dispatcher function that selects and calls the appropriate Burer-Monteiro subproblem solver
based on the flags set in the options.

# Arguments
- `A`: Linear operator
- `Astar`: Adjoint of A
- `C`: Cost matrix
- `b`: Constraint right-hand side
- `rho`: Penalty parameter
- `y`: Dual variables
- `F0`: Initial factor matrix
- `opt`: Algorithm options

# Returns
- Updated factor matrix F
"""
function solve_BM_subproblem(A,Astar,C,b,rho,y,F0,opt::ALORAOptions)
    if opt.use_hdm
        return solve_BM_subproblem_hdm(A,Astar,C,b,rho,y,F0,opt)
    elseif opt.use_second_order
        return solve_BM_subproblem_cg(A,Astar,C,b,rho,y,F0,opt)
    elseif opt.use_adam
        return solve_BM_subproblem_adam(A,Astar,C,b,rho,y,F0,opt)
    elseif opt.use_adagrad
        return solve_BM_subproblem_adagrad(A,Astar,C,b,rho,y,F0,opt)
    else
        return solve_BM_subproblem_gd(A,Astar,C,b,rho,y,F0,opt)
    end
end


"""
    solve_small_SDP(A, Astar, C, b, rho, y, F, V; maxiters=40, stepsize=1e-2)

Solve a small semidefinite program in the subspace spanned by eigenvectors V

# Arguments
- `A`: Linear operator
- `Astar`: Adjoint of A
- `C`: Cost matrix
- `b`: Constraint right-hand side
- `rho`: Penalty parameter
- `y`: Dual variables
- `F`: Current factor matrix
- `V`: Matrix of eigenvectors (typically corresponding to negative eigenvalues)

# Keyword Arguments
- `maxiters::Int = 40`: Maximum iterations for solving the small SDP
- `stepsize::Float64 = 1e-2`: Step size for gradient descent on S

# Returns
- Symmetric matrix S representing the optimal weights in the V subspace
"""
function solve_small_SDP(A,Astar,C,b,rho,y,F,V;
                         maxiters=40, stepsize=1e-2)

    r = size(V,2)
    S = zeros(r,r)

    for it in 1:maxiters
        X = Symmetric(F*F') + V*S*V'
        GX = gradLrho_X(A,Astar,C,b,rho,X,y)
        GS = Symmetric(V' * GX * V)
        S .-= stepsize .* GS

        evals, vecs = eigen(S)
        evals = max.(evals,0.0)
        S = vecs * Diagonal(evals) * vecs'
    end

    return Symmetric(S)
end

"""
    kkt_violation(A, Astar, C, b, X, y)

Compute the Karush-Kuhn-Tucker (KKT) violation measures for the SDP optimality conditions.

# Arguments
- `A`: Linear operator
- `Astar`: Adjoint of A
- `C`: Cost matrix
- `b`: Constraint right-hand side
- `X`: Primal variable
- `y`: Dual variables

# Returns
A tuple `(primal_res, dual_res, comp_gap, violation)` where:
- `primal_res`: Relative primal feasibility residual ||A(X) - b|| / (1 + ||b||)
- `dual_res`: Relative dual feasibility residual |min(λ_min(Z), 0)| / (1 + ||C||)
  where Z = C - A*(y)
- `comp_gap`: Relative complementarity gap |⟨Z,X⟩| / (1 + |⟨C,X⟩| + |⟨b,y⟩|)
- `violation`: Maximum of the three measures (overall KKT violation)
"""
function kkt_violation(A,Astar,C,b,X,y)
    r = A(X) .- b
    Z = C .- Astar(y)
    lambda_min = eigmin(Symmetric(Z))
    dual_viol = abs(min(lambda_min,0.0))
    comp = abs(dot(Z,X))

    primal_res = norm(r)/(1+norm(b))
    dual_res = dual_viol/(1+norm(C))
    comp_gap = comp/(1+abs(dot(C,X))+abs(dot(b,y)))
    return (primal_res, dual_res, comp_gap, max(primal_res, dual_res, comp_gap))
end

"""
    log_iteration(opt, iter, elapsed, obj, rank, primal_res, dual_res, comp_gap, 
                  violation, subsolver_time, kkt_time, rank_expansion_time)

Log information about the current iteration

# Arguments
- `opt`: Algorithm options (contains output stream)
- `iter`: Current iteration number
- `elapsed`: Total elapsed time (seconds)
- `obj`: Objective function value
- `rank`: Current rank of the factorization
- `primal_res`: Primal residual
- `dual_res`: Dual residual
- `comp_gap`: Complementarity gap
- `violation`: Overall KKT violation
- `subsolver_time`: Time spent solving subproblem (seconds)
- `kkt_time`: Time spent computing KKT violations (seconds)
- `rank_expansion_time`: Time spent on rank expansion (seconds)
"""
function log_iteration(opt, iter, elapsed, obj, rank,
                       primal_res, dual_res, comp_gap, violation,
                       subsolver_time, kkt_time, rank_expansion_time)

    println(opt.out_stream,
        "$iter," *
        "$elapsed," *
        "$obj," *
        "$rank," *
        "$primal_res," *
        "$dual_res," *
        "$comp_gap," *
        "$violation," *
        "$subsolver_time," *
        "$kkt_time," *
        "$rank_expansion_time")

    flush(opt.out_stream)
end

"""
    alora(A, Astar, C, b, n, r0; opt=ALORAOptions())

Main entrypoint to the algorithm.

# Arguments
- `A`: Linear operator A: ℝⁿˣⁿ → ℝᵐ representing primal constraints
- `Astar`: Adjoint operator A*: ℝᵐ → ℝⁿˣⁿ
- `C`: Cost matrix (n×n symmetric)
- `b`: Constraint right-hand side (length m)
- `n`: Dimension of the matrix variable
- `r0`: Initial rank for factorization

# Keyword Arguments
- `opt::ALORAOptions = ALORAOptions()`: Algorithm options

# Returns
A tuple `(X, F, y)` where:
- `X`: Primal optimal solution (n×n symmetric positive semidefinite matrix)
- `F`: Factor matrix such that X = F*F' (n×r where r is the final rank)
- `y`: Dual optimal solution (length m vector)

# Algorithm Overview
ALORA solves the semidefinite program:
```
    minimize    ⟨C, X⟩
    subject to  A(X) = b
                X ⪰ 0
```

The algorithm uses:
1. Burer-Monteiro factorization: X = F*F' to enforce positive semidefiniteness
2. Augmented Lagrangian method to handle equality constraints
3. Adaptive rank expansion by detecting negative curvature directions
4. Dual variable updates via gradient ascent

# Example
```julia
# Define problem
A(X) = [sum(X)]  # Example linear operator
Astar(y) = fill(y[1], n, n)  # Adjoint
C = randn(n, n); C = C + C'  # Symmetric cost matrix
b = [1.0]  # Constraint

# Solve
X, F, y = alora(A, Astar, C, b, n, 5)
```
"""
function alora(A,Astar,C,b,n,r0; opt=ALORAOptions())
    start_time = time_ns()

    F = randn(n,r0)
    y = zeros(length(b))
    if opt.verbose
        println(opt.out_stream,
    "iter,time,objective,rank," *
    "primal_res,dual_res,comp_gap,kkt_total," *
    "subsolver_time,kkt_time,rank_time")
    end
    for iter in 1:opt.max_iters
        t0 = time_ns()
        F = solve_BM_subproblem(A,Astar,C,b,opt.rho,y,F,opt)
        subsolver_time = (time_ns() - t0)/1e9

        t0 = time_ns()
        X  = Symmetric(F*F')
        GX = gradLrho_X(A,Astar,C,b,opt.rho,X,y)

        if size(F,2) < opt.max_rank
            decomp, _ = partialschur(Symmetric(GX),
                                     nev=opt.neg_curv_eigs, which=SR())
            evals = decomp.eigenvalues
            vecs = decomp.Q
            evals = real.(evals)
            if minimum(evals, init=1000) < -opt.eig_tol
                V = real.(vecs)
                S = solve_small_SDP(A,Astar,C,b,opt.rho,y,F,V)

                evals_S, vecs_S = eigen(S)
                evals_S = max.(evals_S,0.0)
                sqrtS   = vecs_S *
                         Diagonal(sqrt.(evals_S)) * vecs_S'

                F = hcat(F, V*sqrtS)
            end
        end
        rank_expansion_time = (time_ns() - t0)/1e9
        
        t0 = time_ns()
        X = Symmetric(F*F')
        y .+= opt.rho .* (b .- A(X))
        primal_res, dual_res, comp_gap, violation = kkt_violation(A,Astar,C,b,X,y) 
        kkt_time = (time_ns() - t0)/1e9

        if opt.verbose && iter % opt.log_freq == 0
            obj = sum(C .* X)
            rank = minimum(size(F))
            elapsed = (time_ns() - start_time)/1e9
            log_iteration(opt, iter, elapsed, obj, rank,
                       primal_res, dual_res, comp_gap, violation,
                       subsolver_time, kkt_time, rank_expansion_time)
        end

        if violation < opt.epsilon
            return X,F,y
        end
    end

    return Symmetric(F*F'), F, y
end
