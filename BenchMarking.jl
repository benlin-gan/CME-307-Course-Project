using LinearAlgebra
using Arpack
using NPZ
using SparseArrays
using JuMP
using MosekTools
import ProxSDP
import SCS
import Mosek


include("ALM.jl")

function create_maxcut_model(W::AbstractMatrix)
    n, n2 = size(W)
    @assert n == n2 "W must be square"

    Wsym = 0.5 * (W + W')
    Wsym[diagind(Wsym)] .= 0.0

    d = vec(sum(Wsym, dims=2))
    D = Diagonal(d)
    L = D - Wsym

    model = Model()

    @variable(model, X[1:n, 1:n], PSD)

    @constraint(model, [i=1:n], X[i, i] == 1)

    @objective(model, Max, 0.25 * dot(L, X))

    return model
end



function build_alora_input(file)
    A = npzread(file)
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
    return A_adj, A_op, Astar_op, C, b, n, r0
end
function maxcut_value_from_X(W, X)
    n = size(W, 1)
    val = 0.0
    for i in 1:n-1, j in i+1:n
        val += W[i, j] * (1 - X[i, j])
    end
    return 0.25 * val
end

function precompile_alora(n_small=10, r_small=2, m_small=5)
    A_dummy = X -> rand(m_small)
    Astar_dummy = y -> Symmetric(rand(n_small, n_small))
    C_dummy = Symmetric(rand(n_small, n_small))
    b_dummy = rand(m_small)

    opt_dummy = ALORAOptions(
        max_iters=2,
        inner_gd_iters=5,
        verbose=false
    )

    alora(A_dummy, Astar_dummy, C_dummy, b_dummy, n_small, r_small; opt=opt_dummy)

    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    baselines = [
        ("ProxSDP", optimizer_with_attributes(ProxSDP.Optimizer, "log_verbose" => true)),
        ("Mosek",   optimizer_with_attributes(Mosek.Optimizer, "LOG" => 10)),
    ]
    baselines = []
    options = ALORAOptions()
    options.verbose = true
    options.log_freq = 1
    for fname in readdir("dimacs")
        base, _ = splitext(fname)
        model = create_maxcut_model(npzread("dimacs/$(fname)"))
        for (method, opt) in baselines
            dir = mkpath("maxcut_metrics/$(method)_$(base)")
            set_optimizer(model, opt)
            open("$(dir)/log.txt", "w") do file_io
                redirect_stdout(file_io) do 
                    optimize!(model)
                end
            end
        end
        for method in ["adam", "adagrad", "hdm"]
                dir = mkpath("maxcut_metrics/$(method)_$(base)")
                log_file = "$(dir)/log.csv"
                println(log_file)
                f = open(log_file, "w")
                options.out_stream = f
                if method == "vanilla"
                    options.use_second_order = false 
                    options.use_adam = false 
                    options.use_adagrad = false 
                    options.use_hdm = false 
                elseif method == "conjugate"
                    options.use_second_order = true 
                    options.use_adam = false 
                    options.use_adagrad = false 
                    options.use_hdm = false 
                elseif method == "adam"
                    options.use_second_order = false
                    options.use_adam = true
                    options.use_adagrad = false 
                    options.use_hdm = false 
                elseif method == "adagrad"
                    options.use_second_order = false
                    options.use_adam = false
                    options.use_adagrad = true 
                    options.use_hdm = false 
                elseif method == "hdm"
                    options.use_second_order = false
                    options.use_adam = false
                    options.use_adagrad = false 
                    options.use_hdm = true 
                end
                A_adj, A_op, Astar_op, C, b, n, r0 = build_alora_input("dimacs/$(fname)")
                X_opt, F_opt, y_opt = alora(A_op, Astar_op, C, b, n, r0; opt=options)
                npzwrite("$(dir)/X.npy", X_opt)
                npzwrite("$(dir)/F.npy", F_opt)
                npzwrite("$(dir)/y.npy", y_opt)

                proxy_obj = sum(C .* X_opt)
                true_obj = maxcut_value_from_X(A_adj, X_opt)
                open("$(dir)/objectives.txt", "w") do g
                println(g, proxy_obj, ",", true_obj)
                end
                close(f)
        end
    end
end
