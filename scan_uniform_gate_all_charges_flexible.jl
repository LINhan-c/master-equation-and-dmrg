#!/usr/bin/env julia

if !isdefined(Main, :HubbardDMRG)
    include("HubbardDMRG.jl")
end

if !isdefined(Main, :HubbardMasterEquation)
    include("HubbardMasterEquation.jl")
end

using Printf
using DelimitedFiles

function _ensure_parent_dir(path::AbstractString)
    parent = dirname(path)
    if !isempty(parent) && parent != "."
        mkpath(parent)
    end
    return nothing
end

function _try_load_plots()
    try
        @eval import Plots
        return true
    catch err
        @warn "未检测到 Plots.jl，画图函数将不可用。先运行: using Pkg; Pkg.add(\"Plots\")" exception=(err, catch_backtrace())
        return false
    end
end

_tofloatvec(x) = Float64.(collect(x))

"""
生成“全占据数低能态”扇区列表，并允许用户自己决定每个 N 保留多少态。

- nstates_by_N: Dict{Int,Int}
  例如 Dict(0=>1, 1=>2, 2=>3)
- 若某个 N 不在 nstates_by_N 中，则使用默认值
- 若某个 N 对应 nstates <= 0，则跳过该 N
"""
function flexible_sector_specs_all_charges(
    L::Int;
    include_odd_pm::Bool=true,
    nstates_default_even::Int=1,
    nstates_default_odd::Int=1,
    nstates_by_N::Dict{Int,Int}=Dict{Int,Int}(),
    even_sz2s::Vector{Int}=[0],
    odd_sz2s::Union{Nothing,Vector{Int}}=nothing,
)::Vector{Main.HubbardDMRG.SectorSpec}
    odd_list = odd_sz2s === nothing ? (include_odd_pm ? [1, -1] : [1]) : odd_sz2s

    specs = Main.HubbardDMRG.SectorSpec[]
    for N in 0:(2L)
        nst = haskey(nstates_by_N, N) ? nstates_by_N[N] : (iseven(N) ? nstates_default_even : nstates_default_odd)
        nst <= 0 && continue

        if iseven(N)
            for Sz2 in even_sz2s
                push!(specs, Main.HubbardDMRG.SectorSpec(N, Sz2, nst))
            end
        else
            for Sz2 in odd_list
                push!(specs, Main.HubbardDMRG.SectorSpec(N, Sz2, nst))
            end
        end
    end
    return specs
end

function groundstate_energy_by_charge(dmrg_out)
    E0 = Dict{Int, Float64}()
    chosen = Dict{Int, Tuple{Int,Int}}()
    for (lab, E) in zip(dmrg_out.retained.states, dmrg_out.retained.energies)
        N = lab.N
        if !haskey(E0, N) || E < E0[N]
            E0[N] = E
            chosen[N] = (lab.Sz2, lab.idx)
        end
    end
    return (E0=E0, chosen=chosen)
end

function charge_addition_energies(gs)
    deltas = Dict{Int, Float64}()
    for N in sort(collect(keys(gs.E0)))
        if haskey(gs.E0, N + 1)
            deltas[N] = gs.E0[N + 1] - gs.E0[N]
        end
    end
    return deltas
end

function resonance_estimates(gs, leads; α::Real=1.0)
    abs(α) > 0 || throw(ArgumentError("α 不能为 0"))
    deltas = charge_addition_energies(gs)
    rows = NamedTuple[]
    for N in sort(collect(keys(deltas)))
        Δ = deltas[N]
        push!(rows, (
            N = N,
            delta0 = Δ,
            Vg_res_muL = (Δ - leads.mu_L) / α,
            Vg_res_muR = (Δ - leads.mu_R) / α,
        ))
    end
    return rows
end

function shift_transitions_for_uniform_gate(base_transitions, Vg::Real; α::Real=1.0)
    dshift = Float64(α * Vg)
    return [
        Main.HubbardDMRG.Transition(tr.a, tr.b, tr.alpha, tr.spin, tr.amp, tr.deltaE - dshift)
        for tr in base_transitions
    ]
end

function solve_uniform_gate_fast(retained, base_transitions, leads, Vg::Real; α::Real=1.0)
    transitions = shift_transitions_for_uniform_gate(base_transitions, Vg; α=α)
    me_out = Main.HubbardMasterEquation.solve_master_equation(retained, transitions, leads)
    return (
        Vg = Float64(Vg),
        transitions = transitions,
        W = me_out.W,
        P = me_out.P,
        I_L = me_out.I_L,
        I_R = me_out.I_R,
    )
end

function run_uniform_gate_all_charges_fast_scan(
    chain;
    leads,
    Vg_list::AbstractVector{<:Real},
    α::Real=1.0,
    sector_specs::Vector{Main.HubbardDMRG.SectorSpec},
    schedule=Main.HubbardDMRG.DMRGSchedule(),
)
    println("\n", "#"^80)
    println("阶段 1：只做一次 DMRG / 全占据数低能态")
    println("#"^80)

    dmrg_out = Main.HubbardDMRG.run_dmrg_stage(
        chain;
        sector_specs=sector_specs,
        schedule=schedule,
    )

    gs = groundstate_energy_by_charge(dmrg_out)
    res_rows = resonance_estimates(gs, leads; α=α)

    nv = length(Vg_list)
    I_L = zeros(Float64, nv)
    I_R = zeros(Float64, nv)
    I_abs = zeros(Float64, nv)

    println("\n", "#"^80)
    println("阶段 2：统一 gate 快速扫描（不重跑 DMRG）")
    println("#"^80)

    for (k, Vg) in enumerate(Vg_list)
        println("\n", "="^80)
        @printf("Fast gate point %d / %d, Vg = %.6f\n", k, nv, Float64(Vg))

        out = solve_uniform_gate_fast(
            dmrg_out.retained,
            dmrg_out.transitions,
            leads,
            Vg;
            α=α,
        )

        I_L[k] = out.I_L
        I_R[k] = out.I_R
        I_abs[k] = abs(out.I_L)

        @printf("  I_L = %+ .12e, I_R = %+ .12e, |I| = %.12e\n", out.I_L, out.I_R, I_abs[k])
        @printf("  max column sum of W = %.6e\n", maximum(abs.(vec(sum(out.W, dims=1)))))
        @printf("  max residual |W*P| = %.6e\n", maximum(abs.(out.W * out.P)))
    end

    return (
        dmrg_out = dmrg_out,
        groundstates = gs,
        resonances = res_rows,
        Vg = Float64.(collect(Vg_list)),
        I_L = I_L,
        I_R = I_R,
        I_abs = I_abs,
    )
end

function save_current_scan_csv(path::AbstractString, scan)
    _ensure_parent_dir(path)
    open(path, "w") do io
        println(io, "Vg,I_L,I_R,I_abs")
        for i in eachindex(scan.Vg)
            @printf(io, "%.16e,%.16e,%.16e,%.16e\n",
                    scan.Vg[i], scan.I_L[i], scan.I_R[i], scan.I_abs[i])
        end
    end
    println("已保存 CSV: " * path)
    return path
end

function save_groundstate_energies_csv(path::AbstractString, gs)
    _ensure_parent_dir(path)
    open(path, "w") do io
        println(io, "N,E0,Sz2,idx")
        for N in sort(collect(keys(gs.E0)))
            Sz2, idx = gs.chosen[N]
            @printf(io, "%d,%.16e,%d,%d\n", N, gs.E0[N], Sz2, idx)
        end
    end
    println("已保存 CSV: " * path)
    return path
end

function save_resonance_estimates_csv(path::AbstractString, rows)
    _ensure_parent_dir(path)
    open(path, "w") do io
        println(io, "N,delta0,Vg_res_muL,Vg_res_muR")
        for row in rows
            @printf(io, "%d,%.16e,%.16e,%.16e\n",
                    row.N, row.delta0, row.Vg_res_muL, row.Vg_res_muR)
        end
    end
    println("已保存 CSV: " * path)
    return path
end

function plot_current_scan_with_resonances(path::AbstractString, scan)
    _try_load_plots() || return nothing
    _ensure_parent_dir(path)

    x = _tofloatvec(scan.Vg)
    y = _tofloatvec(scan.I_abs)

    plotf = getproperty(Main.Plots, :plot)
    xlabelf! = getproperty(Main.Plots, :xlabel!)
    ylabelf! = getproperty(Main.Plots, :ylabel!)
    titlef! = getproperty(Main.Plots, :title!)
    vlinef! = getproperty(Main.Plots, :vline!)
    savefigf = getproperty(Main.Plots, :savefig)

    plt = nothing
    try
        plt = Base.invokelatest(
            plotf,
            x,
            y;
            lw=2,
            marker=:circle,
            xlabel="Vg",
            ylabel="|I|",
            title="Uniform gate fast scan (flexible all-charge low-energy states)",
            label=false,
            legend=false,
        )
    catch err
        @warn "Plots.plot 的完整关键字调用失败，改用兼容性更高的最小调用。" exception=(err, catch_backtrace())
        plt = Base.invokelatest(plotf, x, y)
        try
            Base.invokelatest(xlabelf!, plt, "Vg")
            Base.invokelatest(ylabelf!, plt, "|I|")
            Base.invokelatest(titlef!, plt, "Uniform gate fast scan (flexible all-charge low-energy states)")
        catch
        end
    end

    for row in scan.resonances
        try
            Base.invokelatest(vlinef!, plt, [row.Vg_res_muL]; label=false, linestyle=:dash)
            Base.invokelatest(vlinef!, plt, [row.Vg_res_muR]; label=false, linestyle=:dot)
        catch
        end
    end

    Base.invokelatest(savefigf, plt, path)
    println("已保存图像: " * path)
    return plt
end

function save_uniform_gate_all_charges_flexible_all(prefix::AbstractString, scan)
    save_current_scan_csv(prefix * "_current.csv", scan)
    save_groundstate_energies_csv(prefix * "_groundstates.csv", scan.groundstates)
    save_resonance_estimates_csv(prefix * "_resonances.csv", scan.resonances)
    plot_current_scan_with_resonances(prefix * "_current.png", scan)
    return nothing
end

function main_uniform_gate_all_charges_flexible()
    L = 6
    t = -0.5

    chain = Main.HubbardDMRG.python_like_chain(
        nsingle = L,
        vgate   = 0.0,
        detArr  = [0.0],
        tcnn    = [0.44,0.28,0.58,0.17,0.5],
        Unn     = [4.54,3.08,3.35,2.59,3.08,3.39],
        Vnn     = [2,1.34,2,1.18,2.37],
        eps     = [0.0],
    )

    leads = Main.HubbardMasterEquation.LeadParams(
        mu_L=0.001,
        mu_R=-0.001,
        T_L=0.025,
        T_R=0.025,
        Gamma_L_up=1e-4,
        Gamma_L_dn=1e-4,
        Gamma_R_up=1e-4,
        Gamma_R_dn=1e-4,
    )

    schedule = Main.HubbardDMRG.DMRGSchedule(
        nsweeps=8,
        maxdim=[20, 50, 100, 200, 400, 600, 800, 1000],
        cutoff=1e-8,
        penalty_weight=20.0,
        init_linkdim=4,
        seed=1234,
    )

    # 这里就是你可以“自己选择”的部分：
    # - 不在 Dict 里的 N 用默认值
    # - 写成 0 的 N 会被跳过
    nstates_by_N = Dict(
        0 => 1,
        1 => 1,
        2 => 2,
        3 => 2,
        4 => 3,
        5 => 3,
        6 => 3,
        7 => 3,
        8 => 3,
        9 => 2,
        10 => 2,
        11 => 1,
        12 => 1,
        13 => 1,
        14 => 1,
        15 => 1,
        16 => 1,
        17 => 1,
        18 => 1,
        19 => 1,
        20 => 1,
        21 => 1,
        22 => 1,
        23 => 1,
        24 => 1,
        25 => 1,
        26 => 1,
        27 => 1,
        28 => 1,
        29 => 1,
        30 => 1,
        31 => 1,
        32 => 1,
    )

    sectors = flexible_sector_specs_all_charges(
        L;
        include_odd_pm=true,
        nstates_default_even=1,
        nstates_default_odd=1,
        nstates_by_N=nstates_by_N,
        even_sz2s=[0],
        odd_sz2s=[1, -1],
    )

    Vg_list = collect(range(-12.0, 5.0; length=161))

    scan = run_uniform_gate_all_charges_fast_scan(
        chain;
        leads=leads,
        Vg_list=Vg_list,
        α=-1.0,
        sector_specs=sectors,
        schedule=schedule,
    )

    save_uniform_gate_all_charges_flexible_all("output/uniform_gate_all_charges_flexible", scan)
    return scan
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_uniform_gate_all_charges_flexible()
end
main_uniform_gate_all_charges_flexible()