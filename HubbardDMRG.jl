module HubbardDMRG

using ITensors
using ITensorMPS
using Printf
using Random

export HubbardChainParams, DMRGSchedule, SectorSpec, SectorState, SectorData,
       ManyBodyStateLabel, RetainedSpace, Transition,
       python_like_chain, make_sites, build_hubbard_mpo,
       solve_sector_dmrg, build_retained_space, default_sector_specs_half_filling,
       boundary_creation_terms, collect_transitions, shifted_chain, gated_chain,
       run_dmrg_stage

# =========================
# 数据结构
# =========================

struct HubbardChainParams
    L::Int
    t_hop::Vector{Float64}   # 长度 L-1
    U::Vector{Float64}       # 长度 L
    V_nn::Vector{Float64}    # 长度 L-1
    eps::Vector{Float64}     # 长度 L
end

"""
把站点参数自动扩展到长度 L。

规则：
- nothing -> 全 0
- 标量 -> 全部填同一个值
- 向量长度刚好等于 L -> 直接使用
- 向量太短 -> 循环重复直到补满
- 向量太长 -> 自动截断到前 L 个
"""
function _expand_site_param(x, L::Int, name::AbstractString)
    if x === nothing
        return zeros(Float64, L)
    elseif x isa Number
        return fill(Float64(x), L)
    else
        v = Float64.(collect(x))
        if length(v) == L
            return v
        elseif isempty(v)
            @warn "$(name) 是空数组，已按全 0 处理。"
            return zeros(Float64, L)
        elseif length(v) < L
            @warn "$(name) 的长度为 $(length(v))，小于 L=$(L)；已按循环重复方式自动补齐。"
            return [v[mod1(i, length(v))] for i in 1:L]
        else
            @warn "$(name) 的长度为 $(length(v))，大于 L=$(L)；已自动截断到前 $(L) 个元素。"
            return v[1:L]
        end
    end
end

"""
把键参数自动扩展到长度 L-1。
"""
function _expand_bond_param(x, Lm1::Int, name::AbstractString)
    if x === nothing
        return zeros(Float64, Lm1)
    elseif x isa Number
        return fill(Float64(x), Lm1)
    else
        v = Float64.(collect(x))
        if length(v) == Lm1
            return v
        elseif isempty(v)
            @warn "$(name) 是空数组，已按全 0 处理。"
            return zeros(Float64, Lm1)
        elseif length(v) < Lm1
            @warn "$(name) 的长度为 $(length(v))，小于目标长度 $(Lm1)；已按循环重复方式自动补齐。"
            return [v[mod1(i, length(v))] for i in 1:Lm1]
        else
            @warn "$(name) 的长度为 $(length(v))，大于目标长度 $(Lm1)；已自动截断到前 $(Lm1) 个元素。"
            return v[1:Lm1]
        end
    end
end

function HubbardChainParams(;
    L::Int,
    t_hop=nothing,
    U=nothing,
    V_nn=nothing,
    eps=nothing,
    tcnn=nothing,
    Unn=nothing,
    Vnn=nothing,
    detArr=nothing,
    vgate::Real=0.0,
)
    th = t_hop === nothing ? tcnn : t_hop
    Ux = U === nothing ? Unn : U
    Vx = V_nn === nothing ? Vnn : V_nn

    epsv = _expand_site_param(eps, L, "eps")
    detv = _expand_site_param(detArr, L, "detArr")
    eps_total = epsv .+ Float64(vgate) .+ detv

    thv = _expand_bond_param(th, L - 1, "t_hop/tcnn")
    Uv  = _expand_site_param(Ux, L, "U/Unn")
    Vv  = _expand_bond_param(Vx, L - 1, "V_nn/Vnn")

    return HubbardChainParams(L, thv, Uv, Vv, eps_total)
end

function python_like_chain(;
    nsingle::Int,
    vgate::Real=0.0,
    detArr=nothing,
    tcnn=nothing,
    Unn=nothing,
    Vnn=nothing,
    eps=nothing,
)
    return HubbardChainParams(
        L=nsingle,
        vgate=vgate,
        detArr=detArr,
        tcnn=tcnn,
        Unn=Unn,
        Vnn=Vnn,
        eps=eps,
    )
end

struct DMRGSchedule
    nsweeps::Int
    maxdim::Vector{Int}
    cutoff::Float64
    penalty_weight::Float64
    init_linkdim::Int
    seed::Int
end

function DMRGSchedule(;
    nsweeps::Int=8,
    maxdim::Vector{Int}=[20, 50, 100, 200, 400, 600, 800, 1000],
    cutoff::Real=1e-9,
    penalty_weight::Real=20.0,
    init_linkdim::Int=4,
    seed::Int=1234,
)
    length(maxdim) == nsweeps || throw(ArgumentError("length(maxdim) 必须等于 nsweeps"))
    return DMRGSchedule(
        nsweeps,
        collect(maxdim),
        Float64(cutoff),
        Float64(penalty_weight),
        init_linkdim,
        seed,
    )
end

struct SectorSpec
    N::Int
    Sz2::Int
    nstates::Int
end

struct SectorState
    N::Int
    Sz2::Int
    idx::Int
    energy::Float64
    psi::MPS
end

struct SectorData
    N::Int
    Sz2::Int
    states::Vector{SectorState}
end
Base.length(sec::SectorData) = length(sec.states)

struct ManyBodyStateLabel
    N::Int
    Sz2::Int
    idx::Int
end

struct RetainedSpace
    states::Vector{ManyBodyStateLabel}
    energies::Vector{Float64}
    label_to_global::Dict{ManyBodyStateLabel, Int}
end

struct Transition
    a::ManyBodyStateLabel
    b::ManyBodyStateLabel
    alpha::Symbol    # :L or :R
    spin::Symbol     # :up or :dn
    amp::ComplexF64
    deltaE::Float64
end

# =========================
# DMRG / 多体态
# =========================

function counts_from_N_Sz2(N::Int, Sz2::Int)
    iseven(N + Sz2) || throw(ArgumentError("N + Sz2 必须为偶数"))
    iseven(N - Sz2) || throw(ArgumentError("N - Sz2 必须为偶数"))
    nup = (N + Sz2) ÷ 2
    ndn = (N - Sz2) ÷ 2
    nup >= 0 || throw(ArgumentError("nup < 0"))
    ndn >= 0 || throw(ArgumentError("ndn < 0"))
    return nup, ndn
end

make_sites(chain::HubbardChainParams) = siteinds("Electron", chain.L; conserve_nf=true, conserve_sz=true)

function build_hubbard_mpo(sites, chain::HubbardChainParams)
    L = chain.L
    os = OpSum()

    for j in 1:L
        if abs(chain.eps[j]) > 0
            ITensorMPS.add!(os, chain.eps[j], "Ntot", j)
        end
    end

    for j in 1:L
        if abs(chain.U[j]) > 0
            ITensorMPS.add!(os, chain.U[j], "Nup", j, "Ndn", j)
        end
    end

    for j in 1:(L - 1)
        if abs(chain.V_nn[j]) > 0
            ITensorMPS.add!(os, chain.V_nn[j], "Ntot", j, "Ntot", j + 1)
        end
    end

    for j in 1:(L - 1)
        t = chain.t_hop[j]
        if abs(t) > 0
            ITensorMPS.add!(os, -t, "Cdagup", j, "Cup", j + 1)
            ITensorMPS.add!(os, -t, "Cdagup", j + 1, "Cup", j)
            ITensorMPS.add!(os, -t, "Cdagdn", j, "Cdn", j + 1)
            ITensorMPS.add!(os, -t, "Cdagdn", j + 1, "Cdn", j)
        end
    end

    return MPO(os, sites)
end

function product_state_strings(chain::HubbardChainParams, N::Int, Sz2::Int)
    L = chain.L
    nup, ndn = counts_from_N_Sz2(N, Sz2)
    nup + ndn <= 2L || throw(ArgumentError("粒子数超过最大容量 2L"))

    states = fill("Emp", L)
    site_order = sortperm(chain.eps)

    ndouble = min(nup, ndn)
    for k in 1:ndouble
        states[site_order[k]] = "UpDn"
    end

    rem_up = nup - ndouble
    rem_dn = ndn - ndouble
    empty_sites = [j for j in site_order if states[j] == "Emp"]

    ptr = 1
    toggle_up = true
    while rem_up > 0 || rem_dn > 0
        ptr <= length(empty_sites) || error("没有足够空位放剩余粒子")
        j = empty_sites[ptr]
        if rem_up > 0 && rem_dn > 0
            if toggle_up
                states[j] = "Up"
                rem_up -= 1
            else
                states[j] = "Dn"
                rem_dn -= 1
            end
            toggle_up = !toggle_up
        elseif rem_up > 0
            states[j] = "Up"
            rem_up -= 1
        else
            states[j] = "Dn"
            rem_dn -= 1
        end
        ptr += 1
    end
    return states
end

function random_initial_mps(sites, chain::HubbardChainParams, N::Int, Sz2::Int, linkdim::Int)
    st = product_state_strings(chain, N, Sz2)
    return random_mps(sites, st; linkdims=linkdim)
end

function solve_sector_dmrg(
    sites,
    H::MPO,
    chain::HubbardChainParams,
    spec::SectorSpec,
    schedule::DMRGSchedule,
)
    penalty_states = MPS[]
    states = SectorState[]

    for n in 1:spec.nstates
        Random.seed!(schedule.seed + 100000 * spec.N + 1000 * (spec.Sz2 + 100) + n)
        psi0 = random_initial_mps(sites, chain, spec.N, spec.Sz2, schedule.init_linkdim)

        if isempty(penalty_states)
            energy, psi = dmrg(H, psi0; nsweeps=schedule.nsweeps, maxdim=schedule.maxdim, cutoff=schedule.cutoff)
        else
            energy, psi = dmrg(
                H, penalty_states, psi0;
                nsweeps=schedule.nsweeps,
                maxdim=schedule.maxdim,
                cutoff=schedule.cutoff,
                weight=schedule.penalty_weight,
            )
        end

        psi = normalize(psi)
        push!(states, SectorState(spec.N, spec.Sz2, n, Float64(real(energy)), deepcopy(psi)))
        push!(penalty_states, deepcopy(psi))

        @printf("  sector (N=%d, Sz2=%d): state %d / %d, energy = %.12f\n",
                spec.N, spec.Sz2, n, spec.nstates, real(energy))
    end

    return SectorData(spec.N, spec.Sz2, states)
end

function build_retained_space(sectors::Vector{SectorData})
    labels = ManyBodyStateLabel[]
    energies = Float64[]
    label_to_global = Dict{ManyBodyStateLabel, Int}()
    g = 1
    for sec in sectors
        for st in sec.states
            lab = ManyBodyStateLabel(st.N, st.Sz2, st.idx)
            push!(labels, lab)
            push!(energies, st.energy)
            label_to_global[lab] = g
            g += 1
        end
    end
    return RetainedSpace(labels, energies, label_to_global)
end

function sector_dict(sectors::Vector{SectorData})
    d = Dict{Tuple{Int, Int}, SectorData}()
    for sec in sectors
        d[(sec.N, sec.Sz2)] = sec
    end
    return d
end

function creation_operator_terms(site::Int, spin::Symbol)::Vector{Tuple{String, Int}}
    opname = spin == :up ? "Cdagup" : spin == :dn ? "Cdagdn" : error("spin 必须是 :up 或 :dn")
    terms = Tuple{String, Int}[]
    for j in 1:(site - 1)
        push!(terms, ("F", j))
    end
    push!(terms, (opname, site))
    return terms
end

function boundary_creation_terms(sites)::Dict{Tuple{Symbol, Symbol}, Vector{Tuple{String, Int}}}
    L = length(sites)
    return Dict(
        (:L, :up) => creation_operator_terms(1, :up),
        (:L, :dn) => creation_operator_terms(1, :dn),
        (:R, :up) => creation_operator_terms(L, :up),
        (:R, :dn) => creation_operator_terms(L, :dn),
    )
end

function apply_operator_terms(psi::MPS, sites, terms::AbstractVector{<:Tuple}; cutoff::Real=1e-12, maxdim::Int=10_000)
    oplist = ops(terms, sites)
    psi2 = apply(oplist, psi; cutoff=cutoff, maxdim=maxdim)
    noprime!(psi2)
    return psi2
end

matrix_element(phi::MPS, psi_after_op::MPS) = ComplexF64(inner(phi, psi_after_op))

function collect_transitions(
    sectors::Vector{SectorData},
    sites,
    Ocache::AbstractDict{Tuple{Symbol, Symbol}, <:AbstractVector{<:Tuple}},
)
    secdict = sector_dict(sectors)
    transitions = Transition[]

    for sec_from in sectors
        N = sec_from.N
        Sz2 = sec_from.Sz2

        for (spin, dSz2) in ((:up, 1), (:dn, -1))
            key_to = (N + 1, Sz2 + dSz2)
            haskey(secdict, key_to) || continue
            sec_to = secdict[key_to]

            for a in sec_from.states
                lab_a = ManyBodyStateLabel(a.N, a.Sz2, a.idx)
                psi_after_cache = Dict{Symbol, MPS}()
                for alpha in (:L, :R)
                    terms = Ocache[(alpha, spin)]
                    psi_after_cache[alpha] = apply_operator_terms(a.psi, sites, terms)
                end

                for b in sec_to.states
                    lab_b = ManyBodyStateLabel(b.N, b.Sz2, b.idx)
                    dE = b.energy - a.energy
                    for alpha in (:L, :R)
                        amp = matrix_element(b.psi, psi_after_cache[alpha])
                        if abs(amp) > 1e-13
                            push!(transitions, Transition(lab_a, lab_b, alpha, spin, amp, dE))
                        end
                    end
                end
            end
        end
    end

    return transitions
end

function default_sector_specs_half_filling(L::Int; nstates_center::Int=2, nstates_charge::Int=2)
    N0 = L
    return SectorSpec[
        SectorSpec(N0, 0, nstates_center),
        SectorSpec(N0 - 1, +1, nstates_charge),
        SectorSpec(N0 - 1, -1, nstates_charge),
        SectorSpec(N0 + 1, +1, nstates_charge),
        SectorSpec(N0 + 1, -1, nstates_charge),
    ]
end

function shifted_chain(chain::HubbardChainParams, λ::Real)
    return HubbardChainParams(L=chain.L, t_hop=chain.t_hop, U=chain.U, V_nn=chain.V_nn, eps=chain.eps .+ Float64(λ))
end

function gated_chain(chain::HubbardChainParams, Vg::Real; α::Real=1.0)
    return HubbardChainParams(L=chain.L, t_hop=chain.t_hop, U=chain.U, V_nn=chain.V_nn, eps=chain.eps .- Float64(α * Vg) .* ones(chain.L))
end

"""
只做 DMRG / 多体态阶段，不做主方程。
返回：
- sites
- H
- sectors
- retained
- transitions
"""
function run_dmrg_stage(
    chain::HubbardChainParams;
    sector_specs::Vector{SectorSpec}=default_sector_specs_half_filling(chain.L),
    schedule::DMRGSchedule=DMRGSchedule(),
)
    Random.seed!(schedule.seed)
    sites = make_sites(chain)
    H = build_hubbard_mpo(sites, chain)

    println("== DMRG 求各扇区低能态 ==")
    sectors = SectorData[]
    for spec in sector_specs
        push!(sectors, solve_sector_dmrg(sites, H, chain, spec, schedule))
    end

    retained = build_retained_space(sectors)
    println("\n== 准备边界产生算符 Jordan–Wigner 串 ==")
    Ocache = boundary_creation_terms(sites)
    println("== 收集允许跃迁 ==")
    transitions = collect_transitions(sectors, sites, Ocache)
    println("  number of transitions = $(length(transitions))")

    return (
        sites=sites,
        H=H,
        sectors=sectors,
        retained=retained,
        transitions=transitions,
    )
end

end # module
