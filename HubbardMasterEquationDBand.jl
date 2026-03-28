module HubbardMasterEquationDBand

using LinearAlgebra
using Printf
using DelimitedFiles
using ..HubbardDMRG: RetainedSpace, Transition

export LeadParams, fermi, lead_window, build_rate_matrix, stationary_distribution,
       current_from_lead, solve_master_equation, print_me_summary

"""
带有限带宽的 lead 参数。

默认约定（对齐 QmeQ 常见用法）：
- 带宽窗口是 [-dband, +dband]
- 带中心默认在 0.0
- μ_L / μ_R 只进入 Fermi 分布，不移动带中心

如果你想让左右 lead 有不同带宽，可以分别传：
- dband_L
- dband_R

如果你想恢复旧的“宽带近似”，可设：
- dband = Inf
"""
struct LeadParams
    mu_L::Float64
    mu_R::Float64
    T_L::Float64
    T_R::Float64
    Gamma_L_up::Float64
    Gamma_L_dn::Float64
    Gamma_R_up::Float64
    Gamma_R_dn::Float64
    dband_L::Float64
    dband_R::Float64
    band_center_L::Float64
    band_center_R::Float64
end

function LeadParams(;
    mu_L,
    mu_R,
    T_L,
    T_R,
    Gamma_L_up,
    Gamma_L_dn,
    Gamma_R_up,
    Gamma_R_dn,
    dband=Inf,
    dband_L=dband,
    dband_R=dband,
    band_center_L=0.0,
    band_center_R=0.0,
)
    return LeadParams(
        Float64(mu_L), Float64(mu_R), Float64(T_L), Float64(T_R),
        Float64(Gamma_L_up), Float64(Gamma_L_dn), Float64(Gamma_R_up), Float64(Gamma_R_dn),
        Float64(dband_L), Float64(dband_R),
        Float64(band_center_L), Float64(band_center_R),
    )
end

function gamma(leads::LeadParams, alpha::Symbol, spin::Symbol)
    if alpha == :L && spin == :up
        return leads.Gamma_L_up
    elseif alpha == :L && spin == :dn
        return leads.Gamma_L_dn
    elseif alpha == :R && spin == :up
        return leads.Gamma_R_up
    elseif alpha == :R && spin == :dn
        return leads.Gamma_R_dn
    else
        throw(ArgumentError("未知 alpha/spin = $alpha / $spin"))
    end
end

mu(leads::LeadParams, alpha::Symbol) = alpha == :L ? leads.mu_L : leads.mu_R
temp(leads::LeadParams, alpha::Symbol) = alpha == :L ? leads.T_L : leads.T_R
dband(leads::LeadParams, alpha::Symbol) = alpha == :L ? leads.dband_L : leads.dband_R
band_center(leads::LeadParams, alpha::Symbol) = alpha == :L ? leads.band_center_L : leads.band_center_R

function fermi(E::Real, μ::Real, T::Real)
    if T <= 0
        return E < μ ? 1.0 : 0.0
    end
    x = (E - μ) / T
    if x > 60
        return 0.0
    elseif x < -60
        return 1.0
    else
        return 1.0 / (exp(x) + 1.0)
    end
end

"""
有限带宽窗口函数。

QmeQ 的常见 wide-band + finite D 约定可理解为：
    ρ(ω) = const,   for ω ∈ [center-D, center+D]
    ρ(ω) = 0,       otherwise

默认 center = 0。
因此当 |ω| > D 时，对应跃迁率被切掉。
"""
function lead_window(leads::LeadParams, alpha::Symbol, ω::Real)
    D = dband(leads, alpha)
    c = band_center(leads, alpha)
    if isinf(D)
        return 1.0
    else
        return abs(ω - c) <= D ? 1.0 : 0.0
    end
end

function build_rate_matrix(retained::RetainedSpace, transitions::Vector{Transition}, leads::LeadParams)
    n = length(retained.states)
    W = zeros(Float64, n, n)

    for tr in transitions
        ia = retained.label_to_global[tr.a]
        ib = retained.label_to_global[tr.b]
        Γ = gamma(leads, tr.alpha, tr.spin)
        μ = mu(leads, tr.alpha)
        T = temp(leads, tr.alpha)
        wt = abs2(tr.amp)
        bandfac = lead_window(leads, tr.alpha, tr.deltaE)

        rate_in = Γ * bandfac * wt * fermi(tr.deltaE, μ, T)              # b <- a
        rate_out = Γ * bandfac * wt * (1.0 - fermi(tr.deltaE, μ, T))     # a <- b

        W[ib, ia] += rate_in
        W[ia, ia] -= rate_in

        W[ia, ib] += rate_out
        W[ib, ib] -= rate_out
    end
    return W
end

function stationary_distribution(W::Matrix{Float64}; tol::Float64=1e-14)
    n = size(W, 1)
    n == size(W, 2) || throw(ArgumentError("W 必须是方阵"))

    row_strength = vec(sum(abs.(W), dims=2))
    col_strength = vec(sum(abs.(W), dims=1))
    strength = row_strength .+ col_strength
    active = findall(x -> x > tol, strength)

    if isempty(active)
        error("所有速率都为 0；当前参数下没有任何可用跃迁，无法定义唯一稳态。")
    end

    ninactive = n - length(active)
    if ninactive > 0
        @warn "发现 $(ninactive) 个与其余态完全断开的保留态；已将这些态的稳态概率置零。建议适当减少每个扇区保留的激发态数。"
    end

    Wred = W[active, active]
    m = size(Wred, 1)

    A = vcat(Wred, reshape(ones(Float64, m), 1, m))
    b = vcat(zeros(Float64, m), [1.0])

    Pred = A \ b
    for i in eachindex(Pred)
        if abs(Pred[i]) < 1e-14
            Pred[i] = 0.0
        end
    end

    if minimum(Pred) < -1e-8
        @warn "最小二乘稳态出现较明显负概率，将在裁零后重新归一化。" minimum_P=minimum(Pred)
    end

    Pred .= max.(Pred, 0.0)
    s = sum(Pred)
    s > 0 || error("稳态概率求和 <= 0")
    Pred ./= s

    P = zeros(Float64, n)
    P[active] .= Pred
    return P
end

function current_from_lead(retained::RetainedSpace, transitions::Vector{Transition}, leads::LeadParams, P::Vector{Float64}, alpha::Symbol)
    I = 0.0
    for tr in transitions
        tr.alpha == alpha || continue
        ia = retained.label_to_global[tr.a]
        ib = retained.label_to_global[tr.b]
        Γ = gamma(leads, tr.alpha, tr.spin)
        μ = mu(leads, tr.alpha)
        T = temp(leads, tr.alpha)
        wt = abs2(tr.amp)
        bandfac = lead_window(leads, tr.alpha, tr.deltaE)

        rate_in = Γ * bandfac * wt * fermi(tr.deltaE, μ, T)
        rate_out = Γ * bandfac * wt * (1.0 - fermi(tr.deltaE, μ, T))

        I += rate_in * P[ia] - rate_out * P[ib]
    end
    return I
end

function solve_master_equation(retained::RetainedSpace, transitions::Vector{Transition}, leads::LeadParams)
    length(transitions) > 0 || error("没有可用跃迁，无法构造主方程。")
    W = build_rate_matrix(retained, transitions, leads)
    P = stationary_distribution(W)
    I_L = current_from_lead(retained, transitions, leads, P, :L)
    I_R = current_from_lead(retained, transitions, leads, P, :R)
    return (W=W, P=P, I_L=I_L, I_R=I_R)
end

function print_me_summary(retained::RetainedSpace, out; nshow::Int=12)
    P = out.P
    println("\n", "="^80)
    println("主方程结果（有限带宽 lead）")
    @printf("I_L = %+ .12e\n", out.I_L)
    @printf("I_R = %+ .12e\n", out.I_R)
    @printf("I_L + I_R = %+ .12e\n", out.I_L + out.I_R)
    @printf("max column sum of W = %.6e\n", maximum(abs.(vec(sum(out.W, dims=1)))))
    @printf("sum(P) = %.12f\n", sum(P))
    @printf("max residual |W*P| = %.6e\n", maximum(abs.(out.W * P)))

    println("\n前若干个保留态的占据概率：")
    nshow2 = min(nshow, length(retained.states))
    for i in 1:nshow2
        lab = retained.states[i]
        E = retained.energies[i]
        p = P[i]
        @printf("  %3d : (N=%2d, Sz2=%2d, idx=%2d), E=% .10f, P=%.6e\n",
                i, lab.N, lab.Sz2, lab.idx, E, p)
    end
    println("="^80)
end

end # module
