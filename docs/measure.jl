# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

# Run from the library root with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# julia --startup-file=no --project=. docs/measure.jl
# DoubleFloats belongs to the test environment, never to the solver's dependencies.
pushfirst!(LOAD_PATH, normpath(joinpath(@__DIR__, "..", "test")))
using WaveContinuation
using LinearAlgebra: BLAS, Diagonal, Tridiagonal, dot, norm
using Printf: @printf, @sprintf
using DoubleFloats: Double64
BLAS.set_num_threads(1)

const DOCS = @__DIR__
const CREDIT = "# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)"
const NUMBERS = Dict{String,Any}()
const DATA = Dict{String,Tuple{String,Vector}}()

# Accumulate results before replacing any output. Tables share the unrounded
# measurements with the figures. Only small, scientific-notation cells are text.
function record(key, header, rows)
    data = collect(rows)
    n = length(split(header, ','))
    @assert !isempty(data)
    @assert all(row -> length(row) == n && all(isfinite, row), data) key
    DATA[key] = (header, data)
end
scalar(key, x, digits=0) = NUMBERS[key] = (;value=x, digits)
function table(key, header, digits, rows)
    @assert length(header) == length(digits) && all(r -> length(r) == length(header), rows)
    NUMBERS[key] = (;header, digits, rows)
end
sci(x) = iszero(x) ? "0" : @sprintf("%.3e", x)
# Minimal JSON for the finite numbers, short plain-text labels and arrays used here.
function json(s::AbstractString)
    @assert !any(iscntrl, s)
    return "\"" * replace(s, "\\"=>"\\\\", "\""=>"\\\"") * "\""
end
function json(x::Real)
    @assert isfinite(x)
    string(x)
end
json(v::Union{Tuple,AbstractVector}) = "[" * join(json.(v), ", ") * "]"
json(t::NamedTuple) = "{" * join((json(string(k))*": "*json(v) for (k,v) in pairs(t)), ", ") * "}"
function write_results()
    mkpath(joinpath(DOCS, "data"))
    for key in sort(collect(keys(DATA)))
        header, rows = DATA[key]
        open(joinpath(DOCS,"data",key*".csv"),"w") do io
            println(io, CREDIT)
            println(io, header)
            foreach(row -> println(io, join(row, ',')), rows)
        end
    end
    open(joinpath(DOCS,"numbers.json"),"w") do io
        println(io, "{")
        parts = String[]
        for k in sort(collect(keys(NUMBERS)))
            item = NUMBERS[k]
            if hasproperty(item, :rows)
                rows = join(json.(item.rows), ",\n      ")
                val = "{\n    \"header\": $(json(item.header)),\n    \"digits\": $(json(item.digits)),\n    \"rows\": [\n      $rows\n    ]\n  }"
            else
                val = json(item)
            end
            push!(parts, "  "*json(k)*": "*val)
        end
        println(io,join(parts,",\n"),"\n}")
    end
    notation = [
        ("u","State vector","1"), ("p","Continuation parameter","1"),
        ("s","Arclength in the chosen metric","1"), ("a","Local tangent coordinate","1"),
        ("P","Taylor order","1"), ("D","Common Padé denominator","1"),
        ("ε","Core pivot in the bordered example","1"), ("λ_c","Critical Bratu load","1"),
        ("N","Intervals or cosine modes","1"), ("H","Crest to trough height","1"),
        ("L","Wavelength","1"), ("c","Wave speed","1"),
        ("B","Integration constant","1"), ("V_2","Squared norm divided by π","1"),
        ("E","Wave energy","1"), ("I","Wave impulse","1"),
        ("Γ","Circulation term","1"), ("F","Froude number","1"),
        ("L_c","Conformal half length","1"), ("η","Free surface elevation","1")]
    open(joinpath(DOCS,"notation.json"),"w") do io
        println(io,"{\n  \"continuation\": [\n    ",join(json.(notation),",\n    "),"\n  ]\n}")
    end
end

# A common terminal section makes the work comparison independent of how
# many samples are printed inside each high-order arc. A seed costs no step.
function compare(prob, u, p, step, tol; polish=true, pade=false)
    a = continue_branch(prob,u,p,ANM(;order=20,tol,max_arcs=60,corrector_polish=polish,
                                      polish_tol=tol/10,pade))
    b = continue_branch(prob,u,p,PALC(;step,max_step=step,max_steps=250,newton_tol=tol))
    @assert a.status == b.status == :boundary
    @assert norm(a[end].state-b[end].state,Inf) < 5tol
    @assert abs(a[end].parameter-b[end].parameter) < 5tol
    @assert all(pt -> pt.valid && pt.residual_norm <= 1.01tol, a)
    @assert all(pt -> pt.valid && pt.residual_norm <= 1.01tol, b)
    return b, a
end

# Method 0 denotes PALC and method 1 denotes ANM. An anchor is the seed
# or an accepted endpoint. Interpolated ANM samples do not count as steps.
function samples(b, a, j)
    [(method, i-1, Int(i==1 || method==0 || pt.event in (:anm_arc,:boundary)),
      pt.state[j],pt.parameter,pt.arclength,pt.residual_norm)
     for (method,branch) in ((0,b),(1,a)) for (i,pt) in enumerate(branch)]
end

# Boyd (2003), p. 194, equations (15)–(18), rescaled to the unit interval.
# The continuum critical point has q tanh(q)=1 and load 8q² sech²(q).
function bratu()
    q = 1.2
    for _ in 1:6
        q -= (q*tanh(q)-1)/(tanh(q)+q*sech(q)^2)
    end
    exact = 3.513830719125161
    @assert abs(8q^2*sech(q)^2-exact) < 4e-15
    scalar("bratuExactLoad",exact,15)
    data, rows = Tuple[], Tuple[]
    for N in (16,32,64,128)
        n, j = N-1, N÷2
        L = Tridiagonal(fill(1.,n-1),fill(-2.,n),fill(1.,n-1))*N^2
        residual(u,p) = L*u .+ p .* exp.(u)
        jac(u,p) = (Matrix(L+Diagonal(p .* exp.(u))),exp.(u))
        e = Float64.(collect(1:n) .== j)
        stop = MonitorFunction(:centre,(u,p)->u[j];derivative=(u,p)->(e,0.),
                               event=:boundary,levels=2.)
        prob = ZeroProblem(residual;jacobian=jac,metric=EuclideanMetric(state_weight=1/N),
                           monitors=[stop])
        b,a = compare(prob,zeros(n),0.,0.0375,1e-9)
        fb,fa = only(folds(b)),only(folds(a))
        @assert fb.converged && fa.converged
        λ, centre = fb.point.parameter, fb.point.state[j]
        @assert abs(fa.point.parameter-λ) < 1e-9 && abs(fa.point.state[j]-centre) < 1e-9
        err = abs(λ-exact)
        nb,na = b.factorizations,a.factorizations
        push!(data,(N,λ,centre,err,nb,na,length(b)-1,length(a.arcs),fa.point.parameter,
                    fa.point.state[j],fb.residual,fa.residual))
        push!(rows,(N,λ,centre,sci(err),nb,na))
        if N == 64
            record("bratu_branch","method,index,anchor,centre,lambda,s,residual",samples(b,a,j))
            scalar("bratuN64Load",λ,12)
            scalar("bratuPalcFactors",nb)
            scalar("bratuAnmFactors",na)
            scalar("bratuFactorRatio",nb/na,2)
            scalar("bratuPalcSteps",length(b)-1)
            scalar("bratuAnmArcs",length(a.arcs))
        end
        @printf("Bratu N=%d  load=%.13f  steps/arcs=%d/%d  factors=%d/%d\n",
                N,λ,length(b)-1,length(a.arcs),nb,na)
    end
    @assert all(i -> 3.99 < data[i][4]/data[i+1][4] < 4.02, 1:3)
    record("bratu_convergence","N,lambda_c,centre,error,palc_factors,anm_factors,palc_steps,anm_arcs,anm_load,anm_centre,palc_residual,anm_residual",data)
    table("bratu_table",["N","Load","Centre","Load error","PALC","ANM"],[0,9,8,3,0,0],rows)
end

# Govaerts (2000), pp. 63–66. Write the unknowns in the order (y,λ).
# The second row fixes the state y = -1 exactly, even after rounding the
# first right-hand side 1-ε in Float32. The multiplier is close to one.
function bordered()
    rows, data = Tuple[], Tuple[]
    for k in 0:8
        e = Float32(10.0^(-k))
        sol = map((BEDBordered(),BECBordered(),BEMBordered(),DirectBordered())) do solver
            bordered_solve(reshape([e],1,1),[1f0],[1f0],0f0,[1f0-e],-1f0;solver)
        end
        back = map(r -> r.backward_error,sol)
        state = map(r -> abs(Float64(only(r.x))+1),sol)
        @assert !sol[3].used_fallback && sol[3].converged && sol[4].converged
        @assert state[3] == state[4] == 0
        push!(data,(Float64(e),back...,state...))
        push!(rows,(k==0 ? "1" : "1e-$k",sci.(back)...))
        if k == 8
            @assert state[1] == state[2] == 1 && back[3] < 1e-8
            scalar("bemF32Error",back[3],10)
            scalar("bedF32Error",back[1],3)
            scalar("bemF32StateError",state[3])
            scalar("bedF32StateError",state[1])
        end
    end
    record("bordered_comparison","epsilon,bed_backward,bec_backward,bem_backward,direct_backward,bed_y_error,bec_y_error,bem_y_error,direct_y_error",data)
    table("bordered_table",["ε","BED","BEC","BEM","Direct"],[0,3,3,3,3],rows)
end

function scurve()
    u = -1.4
    f(x,p) = [x[1]^3-x[1]-p]
    jac(x,p) = (reshape([3x[1]^2-1],1,1),[-1.])
    stop = MonitorFunction(:endstate,(x,p)->x[1];event=:boundary,levels=1.4)
    # The shared metric has ds² = du² + dp²/5. These are settings for a
    # particular sampling density, not intrinsic costs of either method.
    prob = ZeroProblem(f;jacobian=jac,metric=EuclideanMetric(param_weight=0.2),monitors=[stop])
    b,a = compare(prob,[u],u^3-u,0.0385,1e-8;polish=false)
    @assert length(folds(b)) == length(folds(a)) == 2
    @assert length(a.arcs) == a.factorizations && a.linear_solves == 20length(a.arcs)
    @assert all(s -> abs(abs(s.point.parameter)-2/(3sqrt(3))) < 5e-8, folds(a))
    record("scurve_comparison","method,index,anchor,u,p,s,residual",samples(b,a,1))
    scalar("scurvePalcFactors",b.factorizations)
    scalar("scurveAnmFactors",a.factorizations)
    scalar("scurvePalcSteps",length(b)-1)
    scalar("scurveAnmArcs",length(a.arcs))
    println("S-curve steps/arcs = $(length(b)-1)/$(length(a.arcs)), factors = $(b.factorizations)/$(a.factorizations)")
end

# A constructed, analytically soluble branch tests the simultaneous fit
# of Elhage-Hussein et al. (2000), pp. 6984, 6989 and 6992. The tangent
# makes p=a, with exact Taylor radius 1/2 and a forward pole at 1.
# The degree-six forcing leaves a measurable defect in the rational fit.
function pade_arc()
    function residual(u,p)
        D = (1+2p)*(1-p)
        [(1+2p)*u[1]-p^2, D*u[2]-p^3, D*u[3]-1e-5p^4*(1+1e-3p^2)]
    end
    prob = ZeroProblem(residual)
    tol = 1e-7
    build(pade) = compute_anm_arc(prob,zeros(3),0.,zeros(3),1.,ANM(;order=5,tol,pade))
    t, r = build(false), build(true)
    @assert r.use_pade && r.pade_d ≈ [1.,1.,-2.,0.,0.] && r.pade_d_prev ≈ [1.,1.,-2.]
    @assert r.nearest_pole ≈ 0.5 && r.first_real_pole ≈ 1.
    @assert t.a_end < r.nearest_pole < r.a_end < r.first_real_pole
    @assert r.a_end ≈ 0.95r.first_real_pole && r.a_end == r.a_max
    function defect(arc,h)
        u,p = evaluate_arc(arc,h)
        norm(evaluate_residual(prob,u,p),Inf)
    end
    grid = sort!(unique!(vcat(collect(range(0.,r.a_end;length=381)),t.a_end,0.5)))
    data = [(h,defect(t,h),defect(r,h),t.a_end,r.a_end,r.nearest_pole,r.first_real_pole,tol)
            for h in grid]
    @assert maximum(row -> row[3],data) < tol < last(data)[2]
    record("anm_pade_arc","a,taylor,pade,taylor_end,pade_end,radius,forward_pole,tol",data)
    scalar("taylorEnd",t.a_end,6)
    scalar("padeEnd",r.a_end,2)
    scalar("padePole",r.first_real_pole,2)
    scalar("padeRadius",r.nearest_pole,2)
end

# Even cosine coefficients w₀,...,w₍ₙ₋₁₎ at open midpoint nodes on [0,π].
# Using more nodes than modes gives the dealiased Galerkin product.
function cosine(n, Q=n)
    x = [(j-0.5)/Q for j in 1:Q]
    C = [cospi(m*t) for t in x, m in 0:n-1]
    P = [(m==0 ? 1. : 2.)*C[j,m+1]/Q for m in 0:n-1, j in 1:Q]
    return x,C,P
end

# Equilibrate the seed, or refine a section, on a prescribed linear observation.
function section(prob, w0, c0, row, target)
    w, c = copy(w0), c0
    for _ in 1:16
        r = [evaluate_residual(prob,w,c); dot(row,w)-target]
        norm(r,Inf) < 3e-14 && return w,c
        A,b = evaluate_jacobian(prob,w,c)
        δ = [A b; row' 0.] \ r
        w .-= δ[1:end-1]
        c -= last(δ)
    end
    error("The prescribed section did not converge.")
end

# Even Babenko equations. See Clamond and Dutykh (2013, 2018).
# The zero multiplier is 0 in infinite depth and 1 at unit depth.
function babenko(C,P,K)
    KC = C .* transpose(K)
    function residual(w,c)
        y = C*w
        c^2 .* K .* w .- w .- 0.5 .* K .* (P*y.^2) .- P*(y .* (KC*w))
    end
    function jac(w,c)
        y = C*w
        A = Diagonal(c^2 .* K .- 1) .- K .* (P*(y .* C)) .-
            P*((KC*w) .* C) .- P*(y .* KC)
        return Matrix(A),2c .* K .* w
    end
    ZeroProblem(residual;jacobian=jac)
end

# Compute energy and impulse first. Differentiate their integral definitions
# along the stored tangent independently, without substituting dE = c dI.
function invariants(pt,C,K,dx)
    w,c = pt.state,pt.parameter
    v,t = pt.tangent_state,pt.tangent_param
    y,Ky = C*w,C*(K .* w)
    dy,dKy = C*v,C*(K .* v)
    S = dx*dot(y,Ky)
    dS = dx*(dot(dy,Ky)+dot(y,dKy))
    I,dI = c*S,t*S+c*dS
    V = dx*dot(y.^2,1 .+ Ky)/2
    dV = dx*(dot(y .* dy,1 .+ Ky)+dot(y.^2,dKy)/2)
    E = c*I/2+V
    dE = (t*I+c*dI)/2+dV
    @assert abs(dI) > 1e-9
    return I,E,dE/dI,abs(dE/dI-c)
end

function stokes()
    M = 48
    Q = 2M+4
    _,C,P = cosine(M+1,Q)
    K = Float64.(0:M)
    prob = babenko(C,P,K)
    a = 0.05
    guess = [-a^2/2;a;a^2/2;zeros(M-2)]
    w,c = section(prob,guess,1+a^2/2,Float64.(K .== 1),a)
    row = [isodd(m) ? 1/π : 0. for m in 0:M]
    steep = (w,c) -> dot(row,w)
    grad = (w,c) -> (row,0.)
    prob = add_monitor(prob,:s010,steep;derivative=grad,event=:special,levels=0.10)
    prob = add_monitor(prob,:steepness,steep;derivative=grad,event=:boundary,levels=0.105)
    br = continue_branch(prob,w,c,PALC(step=0.005,max_step=0.006,max_steps=130,
                                      newton_tol=2e-13,detect_folds=false))
    @assert br.status == :boundary && abs(last(br).monitors.steepness-0.105)<1e-11
    s = only(special_points(br;kind=:special)).point
    @assert abs(s.monitors.steepness-0.10)<1e-11
    # Resolve the Bernoulli function on a separate grid including both extrema.
    x = range(0.,1.;length=1025)
    # Refine at identical steepness, including the terminal point. A small
    # Galerkin residual alone does not control the Bernoulli function.
    _,Cf,Pf = cosine(2M+1,4M+4)
    Kf = Float64.(0:2M)
    fine = babenko(Cf,Pf,Kf)
    rowf = [isodd(m) ? 1/π : 0. for m in 0:2M]
    Y = [cospi(m*t) for t in x, m in 0:2M]
    D = [-m*sinpi(m*t) for t in x, m in 0:2M]
    function bernoulli(w,c)
        B = c^2 ./ ((1 .+ Y*(Kf .* w)).^2 .+ (D*w).^2) .+ 2 .* (Y*w)
        return maximum(B)-minimum(B)
    end
    function rowdata(pt)
        I,E,ratio,err = invariants(pt,C,K,1/Q)
        w,c = [pt.state;zeros(M)],pt.parameter
        steepness = pt.monitors.steepness
        wf,cf = section(fine,w,c,rowf,steepness)
        (steepness,c,I,E,ratio,err,bernoulli(w,c),pt.residual_norm,cf,bernoulli(wf,cf))
    end
    data = sort!(rowdata.([br.points;s]);by=first)
    err = maximum(r->r[6], data)
    coarse,spread = maximum(r->r[7],data),maximum(last,data)
    @assert err < 1e-9 && spread < 1e-8 && spread < coarse
    @assert abs(s.parameter-1.05055848)<1e-7
    @printf("Stokes spread M=48 %.5g and M=96 %.5g, maximum ratio error %.4g\n",coarse,spread,err)
    record("stokes_branch","steepness,c,I,E,dEdI,ratio_error,bernoulli_spread,residual,c_M96,bernoulli_M96",data)
    scalar("stokesMaxRatioErr",sci(err))
    scalar("stokesBernoulliSpreadM48",sci(coarse))
    scalar("stokesBernoulliSpread",sci(spread))
    scalar("stokesBernoulliModes",2M)
    scalar("stokesSpeedAt010",s.parameter,10)
    return s.parameter,s.monitors.steepness
end

function solitary()
    N,L = 96,16.
    x,C,P = cosine(N)
    K = [m==0 ? 1. : (m*π/L)/tanh(m*π/L) for m in 0:N-1]
    prob = babenko(C,P,K)
    F,cd = 1.10,1.274236297977903
    q = sqrt(3*(F^2-1))
    for _ in 1:12
        q -= (tan(q)-q*F^2)/(sec(q)^2-F^2)
    end
    w = P*((F^2-1) .* sech.(0.5q*L .* x).^2)
    for _ in 1:12
        r = evaluate_residual(prob,w,F)
        norm(r,Inf) < 1e-14 && break
        w .-= first(evaluate_jacobian(prob,w,F)) \ r
    end
    @assert norm(evaluate_residual(prob,w,F),Inf) < 1e-13
    prob = add_monitor(prob,:cd2013,(w,F)->F;derivative=(w,F)->(zeros(N),1.),
                       event=:special,levels=cd)
    br = continue_branch(prob,w,F,PALC(step=0.004,max_step=0.005,max_steps=180,
        parameter_bounds=(1.05,1.285),newton_tol=1e-13,detect_folds=false))
    @assert br.status == :boundary && abs(br[end].parameter-1.285)<1e-11
    s = only(special_points(br;kind=:special)).point
    crest = sum(s.state)
    @assert abs(s.parameter-cd)<1e-11
    # The integrated impulse here is I - Γ (Longuet-Higgins, 1974).
    data = sort!([(pt.parameter,sum(pt.state),invariants(pt,C,K,2L/N)...,pt.residual_norm)
                  for pt in [br.points;s]];by=first)
    err = maximum(r->r[6],data)
    @assert err < 1e-9
    record("solitary_euler","F,crest,I_minus_Gamma,E,dEdP,ratio_error,residual",data)
    # Clamond and Dutykh (2013), Table 1. Keep the N=96 continuation
    # and double the cosine resolution at the measured F section only.
    # The comparison holds L_c fixed, so it is not an infinite-box bound.
    ref = 0.6819656673869157
    checks = [(N,L,s.parameter,crest,abs(crest-ref),s.residual_norm)]
    v = s.state
    for n in (2N,4N,8N)
        _,Cn,Pn = cosine(n)
        Kn = [k==0 ? 1. : (k*π/L)/tanh(k*π/L) for k in 0:n-1]
        fine = babenko(Cn,Pn,Kn)
        v = [v;zeros(n-length(v))]
        for _ in 1:10
            r = evaluate_residual(fine,v,cd)
            norm(r,Inf) < 1e-14 && break
            v .-= first(evaluate_jacobian(fine,v,cd)) \ r
        end
        e = norm(evaluate_residual(fine,v,cd),Inf)
        @assert e < 1e-12 && abs(sum(v)-ref)<last(checks)[5]
        push!(checks,(n,L,cd,sum(v),abs(sum(v)-ref),e))
    end
    @assert abs(sum(v)-ref)<1e-8
    @printf("Solitary crest N=96 %.12f and N=768 %.12f, maximum ratio error %.4g\n",
            crest,sum(v),err)
    record("solitary_refinement","N,L_c,F,crest,error,residual",checks)
    scalar("solitaryCrestN96",crest,9)
    scalar("solitaryCrestCD2013",sum(v),10)
    scalar("solitaryCrestModes",8N)
    scalar("solitaryRatioErr",sci(err))
    return s.parameter,crest,sum(v)
end

# Kalisch, Moldabayev and Verdier (2017), equations (2.2)–(2.3), (3.1)–(3.2).
# The midpoint collocation and the endpoint height are distinct. The Hamiltonian
# follows Carter (2024), equations (1)–(5). The vertical shift preserves H.
function whitham()
    N,α = 128,0.75
    _,C,P = cosine(N)
    m = [k==0 ? 1. : sqrt(tanh(k)/k) for k in 0:N-1]
    h = [isodd(k) ? 2. : 0. for k in 0:N-1]
    R(w,c) = (m .- c) .* w .+ α .* (P*(C*w).^2)
    J(w,c) = (Matrix(Diagonal(m .- c) .+ 2α .* (P*((C*w) .* C))),-w)
    prob = ZeroProblem(R;jacobian=J)
    prob = add_monitor(prob,:height,(w,c)->dot(h,w);derivative=(w,c)->(h,0.),
                       event=:boundary,levels=0.72)
    b = 0.015
    v0,v2 = -α/(2*(1-m[2])),α/(2*(m[2]-m[3]))
    guess = [b^2*v0;b;b^2*v2;zeros(N-3)]
    w,c = section(prob,guess,m[2]+α*(2v0+v2)*b^2,Float64.(collect(1:N) .== 2),b)
    br = continue_branch(prob,w,c,PALC(;step=0.0015,max_step=0.002,max_steps=400,
                                direction=-1,newton_tol=2e-13,detect_folds=true))
    @assert br.status == :boundary && abs(br[end].monitors.height-0.72) < 1e-10
    heights = [pt.monitors.height for pt in br]
    @assert issorted(heights)
    # Compute w_H,c_H by differentiating the constrained profile equation.
    # Bracket and refine extrema on the continued branch, even at c_H=0.
    function atheight(H)
        pt = br[argmin(abs.(heights .- H))]
        w,c = section(prob,pt.state,pt.parameter,h,H)
        A,d = J(w,c)
        t = [A d; h' 0.] \ [zeros(N);1.]
        slopes = (t[end],2*(dot(w,@view(t[1:N]))+w[1]*t[1]),t[end]-2α*t[1])
        return (;w,c,slopes)
    end
    function event(j,sgn)
        # The small-amplitude limit and the high-amplitude endpoint have
        # opposite slopes. The first crossing is used if more than one occurs.
        function slope(pt)
            w,v,t = pt.state,pt.tangent_state,pt.tangent_param
            sgn*(t,2*(dot(w,v)+w[1]*v[1]),t-2α*v[1])[j]/dot(h,v)
        end
        i = findfirst(pt -> slope(pt) >= 0,br.points)
        @assert !isnothing(i) && i > 1
        lo,hi = heights[i-1],heights[i]
        for _ in 1:38
            H = (lo+hi)/2
            if sgn*atheight(H).slopes[j] < 0
                lo = H
            else
                hi = H
            end
        end
        z = atheight((lo+hi)/2)
        @assert abs(z.slopes[j]) < 1e-9
        return z
    end
    low,vmax,high = event(1,1),event(2,-1),event(3,-1)
    Hmin,Hv,Ht = map(z->dot(h,z.w),(low,vmax,high))
    ct = high.c-2α*high.w[1]
    @printf("Whitham turns at H=%.9f, %.9f and %.9f\n",Hmin,Hv,Ht)
    @assert abs(first(folds(br)).point.parameter-low.c) < 1e-9
    @assert Hmin < Hv < Ht < 0.72
    @assert norm([Hmin,Hv,Ht]-[0.64968961,0.67136523,0.70264711],Inf) < 2e-7
    @assert abs(low.c-0.76623) < 1e-4 && abs(ct-0.97598) < 2e-4
    _,C2,_ = cosine(N,2N)
    function row(w,c,mark)
        y = C*w
        V2 = dot(w,w)+w[1]^2
        E = 2π/N*(dot(y,C*(m .* w))/2 + sum(y.^3)/4)
        shift = -w[1]
        chat = c+2α*shift
        Bhat = (1-c)*shift-α*shift^2
        ym = y .+ shift
        @assert norm(C*(m .* w) .+ shift .- chat .* ym .+ α .* ym.^2 .- Bhat,Inf)<1e-10
        fine = norm(C2*((m .- c) .* w) .+ α .* (C2*w).^2,Inf)
        (dot(h,w),c,chat,V2,E,mark,norm(R(w,c),Inf),fine,c-2α*sum(w))
    end
    moderate = atheight(0.35)
    data = [row(pt.state,pt.parameter,0) for pt in br]
    for (j,z) in enumerate((low,vmax,high,moderate))
        push!(data,row(z.w,z.c,j))
    end
    record("whitham_branch","H,c,c_tilde,V2,energy,landmark,residual,fine_residual,crest_deficit",
           sort!(data;by=first))
    # The profile interval is centred on the crest. Each wave has B=0.
    grid = range(-1.,1.;length=801)
    Y = [cospi(k*t) for t in grid,k in 0:N-1]
    record("whitham_profiles","x,moderate,c_min,c_tilde_max",
           zip(π .* grid,Y*moderate.w,Y*low.w,Y*high.w))
    scalar("whithamCMin",low.c,8)
    scalar("whithamHMin",Hmin,8)
    scalar("whithamHV2Max",Hv,8)
    scalar("whithamCTildeMax",ct,8)
    scalar("whithamHCTildeMax",Ht,8)
    scalar("whithamRefinedResidual",sci(only(r[8] for r in data if r[6]==3)))
    return low.c,Hmin,vmax.c,Hv,ct,Ht
end

# A simple pitchfork in a coupled system. Solve for both signs of the
# secondary tangent at the computed branch point (Govaerts, 2000, §7.8.4).
function pitchfork()
    f(u,p) = [u[1]*(u[1]^2-p),u[2]-u[1]^2]
    J(u,p) = ([3u[1]^2-p 0.;-2u[1] 1.],[-u[1],0.])
    prob = ZeroProblem(f;jacobian=J)
    primary = continue_branch(prob,[0.,0.],-0.5,
        PALC(step=0.09,max_step=0.09,max_steps=45,parameter_bounds=(-0.6,1.5),
             detect_branch_points=true))
    bp = only(branch_points(primary))
    @assert bp.converged && bp.diagnostics.is_simple_bp && abs(bp.point.parameter)<1e-10
    arms = switch_branch(prob,bp,
        PALC(step=0.035,max_step=0.04,max_steps=100,parameter_bounds=(-0.6,1.5));
        direction=:both,step=0.035)
    @assert arms[1][end].state[1]*arms[2][end].state[1] < 0
    data = [(0,pt.parameter,pt.state[1],pt.residual_norm) for pt in primary]
    push!(data,(2,bp.point.parameter,bp.point.state[1],bp.point.residual_norm))
    for arm in arms
        @assert arm.status === :boundary
        side = Int(sign(arm[1].state[1]))
        for pt in arm
            @assert abs(pt.state[1]^2-pt.parameter) < 1e-9
            push!(data,(side,pt.parameter,pt.state[1],pt.residual_norm))
        end
    end
    record("pitchfork","branch,p,u,residual",data)
end

# Use the two discovery passes of Farrell et al. (2016). Only the primary
# seed is given. The circle and all deflated solutions are measured separately.
function isola()
    f(u,p) = [(u[1]-0.1p)*((u[1]-2)^2+(p-1)^2-0.25)]
    prob = ZeroProblem(f)
    d = deflated_continuation(prob,[[0.]],[0.,0.4,0.8,1.,1.2,1.6];
                              max_discoveries=6,maxiter=60)
    @assert first(d.counts) == 1 && maximum(d.counts) == d.counts[4] == 3
    @assert sort(only.(d.solutions[4])) ≈ [0.1,1.5,2.5]
    seed = maximum(only,d.solutions[4])
    primary = continue_branch(prob,[0.],0.,PALC(step=0.05,max_step=0.05,max_steps=50,
                                               parameter_bounds=(-0.1,2.)))
    marked = add_monitor(prob,:section,(u,p)->p;derivative=(u,p)->([0.],1.),
                         event=:special,levels=1.)
    ring = continue_branch(marked,[seed],d.parameters[4],
                           PALC(step=0.03,max_step=0.03,max_steps=115))
    lo,hi = extrema(s.point.parameter for s in folds(ring))
    @assert abs(lo-0.5)<1e-10 && abs(hi-1.5)<1e-10
    crossings = special_points(ring;kind=:special)
    closure = first(s for s in crossings if s.point.state[1]>2 && s.point.arclength>3)
    @assert abs(closure.point.arclength-π) < 0.002
    @assert abs(only(closure.point.state)-seed) < 1e-10
    # Series 0 and 1 are the two PALC traces, 2 holds deflated roots
    # and 3 marks the two folds located on the loop.
    data = [(0,pt.parameter,only(pt.state),pt.residual_norm) for pt in primary]
    for pt in ring
        pt.arclength < closure.point.arclength || break
        @assert abs((only(pt.state)-2)^2+(pt.parameter-1)^2-0.25) < 1e-10
        push!(data,(1,pt.parameter,only(pt.state),pt.residual_norm))
    end
    push!(data,(1,closure.point.parameter,only(closure.point.state),closure.residual))
    for (p,roots) in zip(d.parameters,d.solutions), u in roots
        @assert norm(f(u,p),Inf) < 1e-10
        push!(data,(2,p,only(u),norm(f(u,p),Inf)))
    end
    for s in folds(ring)
        push!(data,(3,s.point.parameter,only(s.point.state),s.residual))
    end
    record("deflation_isola","branch,p,u,residual",data)
    scalar("isolaDiscoveredMax",maximum(d.counts))
    scalar("isolaPeakParam",hi,4)
    scalar("isolaLeftParam",lo,4)
end

# Compare the same initial guess and fold equations at every precision.
# The residual is measured in the original equations. The exact load is zero.
function precision_row(T,label)
    f(u,p) = [u[1]^2+u[2]^2-p,u[2]-u[1]^2]
    J(u,p) = ([2u[1] 2u[2];-2u[1] one(T)],T[-1,0])
    prob = ZeroProblem(f;jacobian=J)
    tol = 64eps(T)
    sp = locate_fold(prob,T[3//25,7//500],T(3)/200;tol,method=:minimal_bordered)
    pt = sp.point
    e = norm(f(pt.state,pt.parameter),Inf)
    @assert sp.converged && sp.diagnostics.is_quadratic_fold
    @assert pt.parameter isa T && e <= tol && abs(pt.parameter) < tol
    return (label,sci(e),sci(abs(pt.parameter)),sp.diagnostics.iterations)
end

function precisions()
    rows = setprecision(BigFloat,256) do
        [precision_row(T,label) for (T,label) in ((Float32,"Float32"),(Float64,"Float64"),
                                (Double64,"Double64"),(BigFloat,"BigFloat (256 bits)"))]
    end
    table("precision_table",["Arithmetic","Residual","Load error","Iterations"],[0,3,3,0],rows)
end

function main()
    bratu()
    bordered()
    scurve()
    pade_arc()
    pitchfork()
    isola()
    precisions()
    c,H,cv,Hv,ct,Ht = whitham()
    cs,steepness = stokes()
    F,coarse,crest = solitary()
    table("waves_table",["Wave","Section","Speed","Quantity","Value"],[0,0,8,0,8],
          [("Whitham","Minimum speed",c,"Height",H),
           ("Whitham","Maximum V₂",cv,"Height",Hv),
           ("Zero mean","Maximum speed",ct,"Height",Ht),
           ("Stokes","M = 48",cs,"H/L",steepness),
           ("Solitary","N = 96",F,"Crest",coarse),
           ("Solitary","N = 768",F,"Crest",crest)])
    write_results()
    println("Wrote $(length(DATA)) CSV files, numbers.json and notation.json.")
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
