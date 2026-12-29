# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

module ANMTests

using Test
using LinearAlgebra: Diagonal, Tridiagonal, dot, norm
using DoubleFloats: Double64
using WaterWaveBase: PrecisionPolicy, unit_roundoff
using WaterWaveTestSuite: check_taylor, passed
using WaveContinuation

const WC = WaveContinuation

function jet_tests(T)
    x = ContinuationJet(T(1),T(1),6)
    t = ContinuationJet(zero(T),one(T),6)
    δ = 512unit_roundoff(T)
    @test jet_order(x) == 6
    @test iszero(jet_coeff(x,7))
    @test jet_coeff(T(4),0) == 4
    @test iszero(jet_coeff(T(4),5))
    @test iszero(zero(x)) && jet_order(one(x)) == 6
    @test iszero(x - t - 1)
    @test jet_coeff(t*t,2) == 1
    @test iszero(ContinuationJet(T[0,1])^2)
    @test jet_coeff(ContinuationJet(T[0,1])*t,2) == 1
    @test jet_coeff(t^5,5) == 1
    @test (x^-2).coeffs ≈ inv(x*x).coeffs rtol=δ
    @test (x^(T(3)/2)).coeffs ≈ (x * sqrt(x)).coeffs rtol=δ
    @test ((x^(1//3))^3).coeffs ≈ x.coeffs atol=δ
    @test ((x+2)/(x+2)).coeffs == one(x).coeffs
    @test (sqrt(x)^2).coeffs ≈ x.coeffs atol=δ
    @test log(exp(t)).coeffs ≈ t.coeffs atol=δ
    @test (sin(x)^2+cos(x)^2).coeffs ≈ one(x).coeffs atol=δ
    @test (tan(t)*cos(t)).coeffs ≈ sin(t).coeffs atol=δ
    @test (cosh(t)^2-sinh(t)^2).coeffs ≈ one(t).coeffs atol=δ
    @test tanh(x).coeffs ≈ (sinh(x)/cosh(x)).coeffs atol=δ
    @test isfinite(tanh(t+T(500)))
    @test isfinite(tanh(t-T(1000)))
    @test abs(-x).coeffs == x.coeffs
    z = x + im*t
    @test real(z).coeffs == x.coeffs
    @test imag(conj(z)).coeffs == (-t).coeffs
    @test abs2(z).coeffs == (x^2+t^2).coeffs
    @test (abs(z)^2).coeffs ≈ abs2(z).coeffs atol=δ
    @test_throws DomainError abs(t)
    @test_throws DomainError sqrt(t)
    @test_throws DomainError log(t)
    @test_throws DomainError inv(t)
    @test_throws DomainError jet_coeff(x,-1)
    @test_throws ArgumentError ContinuationJet(T[])
    @test_throws ArgumentError ContinuationJet(T(1),-1)
    @test_throws ArgumentError ContinuationJet(T(1),T(2),0)
    @test typeof(2*x) == ContinuationJet{T}
    @test convert(ContinuationJet{T},2).coeffs == T[2]
    @test iszero((T[1 2; 3 4]*[x,t])[2] - 3x - 4t)
    @test sin.([x,t])[1].coeffs == sin(x).coeffs
    @test jet_eval(x^3,T(2)) == 27
    @test jet_deriv(x^3,T(2)) == 27
    @test jet_deriv(ContinuationJet(T[4]),T(2)) == 0
    # Hairer, Nørsett and Wanner (1993), pp. 47–49.
    for f in (exp, sin, cos, log, sqrt, tan, tanh, sinh, cosh)
        y = f(x)
        @test y isa ContinuationJet{T}
        @test isfinite(y)
        @test jet_eval(y,T(1)/100) ≈ f(T(101)/100) rtol=max(δ,T(1)/10^9)
    end
    e = exp(t)
    coeffs = ntuple(k -> T[jet_coeff(e,k-1)], 4)
    @test passed(check_taylor(u -> exp.(u),T[0],T[1],coeffs;
                             steps=T[1,1//2,1//4,1//8],floor=8eps(T)))
end

function fold_tests(T)
    δ = 512eps(T)
    load = ZeroProblem((u,p) -> [exp(u[1])-1-p])
    U = [T[0],T[inv(sqrt(T(2)))],T[7]]
    p = T[0,inv(sqrt(T(2))),11]
    @test only(WC.evaluate_taylor_jet(load,U,p,2)) ≈ T(1)/4 rtol=δ
    @test U[3][1] == 7 && p[3] == 11
    method = ANM(;order=8,pade=false,max_arc_step=T(1)/4,tol=64eps(T))
    arc = WC.compute_anm_arc(load,T[0],T(0),T[0],T(1),method)
    @test arc.u_coeffs[3][1] ≈ -T(1)/8 rtol=δ
    @test arc.p_coeffs[3] ≈ T(1)/8 rtol=δ
    v = inv(48sqrt(T(2)))
    @test arc.u_coeffs[4][1] ≈ v rtol=δ
    @test arc.p_coeffs[4] ≈ -v rtol=δ
    # The non-transverse parameter axis fails at this exact fold.
    # The supplied mixed reference also checks the projection onto t.
    calls = Ref(0)
    jacobians = Ref(0)
    function residual(u,p)
        calls[] += 1
        return [exp(u[1])-1-u[1]+p]
    end
    function jac(u,p)
        jacobians[] += 1
        return reshape([exp(u[1])-1],1,1), T[1]
    end
    fold = ZeroProblem(residual; jacobian=jac)
    for P in (20,25,30)
        calls[] = jacobians[] = 0
        m = ANM(; order=P, max_arcs=1, max_arc_step=T(1)/2, pade=false,
                corrector_polish=false, tol=max(T(64)*eps(T),T(1)/10^8))
        b = continue_branch(fold,T[0],T(0),m;tangent=(T[1],one(T)))
        @test b.status === :max_arcs
        @test b.factorizations == jacobians[] == 1
        @test b.linear_solves == P
        @test b.residual_evals == calls[]
        @test length(b.points) == m.samples_per_arc+2
        a = only(b.arcs)
        @test a isa ANMArc{T}
        @test a.u_coeffs[2] == T[1]
        @test iszero(a.p_coeffs[2])
        for k in 2:P
            @test iszero(only(a.u_coeffs[k+1]))
            @test a.p_coeffs[k+1] ≈ -inv(T(factorial(big(k)))) rtol=δ
        end
        @test a.omitted_residual_norm ≈ inv(T(factorial(big(P+1)))) rtol=δ
        @test a.h_poly_defect ≈ (T(m.tol)/a.omitted_residual_norm)^(one(T)/(P+1)) rtol=δ
        @test all(<=(m.tol), a.sampled_residuals)
        @test eltype(last(b.points).state) == T
        @test last(b.points).parameter isa T
    end
    # With no reference the exact zero column provides the initial border.
    jacobians[] = 0
    b = continue_branch(fold,T[0],T(0),ANM(;order=20,max_arcs=1,direction=-1,
                        corrector_polish=false,max_arc_step=T(1)/2))
    @test b.factorizations == jacobians[] == 1
    @test b.linear_solves == 20
    @test b[1].tangent_state == T[-1]
    @test iszero(b[1].tangent_param)

    # A coupled state with p = x² + x⁴ changes direction in the parameter.
    # The test exercises a true crossing as well as a restart after a fold.
    coupled = ZeroProblem((u,p)->[u[1]^2+u[2]^2-p,u[2]-u[1]^2])
    tol = T === Float32 ? T(1)/10^4 : T(1)/10^8
    curve = continue_branch(coupled,T[1//2,1//4],T(5)/16,ANM(;order=12,tol,
                            max_arcs=6,direction=-1,precision_policy=PrecisionPolicy(;mode=:off)))
    @test length(folds(curve)) == 1
    @test all(lp -> hasproperty(lp.diagnostics, :is_quadratic_fold), folds(curve))
    diag = only(folds(curve)).diagnostics
    @test diag.is_quadratic_fold
    @test diag.curvature == diag.p_second
    @test abs(only(folds(curve)).point.parameter) < tol
    @test all(pt -> pt.parameter isa T && eltype(pt.state) == T && pt.residual_norm <= tol,curve)
    @test curve[end].state[1] < 0 && curve[end].tangent_param > 0
    @test all(j -> curve[1+(j-1)*9].tangent_state ≈ curve.arcs[j].u_coeffs[2],eachindex(curve.arcs))
end

# A general coefficient fixture can use a physical parameter in place
# of the unit tangent coordinate. This permits independent algebra tests.
function fixture(U,P,h; fit=nothing)
    T = eltype(P)
    rational = !isnothing(fit)
    d = rational ? fit.d : T[1]
    prev = rational ? fit.d_prev : T[1]
    return ANMArc(U,P,h,h,length(P)-1,rational ? :pade : :taylor,rational,d,prev,
                  rational ? fit.order : 0, rational ? fit.poles : Complex{T}[],
                  rational ? fit.nearest_pole : T(Inf), rational ? fit.first_real_pole : T(Inf),
                  T(Inf),T(Inf),zero(T),T[],zero(T),false)
end

function rational_tests(T)
    # The four-space construction in the specification, with e₄ the load.
    U = [T[0,0,0],T[1,0,0],T[0,1,0],T[0,2,1],T[0,7,3]]
    P = T[0,0,0,0,5]
    fit = vector_pade(U,P)
    @test fit.valid && fit.order == 4
    @test fit.d == T[1,-3,-1,0]
    @test fit.d_prev == T[1,-2]
    @test fit.first_real_pole ≈ (sqrt(T(13))-3)/2 rtol=128eps(T)
    @test fit.nearest_pole ≈ fit.first_real_pole
    a = fixture(U,P,one(T)/4; fit)
    x = one(T)/5
    d, dd = 1-3x-x^2, -3-2x
    u, p = evaluate_arc(a,x)
    du, dp = evaluate_arc_derivative(a,x)
    @test u ≈ T[x,(x^2-x^3)/d,x^3/d] rtol=128eps(T)
    @test du ≈ T[1,(2x-3x^2-dd*u[2])/d,(3x^2-dd*u[3])/d] rtol=128eps(T)
    @test iszero(p) && iszero(dp)
    mismatch = [U[5];P[5]]
    for j in 1:3
        mismatch .+= fit.d[j+1] .* [U[5-j];P[5-j]]
    end
    @test mismatch == T[0,0,0,5]
    @test_throws DomainError evaluate_arc(a,fit.first_real_pole)
    roots = WC.pade_roots(T[1,-2,2,-4,0])
    @test length(roots) == 3
    @test any(r -> abs(r-one(T)/2) < 128eps(T), roots)
    @test all(r -> abs(evalpoly(r,T[1,-2,2,-4])) < 512eps(T),roots)
    @test eltype(roots) == Complex{T}
    # The nearest conjugate pair is harmless along the positive real axis.
    distinct = vector_pade([T[0,0,0],T[1,0,0],T[0,1,0],T[0,0,1],T[2,-4,1//2]],T[0,0,0,0,1])
    @test distinct.d == T[1,-1//2,4,-2]
    @test distinct.nearest_pole ≈ one(T)/2 rtol=128eps(T)
    @test distinct.first_real_pole ≈ T(2) rtol=128eps(T)
    @test isempty(WC.pade_roots(T[1,0]))
    @test_throws ArgumentError WC.pade_roots(T[0,0])
    @test !vector_pade([T[0],T[1],T[2],T[3]],T[1,0,-1,0];include_param=false).valid
end

function exclusion_tests(T)
    exclude = WC._exclude_polynomial_zeros
    # On [2,4] the polynomial (x-3)²+1 has controls [2,0,2]. A single
    # subdivision proves its strict sign, with either overall orientation.
    for sign in (one(T),-one(T))
        c = sign .* T[10,-6,1,0]
        @test exclude(c,T(2),T(4);max_depth=0) == (T(2),T(4))
        @test isnothing(exclude(c,T(2),T(4);max_depth=1))
    end
    @test isnothing(exclude(T[1,0,1],T(-1),T(1)))
    @test isnothing(exclude(T[-1,0],zero(T),one(T)))
    @test !isnothing(exclude(T[0],zero(T),one(T)))
    @test !isnothing(exclude(T[1,-1],one(T),one(T)))
    @test !isnothing(exclude(T[1,-1],zero(T),one(T)))
    @test first(exclude(T[0,1],zero(T),one(T))) == 0
    # Traverse left first even when both halves contain roots.
    l, r = exclude(T[3,-4,1],zero(T),T(4))
    @test l isa T && r isa T && 0 < l <= 1 && l < r < 2
    d = T[(-1)^j*binomial(8,j) for j in 0:8]
    l, r = exclude(d,zero(T),T(41)/25)
    @test zero(T) < l < one(T) && r >= l
    @test isnothing(exclude(d,zero(T),l/2))
    @test_throws ArgumentError exclude(d,one(T),zero(T))
    @test_throws ArgumentError exclude(d,zero(T),one(T);max_depth=-1)
end

@testset "Taylor arithmetic and local continuation" begin
    setprecision(BigFloat,256) do
        for T in (Float32,Float64,Double64,BigFloat)
            @testset "Arithmetic in $T" begin
                jet_tests(T)
                fold_tests(T)
                rational_tests(T)
                exclusion_tests(T)
            end
        end
    end
end

@testset "Repeated pole in either simultaneous Padé denominator" begin
    # The Taylor vectors from degree two to ten are coordinate vectors.
    # At p=1 the ninth residual equals -1 for every state. Companion
    # eigenvalues can scatter all eight real roots into complex pairs.
    d = [(-1)^j*binomial(8,j) for j in 0:8]
    function repeated(u,p)
        D = (1-p)^8
        return [D*u[k]-p^(k+1)*sum(d[j+1]*p^j for j in 0:9-k) for k in 1:9]
    end
    prob = ZeroProblem(repeated; metric=WeightedMetric([1.;fill(2.0^-140,8)]))
    for (tol,ns) in ((1e-6,0),(1e-4,8))
        method = ANM(;order=11,tol,samples_per_arc=ns,max_arc_step=1.64)
        arc = compute_anm_arc(prob,zeros(9),0.,zeros(9),1.,method)
        @test arc.pade_d == [d;0;0]
        @test 0 < arc.a_end < 1
        @test maximum(arc.sampled_residuals) <= tol
        if arc.use_pade
            @test arc.a_end <= 0.95arc.first_real_pole < 1
            @test isnothing(WC._exclude_polynomial_zeros(arc.pade_d,0.,arc.a_end))
        end
        @test all(range(0.,arc.a_end;length=257)) do a
            u, p = evaluate_arc(arc,a)
            all(isfinite,u) && isfinite(p) && p < 1
        end
    end

    # An independent degree-eleven vector lets the order-twelve fit
    # recover 1+p. Here only the preceding fit has the repeated pole.
    function previous(u,p)
        r = [(1+p)*(u[k]-p^(k+1)) for k in 1:9]
        for k in 2:9
            r[k] += d[11-k]*p^11
        end
        return [r; (1+p)*u[10]-p^11]
    end
    prob = ZeroProblem(previous; metric=WeightedMetric([1.;fill(2.0^-140,9)]))
    arc = compute_anm_arc(prob,zeros(10),0.,zeros(10),1.,
                          ANM(;order=12,tol=1e-6,max_arc_step=1.64))
    @test arc.pade_d == [1;1;zeros(10)]
    @test arc.pade_d_prev == d
    @test arc.use_pade && arc.h_poly_defect < arc.a_end <= 0.95arc.first_real_pole < 1
    @test isnothing(WC._exclude_polynomial_zeros(arc.pade_d_prev,0.,arc.a_end))
    @test maximum(arc.sampled_residuals) <= 1e-6
end

@testset "An unresolved interval shortens the arc or selects Taylor" begin
    # The nonreal pair survives the numerical root filter, but D(1)
    # is too small to certify the denominator in working precision.
    function close_pair(u,p)
        D = (1-p)^2 + (2.0^-43)*p^2
        return [u[1]-p^2, D*u[2]-p^3*(1-2p), D*u[3]-p^4]
    end
    prob = ZeroProblem(close_pair; metric=WeightedMetric([1.,2.0^-140,2.0^-140]))
    build(h) = compute_anm_arc(prob,zeros(3),0.,zeros(3),1.,
                               ANM(;order=5,tol=1e-6,max_arc_step=h))
    clipped = build(1.64)
    @test all(r -> !iszero(imag(r)), clipped.pade_poles)
    @test clipped.use_pade && clipped.a_end < 0.95clipped.first_real_pole < 1
    # At this scale the first unresolved subinterval begins at zero.
    wide = build(2.0^26)
    @test iszero(wide.first_real_pole)
    @test !wide.use_pade && wide.representation === :taylor
    @test 0 < wide.a_end <= wide.h_poly_defect
    @test maximum(wide.sampled_residuals) <= 1e-6
end

@testset "Residual slot, projection and callback" begin
    function series(us,ps)
        ntuple(length(ps)) do i
            [sum(us[j][1]*us[i-j+1][1] for j in 1:i)-ps[i]]
        end
    end
    scalar = ZeroProblem((u,p)->[u[1]^2-p];taylor=series)
    @test WC.evaluate_taylor_jet(scalar,[[1.0],[3.0],[100.0]],[1.0,6.0,100.0],2) == [9.0]
    # A custom coefficient callback also supplies the first derivative.
    ordinary(u,p::Float64) = [u[1]^2-p]
    custom = ZeroProblem(ordinary;taylor=series)
    custom_arc = compute_anm_arc(custom,[0.0],0.0,[1.0],0.0,ANM(;order=5))
    @test custom_arc.p_coeffs == [0.,0.,1.,0.,0.,0.]
    staged = add_monitor(scalar,:sum,(u,p)->u[1]^3+p;active=false,target=2.0)
    @test WC.evaluate_taylor_jet(staged,[[1.0],[3.0]],[1.0,6.0],2) == [9.0,27.0]
    @test_throws DimensionMismatch WC.evaluate_taylor_jet(scalar,[[1.0]],[1.0],2)
    @test_throws ArgumentError continue_branch(staged,[1.0],1.,ANM())
    W = WeightedMetric([2.0];param_weight=3.0)
    prob = ZeroProblem((u,p)->[exp(u[1])-1-p];metric=W)
    m = ANM(order=9,disp_tol=1e-8,pade=false,max_arc_step=0.2)
    a = WC.compute_anm_arc(prob,[0.0],0.0,[1.0],0.0,m)
    U, P = a.u_coeffs, a.p_coeffs
    @test metric_norm(W,U[2],P[2]) ≈ 1
    @test all(i -> abs(metric_dot(W,U[2],P[2],U[i],P[i])) < 1e-14,3:length(P))
    @test a.h_poly_disp ≈ (1e-8*norm(U[2])/norm(U[end]))^(1/8)
    @test a.a_end <= min(a.h_poly_disp,m.max_arc_step)
    @test a.endpoint_residual <= m.tol
    poly = ZeroProblem((u,p)->[u[1]^2+p-1])
    a = WC.compute_anm_arc(poly,[0.0],1.0,[1.0],0.0,ANM())
    @test a.representation === :taylor && !a.use_pade
    @test isinf(a.h_poly_defect)
    @test evaluate_arc(a,0.5) == (u=[0.5],p=0.75)
    @test evaluate_arc_derivative(a,0.5) == (du=[1.0],dp=-1.0)
    @test_throws ArgumentError ANM(order=2)
    @test_throws ArgumentError ANM(tol=0)
    @test_throws ArgumentError ANM(direction=0)
    @test_throws ArgumentError ANM(disp_tol=NaN)
    @test_throws ArgumentError ANM(max_arc_step=1e-12)
    @test_throws ArgumentError ANM(parameter_bounds=(1.,0.))
    @test_throws ArgumentError ANM(samples_per_arc=-1)
    # The nominal first omitted coefficient is zero by symmetry. The
    # true residual at the proposed endpoint still requires shortening.
    odd = ZeroProblem((u,p)->[u[1]-sin(p)])
    br = continue_branch(odd,[0.0],0.0,ANM(; order=5,tol=1e-8,pade=false,
                        max_arcs=1,corrector_polish=false))
    arc = only(br.arcs)
    @test iszero(arc.omitted_residual_norm)
    @test arc.a_end < arc.a_max && maximum(arc.sampled_residuals) <= 1e-8
    @test br.factorizations == 1 && br.linear_solves == 5
    short = continue_branch(odd,[0.0],0.0,ANM(;order=5,tol=1e-8,pade=false,
                            min_arc_step=0.99,max_arc_step=1.,max_arcs=1))
    @test short.status === :min_arc_step
    @test isempty(short.arcs) && length(short.points) == 1
    @test short.factorizations == 1 && short.linear_solves == 5
    iterative = continue_branch(ZeroProblem((u,p)->[u[1]-p]),[0.0],0.,
        ANM(;max_arcs=1,order=4,pade=false,linear_solver=KrylovBordered(restart=2)))
    @test iterative.status === :max_arcs
    @test iterative.factorizations == 0 && iterative.linear_solves == 4
end

@testset "Static response and branch-point classification" begin
    # Vannucci et al. (1998), equations (26)–(31), in the state coordinate.
    a = fixture([[1.0],[1.0],[0.0],[0.0],[0.0]],[1.0,2.0,1.0,0.0,0.0],0.5)
    prob = ZeroProblem((u,p)->[u[1]^2-p])
    r = anm_bifurcation_indicator(prob,a,[1.0])
    @test r.mu_coeffs == [1.,1.,0.,0.,0.]
    @test r.V_coeffs == [[0.5],[0.0],[0.0],[0.0],[0.0]]
    @test isempty(r.zeros_in_arc)
    @test_throws ArgumentError anm_bifurcation_indicator(prob,a,[0.0])
    # The default force projection and the initial response projection
    # differ even on a diagonal Jacobian with a straight parameter ray.
    diagonal = ZeroProblem((u,p)->[(1+p)*u[1],2u[2]];
        jacobian=(u,p)->([1+p 0.;0. 2.],[u[1],0.]))
    ray = compute_anm_arc(diagonal,zeros(2),0.,zeros(2),1.,ANM(order=6,pade=false))
    force = anm_bifurcation_indicator(diagonal,ray,ones(2))
    response = anm_bifurcation_indicator(diagonal,ray,ones(2);probe_norm=[1.,0.5])
    @test force.mu_coeffs[2] ≈ 2/3
    @test response.mu_coeffs[2] ≈ 4/5
    ex = fixture([[0.0],[1.0],[0.0],[0.0]],[1.,1.,1/2,1/6],0.5)
    ep = ZeroProblem((u,p)->[exp(u[1])-p])
    @test anm_bifurcation_indicator(ep,ex,[1.0]).mu_coeffs ≈ ex.p_coeffs
    for fn in ((u,p)->[u[1]*(p-u[1])],(u,p)->[u[1]*(p-u[1]^2)])
        crossing = ZeroProblem(fn)
        b = continue_branch(crossing,[0.0],-0.7,ANM(max_arcs=2,detect_branch_points=true))
        @test isempty(folds(b))
        bp = only(branch_points(b))
        @test bp.converged && bp.diagnostics.is_simple_bp
        @test abs(bp.point.parameter) < 1e-13
        @test length(branch_directions(bp).all) == 2
        @test only(anm_bifurcation_indicator(crossing,b.arcs[1],[1.0]).zeros_in_arc) ≈ 0.7
    end
end

@testset "Boundary, terminal and special monitors" begin
    prob = ZeroProblem((u,p)->[u[1]-p])
    prob = add_monitor(prob,:energy,(u,p)->u[1]^2;event=:special,levels=[0.04,0.09])
    prob = add_monitor(prob,:stop,(u,p)->u[1];event=:boundary,levels=0.55)
    b = continue_branch(prob,[0.0],0.,ANM(;max_arcs=3,parameter_bounds=(-1.,0.5)))
    @test b.status === :boundary
    @test b[end].parameter ≈ 0.5
    @test b[end].valid
    @test [s.kind for s in b.specials] == [:special,:special,:boundary]
    @test [s.point.parameter for s in b.specials] ≈ [0.2,0.3,0.5]
    @test evaluate_arc(b.arcs[end],b.arcs[end].a_end).p == b[end].parameter
    term = add_monitor(prob,:limit,(u,p)->u[1];event=:terminal,levels=0.11)
    bt = continue_branch(term,[0.0],0.,ANM(;max_arcs=3))
    @test bt.status === :terminal && !bt[end].valid
    @test bt[end].parameter > 0.11
    @test only(bt.specials).label === :limit
    bp = continue_branch(prob,[0.02],0.,ANM(;max_arcs=1,polish_seed=true))
    @test bp[1].newton_iters == 1 && bp[1].state == [0.0]
    @test bp.factorizations == 2
end

@testset "Both turning points, a closed curve and work per unit length" begin
    prob = ZeroProblem((u,p)->[u[1]^3-u[1]+p];
        monitors=[MonitorFunction(:endstate,(u,p)->u[1];event=:boundary,levels=0.9)])
    a = continue_branch(prob,[-1.0],0.,ANM(order=25,max_arcs=30,tol=1e-8,direction=-1,
                                          corrector_polish=false))
    @test a.status === :boundary
    @test length(folds(a)) == 2
    @test all(lp -> lp.diagnostics.is_quadratic_fold, folds(a))
    for (s,sgn) in zip(folds(a),(-1,1))
        @test only(s.point.state) ≈ sgn/sqrt(3) atol=1e-7
        @test s.point.parameter ≈ sgn*2/(3sqrt(3)) atol=2e-8
        @test abs(s.point.tangent_param) < 1e-12
    end
    @test a.factorizations == length(a.arcs) <= 18
    @test a.linear_solves == 25length(a.arcs)
    # A resolved sign change can have curvature below the diagnostic threshold.
    shallow = ZeroProblem((u,p)->[1e-10*u[1]^2-p])
    flat = continue_branch(shallow,[-0.5],2.5e-11,
        ANM(order=5,max_arcs=1,max_arc_step=1.,pade=false,corrector_polish=false);
        tangent=([1.],0.))
    @test !only(folds(flat)).diagnostics.is_quadratic_fold
    palc = continue_branch(prob,[-1.0],0.,PALC(max_steps=120,direction=-1,step=0.05,
                                              max_step=0.05,detect_folds=false,newton_tol=1e-8))
    @test palc.status === :boundary
    @test a[end].state ≈ palc[end].state atol=2e-8
    @test a.metadata.arclength ≈ palc.metadata.arclength rtol=0.01
    @test 3a.factorizations/a.metadata.arclength < palc.factorizations/palc.metadata.arclength
    isola = ZeroProblem((u,p)->[(u[1]-2)^2+(p-1)^2-1];
        monitors=[MonitorFunction(:section,(u,p)->p;event=:special,levels=[1.0])])
    loop = continue_branch(isola,[3.0],1.,ANM(order=20,tol=1e-8,max_arcs=21,max_arc_step=0.5))
    section = special_points(loop;kind=:special)
    @test length(section) >= 2
    @test only(section[1].point.state) ≈ 1.0 atol=2e-8
    @test only(section[2].point.state) ≈ 3.0 atol=2e-8
    @test section[2].point.tangent_param > 0
    @test section[2].point.arclength ≈ 2π rtol=1e-3
    @test [s.point.parameter for s in folds(loop)[1:2]] ≈ [2.,0.] atol=2e-8
end

# Bratu finite differences on the unit interval. The fold targets below
# come from independent 256-bit shooting of the discrete half-profile.
function bratu(N)
    n = N-1
    L = Matrix(Tridiagonal(fill(1.0,n-1),fill(-2.0,n),fill(1.0,n-1))) .* N^2
    F(u,p) = L*u .+ p .* exp.(u)
    J(u,p) = (L + Diagonal(p .* exp.(u)),exp.(u))
    mon = MonitorFunction(:centre,(u,p)->u[N÷2]; event=:boundary, levels=[1.3])
    prob = ZeroProblem(F; jacobian=J,metric=EuclideanMetric(state_weight=1/N), monitors=[mon])
    return continue_branch(prob,zeros(n),0.0,ANM(;order=20,tol=1e-9,max_arcs=30,polish_tol=1e-11))
end
# Kalisch, Moldabayev and Verdier (2017), pp. 4–7, equations (2.2)–(3.2).
# The integration constant vanishes. The first cosine coefficient fixes
# the seed and the terminal section, independently of the arc algorithm.
function whitham(N)
    x = [(2j-1)/(2N) for j in 1:N]
    Q = [sqrt((k == 0 ? 1 : 2)/N)*cospi(k*t) for t in x, k in 0:N-1]
    m = [k == 0 ? 1.0 : sqrt(tanh(k)/k) for k in 0:N-1]
    L = Q*Diagonal(m)*Q'
    F(v,c) = L*v .- c .* v .+ (3/4) .* v.^2
    J(v,c) = (L + Diagonal((3/2) .* v .- c),-v)
    h = 2cospi.(x)/N
    b = 0.05
    a0, a2 = -3/(8*(1-m[2])), 3/(8*(m[2]-m[3]))
    v = b*cospi.(x) .+ b^2 .* (a0 .+ a2 .* cospi.(2x))
    c = m[2]+(3/4)*(2a0+a2)*b^2
    for _ in 1:6
        A, B = J(v,c)
        y = [A B; h' 0.0] \ [F(v,c); dot(h,v)-b]
        v .-= y[1:N]
        c -= y[end]
    end
    mon = MonitorFunction(:first_cosine,(v,c)->dot(h,v); event=:boundary,levels=[0.15])
    prob = ZeroProblem(F; jacobian=J,metric=EuclideanMetric(state_weight=1/N),monitors=[mon])
    return continue_branch(prob,v,c,ANM(;order=18,tol=1e-10,max_arcs=16,direction=-1))
end

@testset "Bratu and nonlocal Whitham profiles" begin
    for (N,λ,centre) in ((16,3.506681116784880,1.185536815797502),
                         (32,3.512044932444149,1.186516441395740),
                         (64,3.513384373232522,1.186760775494542))
        b = bratu(N)
        @test b.status === :boundary
        f = only(folds(b))
        @test f.point.parameter ≈ λ atol=1e-9
        @test f.point.state[N÷2] ≈ centre atol=1e-9
        @test f.point.residual_norm <= b.method.tol
        @test b[end].tangent_param < 0
    end
    for N in (32,64)
        b = whitham(N)
        @test b.status === :boundary
        @test b[end].parameter ≈ 0.811092905471975 atol=2e-9
        @test b[end].monitors.first_cosine ≈ 0.15 atol=1e-12
        @test maximum(p.residual_norm for p in b) <= b.method.tol
        @test all(a -> maximum(a.sampled_residuals) <= b.method.tol, b.arcs)
        @test any(a -> a.use_pade, b.arcs)
        for arc in b.arcs
            arc.use_pade || continue
            @test arc.a_end < arc.first_real_pole
            @test all(r -> real(r) <= 0 || abs(imag(r)) > 8sqrt(eps())*max(1,abs(r)) ||
                           arc.a_end < real(r), pade_roots(arc.pade_d_prev))
        end
    end
end

end # module ANMTests
