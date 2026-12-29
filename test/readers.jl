# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

module ReaderTests

using Aqua
using Documenter
using ExplicitImports
using Test
using WaterWaveTestSuite
using WaveContinuation

@testset "Aqua and ExplicitImports quality checks" begin
    Aqua.test_all(WaveContinuation; ambiguities = false)
    @test isempty(Test.detect_ambiguities(WaveContinuation))
    @test check_no_implicit_imports(WaveContinuation) === nothing
    @test check_no_stale_explicit_imports(WaveContinuation) === nothing
end

@testset "Every exported symbol has a docstring with an example" begin
    @test :ZeroProblem in names(WaveContinuation)
    @test :continue_branch in names(WaveContinuation)
    help = check_help(WaveContinuation)
    @test isempty(help.data.absent)
    @test passed(help)
end

@testset "Doctests across the entire module pass" begin
    @test mktempdir() do root
        mkdir(joinpath(root, "src"))
        format = Documenter.HTML(edit_link = nothing, disable_git = true)
        Documenter.makedocs(; root, format, sitename = "WaveContinuation",
                            remotes = nothing, doctest = :only,
                            modules = [WaveContinuation])
        true
    end
end

@testset "Compact one-line display of core types" begin
    m = EuclideanMetric()
    @test occursin("EuclideanMetric", string(m))
    p = ZeroProblem((u, p) -> [u[1]^2 - p])
    @test occursin("ZeroProblem", string(p))
    palc = PALC(; step = 0.2, max_steps = 3)
    @test occursin("PALC", string(palc))
    anm = ANM(; order = 8, max_arcs = 2)
    @test occursin("ANM", string(anm))
    br = continue_branch(p, [1.0], 1.0, palc)
    @test occursin("WaveBranch", string(br))
    @test occursin("BranchPoint", string(br[1]))
    op = DeflationOperator([[1.0]])
    @test occursin("DeflationOperator", string(op))
end

@testset "Runnable Julia blocks in repository guides" begin
    root = pkgdir(WaveContinuation)
    for page in ("README.md", "AGENTS.md")
        path = joinpath(root, page)
        isfile(path) || continue
        text = read(path, String)
        blocks = [m[1] for m in eachmatch(r"```julia\n(.*?)```"s, text)
                  if !occursin("Pkg.", m[1])]
        isempty(blocks) && continue
        session = Module()
        for blk in blocks
            include_string(session, blk, page)
        end
        @test true
    end
end

end
