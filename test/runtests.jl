# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using Test
using LinearAlgebra
using WaveContinuation

const groups = [
    "bordered",
    "staged_palc",
    "anm",
    "singularities",
    "deflation",
    "waves",
    "precision",
    "audit_regressions",
    "readers",
]

const chosen = isempty(ARGS) ? groups : ARGS
issubset(chosen, groups) || error("Choose among " * join(groups, ", "))

@testset "WaveContinuation" begin
    for group in chosen
        @testset "$group" begin
            include(group * ".jl")
        end
    end
end
