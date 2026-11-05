using LinearAlgebra, NonlinearSolveBase, SciMLBase, Test

@testset "PolyAlgorithm residual selection" begin
    root = NonlinearProblem((u, p) -> u, zeros(2))
    least_squares = NonlinearLeastSquaresProblem((u, p) -> u, zeros(2))

    @testset "Norm choice" begin
        for candidates in (([3.0, 0.0], [2.5, 2.5]), [[3.0, 0.0], [2.5, 2.5]])
            @test NonlinearSolveBase.findmin_resids(root, candidates) == (2.5, 2)
            @test NonlinearSolveBase.findmin_resids(least_squares, candidates) == (3.0, 1)
        end
    end

    cases = (
        (([1.0],), (1.0, 1)),
        ((nothing, [2.0]), (2.0, 2)),
        (([2.0], nothing, [1.0]), (1.0, 3)),
        (([1.0], nothing, [2.0], nothing), (1.0, 1)),
        (([1.0], [-1.0]), (1.0, 1)),
        ((nothing, [2.0], nothing, [-2.0]), (2.0, 2)),
        (([NaN], [0.0]), (NaN, 1)),
        (([Inf], [NaN], nothing), (Inf, 1)),
        (([Inf], [Inf]), (Inf, 1)),
        (([2.0], [NaN], [1.0]), (1.0, 3)),
        (([1.0], [NaN]), (1.0, 1)),
        ((Float32[2], [1.0]), (1.0, 2)),
        ((Float32[1], [2.0]), (1.0f0, 1)),
        ((Float32[NaN], [0.0]), (NaN32, 1)),
        ((nothing, nothing, Float32[2]), (2.0f0, 3)),
        ((Float32[], [1.0]), (0.0f0, 1)),
    )
    @testset "Skipped candidates, ties, non-finite values and result types" begin
        for prob in (root, least_squares), (candidates, expected) in cases
            for container in (candidates, collect(candidates), Any[candidates...])
                actual = NonlinearSolveBase.findmin_resids(prob, container)
                @test isequal(actual, expected)
                @test typeof(actual) === typeof(expected)
            end
        end
    end
end
