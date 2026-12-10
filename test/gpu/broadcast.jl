# TEST_TARGET: requires=gpu evidence=runtime runtime=cc>=7.0
#
# A `ptx"..."` instruction as a broadcast function over CuArrays, as the
# README shows. GPUArrays infers the broadcast's element type on the host,
# where the device gate leaves only its throwing arm (pinned to the
# instruction's declared type), and then compiles the kernel for the device,
# where only the asm arm survives. Every shape below needs both halves.

const BC_N = 1000
const BC_A = Float32[i / 8 for i in 1:BC_N]
const BC_B = Float32[(BC_N - i) / 16 for i in 1:BC_N]

@testset "ptx\"add.f32\".(a, b) allocates a Float32 result" begin
    c = ptx"add.f32".(CuArray(BC_A), CuArray(BC_B))
    @test c isa CuArray{Float32, 1}
    @test Array(c) == BC_A .+ BC_B
end

@testset "a scalar argument broadcasts against an array" begin
    c = ptx"add.f32".(CuArray(BC_A), 0.5f0)
    @test c isa CuArray{Float32, 1}
    @test Array(c) == BC_A .+ 0.5f0
end

@testset "fuses with Julia operations into one kernel" begin
    c = ptx"add.f32".(CuArray(BC_A), CuArray(BC_B)) .* 2f0
    @test c isa CuArray{Float32, 1}
    @test Array(c) == (BC_A .+ BC_B) .* 2f0
end

@testset "in place into an existing array" begin
    c = CUDACore.zeros(Float32, BC_N)
    c .= ptx"add.f32".(CuArray(BC_A), CuArray(BC_B))
    @test Array(c) == BC_A .+ BC_B
end

@testset "broadcasts across dimensions" begin
    rows = Float32[1, 2, 3, 4]
    cols = Float32[10 20 30]
    c = ptx"add.f32".(CuArray(rows), CuArray(cols))
    @test c isa CuArray{Float32, 2}
    @test Array(c) == rows .+ cols
end
