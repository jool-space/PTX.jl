# TEST_TARGET: requires=gpu evidence=runtime runtime=cc>=8.0
using PTX, CUDACore, Test

if Base.find_package("cuTile") !== nothing
    import cuTile as ct
end

if !@isdefined(ct) || !isdefined(ct, :simt) ||
   !all(ct.is_simt_preview_version, (ct.bytecode_version(), ct.tileiras_version(),
                                     CUDACore.compiler_version()))
    @test_skip "cuTile SIMT preview and matching CUDA 13.5 compilers required"
else
    function ptx_tile_kernel(a, b, sum, packed, lt, ge, direct, grouped, f)
        i = ct.bid(1)
        x = ct.load(a; index = i, shape = (256,))
        y = ct.load(b; index = i, shape = (256,))
        p, q = ptx"setp.dual.lt.f32"(x, y)
        ct.store(lt; index = i, tile = p)
        ct.store(ge; index = i, tile = q)
        ct.store(packed; index = i, tile = ptx"cvt.rn.f16x2.f32"(x, y))
        ct.store(sum; index = i, tile = ptx"add.f32".(x, y))
        ct.store(direct; index = i, tile = activation(x))
        ct.store(grouped; index = i, tile = f(x))
        return
    end

    activation(x) = ptx"tanh.approx.f32"(ptx"add.f32"(1f0, x))

    @testset "PTX on cuTile tiles" begin
        x, y = randn(Float32, 1027), randn(Float32, 1027)
        a, b = CuArray(x), CuArray(y)
        sums, direct, grouped = similar(a), similar(a), similar(a)
        packed = similar(a, UInt32)
        lt, ge = similar(a, Bool), similar(a, Bool)
        ct.launch(ptx_tile_kernel, cld(length(x), 256), a, b, sums, packed, lt, ge,
                  direct, grouped, ct.simt(activation; returns = Float32))
        @test Array(sums) == x .+ y
        @test Array(packed) == map((u, v) -> reinterpret(UInt32, (Float16(v), Float16(u))), x, y)
        @test Array(lt) == (x .< y)
        @test Array(ge) == (x .>= y)
        @test Array(direct) == Array(grouped)
        @test maximum(abs.(Array(direct) .- tanh.(1f0 .+ x))) < 5f-4
    end
end
