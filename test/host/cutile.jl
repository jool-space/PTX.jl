# Run in an environment containing PTX and the SIMT preview of cuTile.
# No toolkit or device is needed for cuTile's Julia inference.
using PTX, Test

if Base.find_package("cuTile") !== nothing
    import cuTile as ct
end

if !@isdefined(ct) || !isdefined(ct, :simt)
    @test_skip "cuTile with SIMT support required"
else
    @testset "cuTile SIMT result types and eligibility" begin
        @test Base.get_extension(PTX, :cuTileExt) !== nothing
        @test ct.simt(ptx"add.f32") === ct.simt(ptx"add.f32"; returns = Float32)
        @test ct.simt(ptx"cvt.rn.f16x2.f32") isa ct.SIMTFunction{<:Any, UInt32}
        @test ct.simt(ptx"mul.wide.u32") isa ct.SIMTFunction{<:Any, UInt64}
        @test ct.simt(ptx"setp.dual.lt.f32") isa ct.SIMTFunction{<:Any, Tuple{Bool, Bool}}
        for op in (ptx"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
                   ptx"shfl.sync.idx.b32", ptx"bar.sync", ptx"ld.global.f32",
                   ptx"st.global.f32", ptx"add.cc.u32", ptx"unregistered.f32")
            @test_throws "independent elementwise" ct.simt(op)
        end
        @test_throws ArgumentError ct.simt(ptx"setp.typo.f32")
        @test_throws ArgumentError ct.simt(ptx"mov.b128")
    end

    @testset "only tile inference redirects PTX calls" begin
        T = ct.Tile{Float32, Tuple{128}}
        B = ct.Tile{Bool, Tuple{128}}
        result(f, tt) = last(only(ct.code_typed(f, tt)))
        add(x, y) = ptx"add.f32"(x, y)
        @test result(add, Tuple{T, T}) === T
        @test result(add, Tuple{Float32, T}) === T
        @test result(add, Tuple{Float32, Float32}) === Float32
        @test result((x, y) -> ptx"setp.dual.lt.f32"(x, y), Tuple{T, T}) === Tuple{B, B}
        @test result(x -> ptx"ld.global.f32"(x), Tuple{T}) === Union{}
        @test result(() -> ptx"mov.u32"(ptx"%tid.x"), Tuple{}) === Union{}
        @test_throws PTX.DeviceOnlyError add(1f0, 2f0)
        ir, rt = only(PTX.device_code_typed(add, (Float32, Float32)))
        @test rt === Float32
        @test occursin("add.f32", string(ir))
    end
end
