using PTX: DeviceOnlyError

@testset "host calls throw instead of reaching the host backend" begin
    # One spelling per emission path; any of them reaching LLVM would abort
    # this worker rather than fail the test.
    @test_throws DeviceOnlyError ptx"add.f32"(1f0, 2f0)               # chain asm
    @test_throws DeviceOnlyError ptx"mov.u32"(ptx"%tid.x")            # NVVM intrinsic
    @test_throws DeviceOnlyError ptx"fence.sc.gpu"()                  # core IR
    @test_throws DeviceOnlyError ptx"tcgen05.fence::before_thread_sync"()  # @asmcall
    @test_throws DeviceOnlyError ptx"ld.global.v4.f32"(
        reinterpret(Core.LLVMPtr{Float32, PTX.AS.Global}, C_NULL))    # core IR load

    err = try
        ptx"add.f32"(1f0, 2f0)
    catch e
        e
    end
    @test err.what == "add.f32 \$0, \$1, \$2;"
    msg = sprint(showerror, err)
    @test occursin("cannot run on the host", msg)
    @test occursin("PTX.on_device() = true", msg)
end

# Probed through a caller: reflection on `on_device` itself resolves the
# top-level method in the native table on Julia 1.10.
_gate_probe() = PTX.on_device()

@testset "the gate resolves to the device body under CUDA.jl" begin
    @test !_gate_probe()
    ci, _ = only(PTX.device_code_typed(_gate_probe, ()))
    @test occursin("return true", string(ci))

    ci, rt = only(PTX.device_code_typed(ptx"add.f32", (Float32, Float32)))
    @test rt === Float32
    @test occursin("add.f32", string(ci))
    @test !occursin("device_only_error", string(ci))

    ci, rt = only(Base.code_typed(ptx"add.f32", (Float32, Float32)))
    # Host inference pins the declared return type (the gate's `::T`
    # annotation on the host arm), so broadcast element-type inference gets
    # Float32 instead of the bare throw's Union{}.
    @test rt === Float32
    # The gate still folds the device arm away: no asm reaches the host IR,
    # and the surviving path is the throwing one.
    @test occursin("device_only_error", string(ci))
    @test !occursin("asm", string(ci))
end

# No PTX wrapper uses this form: (template, constraints, rettype, argtype, args...).
_asmcall_without_side_effects(x) =
    PTX.@asmcall("mov.u32 \$0, \$1;", "=r,r", UInt32, Tuple{UInt32}, x)

@testset "@asmcall pins its declared return type in every argument form" begin
    # LLVM.Interop.@asmcall keeps the return type at a different position in
    # each of its three methods, and defaults it to Nothing when left out.
    rettype = PTX.asmcall_rettype
    @test rettype(("=r,r", false, :UInt32, :(Tuple{UInt32}), :x)) === :UInt32
    @test rettype(("=r,r", :UInt32, :(Tuple{UInt32}), :x)) === :UInt32
    @test rettype((:UInt32, :(Tuple{UInt32}), :x)) === :UInt32
    @test rettype(("~{memory}", true)) === Nothing
    @test rettype(("~{memory}",)) === Nothing
    @test rettype(()) === Nothing

    _, rt = only(Base.code_typed(_asmcall_without_side_effects, (UInt32,)))
    @test rt === UInt32
    @test_throws DeviceOnlyError _asmcall_without_side_effects(UInt32(1))
end

@testset "broadcast of a PTX instruction resolves its element type" begin
    # The host arm's annotation must keep element-type inference alive: with
    # Union{} GPUArrays rejects the broadcast before it ever runs.
    @test_throws DeviceOnlyError ptx"add.f32".(Float32[1], Float32[2])
end
