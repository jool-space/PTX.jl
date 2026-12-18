module cuTileExt

import PTX
import cuTile as ct

# The SIMT preview first appeared on a development branch still versioned 1.2.
@static if isdefined(ct, :simt)

# The scalar result convention only applies to independent value instructions.
# MMA, for example, is pure but needs a warp and a specific fragment layout.
function ct.simt(op::PTX.Operation{O,M}; returns = nothing) where {O,M}
    c = PTX.form_contract(O, M)
    if c === nothing || c.effects !== :pure || c.convergent || !c.returns ||
       c.brackets || PTX.requires_typed_wrapper(O, M)
        throw(ArgumentError("cuTile SIMT requires an independent elementwise PTX instruction, got $op"))
    end
    R = returns === nothing ? PTX.infer_rettype(O, M) : returns
    return invoke(ct.simt, Tuple{Any}, op; returns = R)
end

# Resolve the form and construct the singleton during specialization. The
# registry lookup and cuTile's capture checks are host code.
@generated function simt_function(op::PTX.Operation)
    try
        return QuoteNode(ct.simt(op()))
    catch err
        err isa ArgumentError || rethrow()
        return :(throw(ArgumentError($(err.msg))))
    end
end

# A plain overlay keeps this local to tile inference. CUDA.jl compiles the
# SIMT body with its own method table and sees PTX's original scalar method.
Base.Experimental.@overlay ct.cuTileMethodTable function (op::PTX.Operation)(
        args::Vararg{Any,N}) where {N}
    simt_function(op)(args...)
end

end # SIMT preview

end # module
