include "Common.td"

def : MemoryIdentityOp<"memref", "StoreOp", [1], [0]>;
def : ReadOnlyIdentityOp<"memref", "LoadOp", [0]>;
def : MemoryViewIdentityOp<"memref", "CastOp", [0]>;
def : MemoryViewIdentityOp<"memref", "CollapseShapeOp", [0]>;
def : MemoryViewIdentityOp<"memref", "ExpandShapeOp", [0]>;
def : MemoryViewIdentityOp<"memref", "ReinterpretCastOp", [0]>;
def : MemoryViewIdentityOp<"memref", "ReshapeOp", [0]>;
def : MemoryViewIdentityOp<"memref", "TransposeOp", [0]>;
def : MemoryViewIdentityOp<"memref", "ViewOp", [0]>;
def : MemoryViewIdentityOp<"memref", "SubViewOp", [0]>;
def : MemoryViewIdentityOp<"memref", "MemorySpaceCastOp", [0]>;

def : InactiveOp<"memref", "DimOp">;
def : AllocationOp<"memref", "AllocOp">;
def : AllocationOp<"memref", "AllocaOp">;

def : SingleRegionControlFlowOp<"memref", "AllocaScopeOp">;

def : RegionTerminatorOp<"memref", "AllocaScopeReturnOp">;
