include "Common.td"

// The result holds the scalar and the rest of the destination, both unchanged.
def : MemoryIdentityOp<"tensor", "InsertOp", [], [0, 1]>;
