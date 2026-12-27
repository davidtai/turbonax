//! The Metal text a consumer's own int8 kernels include: the tensor ops' header and the reference HINT8 row quantizer.

/// The tensor ops' header (Metal Performance Primitives) and the held-element rule (groups/common/mpp.metal).
pub const HEADER = @embedFile("mpp_metal");

/// The reference HINT8 row quantizer (`I8-H256-RF`): the functions every int8-row kernel of a consumer includes
/// (`rq.metal`). `quantizeI8` and `quantizeActSmallM` give the same bits (`suite.rqReferenceCorrectness`).
pub const RQ_HEADER = @embedFile("rq.metal");
