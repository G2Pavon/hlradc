// GLSL twins of constants in src/lib/CascadeLib (cascade/CascadeParams.h, cascade/GpuCascadeTypes.h).
// shared_constants_probe.comp writes them out and a device test compares the raw bits.

#ifndef HLRADC_CASCADE_CONSTANTS_GLSL
#define HLRADC_CASCADE_CONSTANTS_GLSL

// cascade::kInvPi: the Lambertian reflection factor (radiance = albedo / pi * irradiance).
const float INV_PI = 0.318309886183790671537767526745;

// cascade::kNoProbe: an absent probe link.
const uint NO_PROBE = 0xFFFFFFFFu;
// cascade::kFlatWeights: a level-0 probe without shaded weights (the same bits).
const uint FLAT_WEIGHTS = NO_PROBE;

// cascade::kNoHit: GpuTracedSegment::hit_source on a miss.
const uint NO_HIT = 0xFFFFFFFFu;

// baker::kPackedRecordMiss: a miss in a packed (24-bit) record (milestone 19).
const uint PACKED_RECORD_MISS = 0x00FFFFFFu;

// cascade/ShadingRecord.h (milestone 25 C2): a shading record's black code (its miss code is NO_HIT), its fields
// (22-bit luxel index, two 5-bit weights in 31 steps), the luxel limit and 1/31 by its float bits.
const uint SHADING_BLACK = 0xFFFFFFFEu;
const uint SHADING_LUXEL_BITS = 22u;
const uint SHADING_LUXEL_MASK = 0x003FFFFFu;
const uint SHADING_WEIGHT_MASK = 31u;
const uint SHADING_LUXEL_LIMIT = 0x003FFFFEu;
const uint SHADING_STEP_BITS = 0x3D042108u;

// cascade::kProbeChartMask / kProbePatternShift / kProbePatternMask: GpuProbe::chart bitfield.
const uint PROBE_CHART_MASK = 0x00FFFFFFu;
const uint PROBE_PATTERN_SHIFT = 24u;
const uint PROBE_PATTERN_MASK = 0x0Fu;

// cascade::kProbeTracesToInfinity: GpuProbe::chart's flag of a level-0 corner probe tracing to
// infinity (milestone 19 C2); the chart index is the low 24 bits.
const uint PROBE_TRACES_TO_INFINITY = 0x80000000u;

// cascade::kProbeCornerHybrid: GpuProbe::chart's flag of a hybrid corner probe (milestone 21): its links
// are kept, its pattern key is hybrid_corner_key(position, chart).
const uint PROBE_CORNER_HYBRID = 0x40000000u;

// cascade::kBranching: children per bin from one level to the next.
const uint BRANCHING = 4u;

#endif
