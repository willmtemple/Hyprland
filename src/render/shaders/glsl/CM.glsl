#ifndef ALLOW_INCLUDES
#define ALLOW_INCLUDES
#extension GL_ARB_shading_language_include : enable
#endif
#include "cm_helpers.glsl"

uniform vec2  srcTFRange;
uniform vec2  dstTFRange;

uniform float srcRefLuminance;
uniform mat3  convertMatrix;

#if USE_ICC
uniform highp sampler3D iccLut3D;
uniform float           iccLutSize;
#endif

#if USE_SDR_MOD
uniform float sdrSaturation;
uniform float sdrBrightnessMultiplier;
#endif

#if USE_CLIENT_CTM
uniform mat3 clientCTM; // hyprland-ctm-control-v1's matrix, applied in linear light. See F-13.
#endif

#if USE_MIRROR
// [0] the output's reference white in cd/m2, [1] where it lands in the capture range as a
// fraction (the roll-off knee). One pair per output, never per source: that is F-34's fix.
uniform vec2 mirrorAnchor;
uniform float mirrorGamutKnee; // where gamut compression starts for the capture copy; 1.0 disables it
#endif

#if USE_TONEMAP
uniform vec4  eetfParams; // srcBlack, srcPeak, dstBlack, dstPeak - all PQ code values
uniform float maxLuminance;
uniform float dstMaxLuminance;
uniform float dstRefLuminance;
uniform int tonemapMode;
#endif
