// ============================================================================
// AcoustiDrain AI — Distilled TinyML Edge Classifier (Auto-Generated)
// Generated: 2026-12-24T21:27:50
// Target Hardware: ESP32 / STM32 / Arduino + INMP441 I2S MEMS Microphone
// Distilled Accuracy on 16 Lightweight Hydro-Acoustic Features: 100.0%
// Classes: 0 = LANCAR, 1 = TERSUMBAT_SEBAGIAN, 2 = TERSUMBAT_BERAT
// ============================================================================
#pragma once
#include <stdint.h>

enum CulvertState : uint8_t {
  STATE_LANCAR = 0,
  STATE_TERSUMBAT_SEBAGIAN = 1,
  STATE_TERSUMBAT_BERAT = 2
};

static const int ACOUSTIDRAIN_NUM_FEATURES = 16;
// Expected feature array order:
//   f[ 0] = lf_hf_ratio
//   f[ 1] = mid_high_ratio
//   f[ 2] = low_mid_ratio
//   f[ 3] = spectral_centroid_mean
//   f[ 4] = spectral_rolloff_85
//   f[ 5] = spectral_flatness_mean
//   f[ 6] = spectral_entropy_mean
//   f[ 7] = spectral_flux_mean
//   f[ 8] = rms_cv
//   f[ 9] = crest_factor
//   f[10] = zcr_mean
//   f[11] = mod_gulp_slow
//   f[12] = mod_gurgle_mid
//   f[13] = mod_eddy_pulse
//   f[14] = gurgle_periodicity
//   f[15] = intermittency_index

inline CulvertState acoustidrain_predict_edge(const float* f) {
  if (f[0] <= -14.184080f) { // lf_hf_ratio
    return STATE_LANCAR;
  } else {
    if (f[3] <= 397.858058f) { // spectral_centroid_mean
      return STATE_TERSUMBAT_BERAT;
    } else {
      if (f[11] <= 0.032178f) { // mod_gulp_slow
        if (f[15] <= 0.033333f) { // intermittency_index
          return STATE_TERSUMBAT_SEBAGIAN;
        } else {
          if (f[0] <= 0.241272f) { // lf_hf_ratio
            return STATE_TERSUMBAT_SEBAGIAN;
          } else {
            return STATE_TERSUMBAT_SEBAGIAN;
          }
        }
      } else {
        if (f[11] <= 0.131753f) { // mod_gulp_slow
          if (f[0] <= 0.686197f) { // lf_hf_ratio
            return STATE_TERSUMBAT_SEBAGIAN;
          } else {
            return STATE_TERSUMBAT_SEBAGIAN;
          }
        } else {
          if (f[0] <= -1.369527f) { // lf_hf_ratio
            return STATE_LANCAR;
          } else {
            return STATE_TERSUMBAT_BERAT;
          }
        }
      }
    }
  }
}
