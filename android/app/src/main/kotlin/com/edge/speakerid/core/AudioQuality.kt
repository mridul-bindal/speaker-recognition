package com.edge.speakerid.core

import kotlin.math.floor
import kotlin.math.log10
import kotlin.math.sqrt

/**
 * Audio quality / speech gate (port of speaker_id/audio.py `check_quality`).
 *
 * Gates are relative to the recording's own noise floor because device gain
 * differs by >20 dB while ECAPA embeddings are gain invariant. Constants must
 * stay identical to speaker_id/config.py; the unit tests compare this port with
 * Python's numbers for the golden clips.
 */
object AudioQuality {
    const val SAMPLE_RATE = 16_000
    const val FRAME = SAMPLE_RATE / 50          // 20 ms
    const val MIN_AUDIO_SEC = 1.0f
    const val RECOMMENDED_MIN_AUDIO_SEC = 2.0f
    const val NO_SIGNAL_DBFS = -70f
    const val SPEECH_MARGIN_DB = 12f
    const val SPEECH_HEADROOM_DB = 6f
    const val MIN_DYNAMIC_RANGE_DB = 10f
    const val DEFAULT_MIN_SPEECH_RATIO = 0.4f
    const val CLIP_LEVEL = 0.99f

    data class Report(
        val durationSec: Float,
        val peak: Float,
        val speechLevelDb: Float,
        val noiseFloorDb: Float,
        val speechRatio: Float,
        val errors: List<String>,
        val warnings: List<String>,
    ) {
        val ok: Boolean get() = errors.isEmpty()
    }

    fun rmsDb(x: FloatArray, from: Int, to: Int): Float {
        var s = 0.0
        for (i in from until to) s += x[i].toDouble() * x[i]
        val rms = sqrt(s / maxOf(1, to - from))
        return (20 * log10(rms + 1e-10)).toFloat()
    }

    /** RMS dBFS of consecutive non-overlapping 20 ms frames. */
    fun frameLevelsDb(x: FloatArray): FloatArray {
        val n = x.size / FRAME
        if (n == 0) return floatArrayOf(rmsDb(x, 0, x.size))
        return FloatArray(n) { rmsDb(x, it * FRAME, (it + 1) * FRAME) }
    }

    /** numpy.percentile with default linear interpolation. */
    fun percentile(values: FloatArray, p: Double): Float {
        require(values.isNotEmpty())
        val s = values.sortedArray()
        val pos = p / 100.0 * (s.size - 1)
        val lo = floor(pos).toInt()
        val hi = minOf(lo + 1, s.size - 1)
        val frac = pos - lo
        return (s[lo] + (s[hi] - s[lo]) * frac).toFloat()
    }

    fun speechRatio(levels: FloatArray, noiseFloor: Float, speechLevel: Float): Float {
        val thr = minOf(noiseFloor + SPEECH_MARGIN_DB, speechLevel - SPEECH_HEADROOM_DB)
        return levels.count { it > thr }.toFloat() / levels.size
    }

    /**
     * @param noiseFloor floor of the whole recording / recent history when checking
     *   a short window (a window of solid speech cannot estimate its own floor).
     */
    fun check(x: FloatArray, noiseFloor: Float? = null, minSpeechRatio: Float = DEFAULT_MIN_SPEECH_RATIO): Report {
        val duration = x.size.toFloat() / SAMPLE_RATE
        var peak = 0f
        var finite = true
        for (v in x) {
            if (!v.isFinite()) finite = false else if (kotlin.math.abs(v) > peak) peak = kotlin.math.abs(v)
        }
        val levels = if (x.isEmpty()) floatArrayOf(-200f) else frameLevelsDb(x)
        val level = percentile(levels, 90.0)
        val floorDb = noiseFloor ?: percentile(levels, 10.0)
        val ratio = speechRatio(levels, floorDb, level)
        val errors = mutableListOf<String>()
        val warnings = mutableListOf<String>()

        if (duration < MIN_AUDIO_SEC) {
            errors += "too short (%.2fs < %.1fs)".format(duration, MIN_AUDIO_SEC)
        } else if (duration < RECOMMENDED_MIN_AUDIO_SEC) {
            warnings += "short audio (%.2fs)".format(duration)
        }
        if (level < NO_SIGNAL_DBFS) {
            errors += "no speech detected (level %.1f dBFS)".format(level)
        } else if (noiseFloor != null && level - floorDb < MIN_DYNAMIC_RANGE_DB) {
            errors += "no speech detected (only %.1f dB above noise floor)".format(level - floorDb)
        } else if (ratio < minSpeechRatio) {
            warnings += "mostly silence (%d%% active)".format((ratio * 100).toInt())
        }
        if (peak >= CLIP_LEVEL) warnings += "possible clipping (peak %.3f)".format(peak)
        if (!finite) errors += "signal contains NaN/Inf"
        return Report(duration, peak, level, floorDb, ratio, errors, warnings)
    }
}
