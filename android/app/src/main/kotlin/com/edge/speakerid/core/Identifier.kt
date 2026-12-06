package com.edge.speakerid.core

import org.json.JSONObject

const val UNKNOWN_LABEL = "Unknown Speaker"

data class Match(val speakerId: String, val label: String, val display: String, val score: Float)

data class IdResult(
    val label: String,
    val speakerId: String?,
    val display: String,
    val score: Float,
    val margin: Float?,
    val accepted: Boolean,
    val reason: String,
    val ranking: List<Match>,
)

/**
 * Operating point produced by `python -m speaker_id calibrate` (stored in the
 * speaker DB under settings.calibration, and shipped as assets/calibration.json).
 */
data class Calibration(
    val threshold: Float,
    val scoring: String,
    val minMargin: Float,
    val windowSec: Float,
    val minSpeechRatio: Float,
    val calibrated: Boolean,
    val source: String,
) {
    companion object {
        /** Used only if no calibration exists anywhere (SpeechBrain's VoxCeleb default). */
        val UNCALIBRATED = Calibration(0.25f, "centroid", 0f, 3f, AudioQuality.DEFAULT_MIN_SPEECH_RATIO, false, "default")

        fun fromJson(o: JSONObject, source: String) = Calibration(
            threshold = o.getDouble("threshold").toFloat(),
            scoring = o.optString("scoring", "centroid"),
            minMargin = o.optDouble("min_margin", 0.0).toFloat(),
            windowSec = if (o.isNull("segment_sec")) 3f else o.optDouble("segment_sec", 3.0).toFloat(),
            minSpeechRatio = if (o.isNull("min_speech_ratio")) AudioQuality.DEFAULT_MIN_SPEECH_RATIO
            else o.optDouble("min_speech_ratio", AudioQuality.DEFAULT_MIN_SPEECH_RATIO.toDouble()).toFloat(),
            calibrated = true,
            source = source,
        )
    }
}

/** Open-set identification (port of speaker_id/identify.py). */
class Identifier(private val speakers: List<Speaker>, val calibration: Calibration) {
    init {
        require(calibration.scoring == "centroid" || calibration.scoring == "max") {
            "unsupported scoring ${calibration.scoring}"
        }
    }

    fun scores(embedding: FloatArray): FloatArray {
        val q = Vectors.l2Normalize(embedding)
        return FloatArray(speakers.size) { i ->
            val s = speakers[i]
            if (calibration.scoring == "centroid") Vectors.dot(s.centroid, q)
            else s.embeddings.maxOf { Vectors.dot(it, q) }
        }
    }

    fun identify(embedding: FloatArray): IdResult {
        if (speakers.isEmpty()) {
            return IdResult(UNKNOWN_LABEL, null, UNKNOWN_LABEL, Float.NaN, null, false, "no speakers enrolled", emptyList())
        }
        val sc = scores(embedding)
        val ranking = speakers.indices.sortedByDescending { sc[it] }
            .map { Match(speakers[it].id, speakers[it].label, speakers[it].display, sc[it]) }
        val best = ranking[0]
        val margin = if (ranking.size > 1) best.score - ranking[1].score else null
        val reason = when {
            best.score < calibration.threshold -> "best match ${best.label} below threshold"
            margin != null && margin < calibration.minMargin -> "ambiguous: ${best.label} vs ${ranking[1].label}"
            else -> return IdResult(best.label, best.speakerId, best.display, best.score, margin, true, "", ranking)
        }
        return IdResult(UNKNOWN_LABEL, null, UNKNOWN_LABEL, best.score, margin, false, reason, ranking)
    }
}
