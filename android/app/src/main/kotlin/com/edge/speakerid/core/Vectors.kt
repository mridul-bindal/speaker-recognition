package com.edge.speakerid.core

import kotlin.math.sqrt

/** Vector maths for embeddings (port of speaker_id/profiles.py). */
object Vectors {
    fun norm(v: FloatArray): Float {
        var s = 0.0
        for (x in v) s += x.toDouble() * x
        return sqrt(s).toFloat()
    }

    fun l2Normalize(v: FloatArray): FloatArray {
        val n = maxOf(norm(v), 1e-12f)
        return FloatArray(v.size) { v[it] / n }
    }

    fun dot(a: FloatArray, b: FloatArray): Float {
        require(a.size == b.size) { "dimension mismatch: ${a.size} vs ${b.size}" }
        var s = 0.0
        for (i in a.indices) s += a[i].toDouble() * b[i]
        return s.toFloat()
    }

    fun cosine(a: FloatArray, b: FloatArray): Float = dot(l2Normalize(a), l2Normalize(b))

    /** Re-normalised mean of L2-normalised embeddings (raw ECAPA norms vary per utterance). */
    fun centroid(embeddings: List<FloatArray>): FloatArray {
        require(embeddings.isNotEmpty()) { "cannot build a profile from zero embeddings" }
        val dim = embeddings[0].size
        val sum = DoubleArray(dim)
        for (e in embeddings) {
            require(e.size == dim) { "inconsistent embedding dimensions" }
            val n = l2Normalize(e)
            for (i in 0 until dim) sum[i] += n[i].toDouble()
        }
        return l2Normalize(FloatArray(dim) { (sum[it] / embeddings.size).toFloat() })
    }

    /** Mean pairwise cosine of a speaker's samples (enrollment consistency), or null if < 2. */
    fun meanPairwise(embeddings: List<FloatArray>): Float? {
        if (embeddings.size < 2) return null
        val n = embeddings.map { l2Normalize(it) }
        var s = 0.0
        var c = 0
        for (i in n.indices) for (j in i + 1 until n.size) { s += dot(n[i], n[j]); c++ }
        return (s / c).toFloat()
    }
}
