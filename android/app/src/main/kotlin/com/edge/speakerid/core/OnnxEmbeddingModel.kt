package com.edge.speakerid.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

/**
 * ONNX Runtime wrapper for ecapa_embedding.onnx, free of Android APIs so the
 * exact same code can be exercised on a desktop JVM (onnxruntime desktop jar
 * has the identical Java API) against the golden clips.
 *
 * Contract: input "waveform" float32 [1, N] (16 kHz mono, [-1, 1]) ->
 * output float32 [1, dim] raw embedding.
 */
class OnnxEmbeddingModel(modelPath: String, val embeddingDim: Int, threads: Int = 4) : AutoCloseable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    init {
        // Offline guarantee in code as well as in the manifest.
        try { env.setTelemetry(false) } catch (_: Exception) {}
        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(threads)
        }
        session = env.createSession(modelPath, opts)
        require(INPUT in session.inputNames) { "model has no '$INPUT' input: ${session.inputNames}" }
    }

    fun embed(waveform: FloatArray): FloatArray {
        OnnxTensor.createTensor(env, FloatBuffer.wrap(waveform), longArrayOf(1, waveform.size.toLong())).use { t ->
            session.run(mapOf(INPUT to t)).use { result ->
                @Suppress("UNCHECKED_CAST")
                val out = (result.get(0).value as Array<FloatArray>)[0]
                check(out.size == embeddingDim) { "unexpected embedding size ${out.size} (expected $embeddingDim)" }
                check(out.all { it.isFinite() }) { "model produced non-finite embedding" }
                return out
            }
        }
    }

    override fun close() = session.close()

    companion object {
        const val INPUT = "waveform"
    }
}
