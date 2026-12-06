package com.edge.speakerid

import android.content.Context
import android.util.Log
import com.edge.speakerid.core.ModelInfo
import com.edge.speakerid.core.OnnxEmbeddingModel
import org.json.JSONObject
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * On-device ECAPA-TDNN embedder (ONNX Runtime, CPU, fully offline).
 *
 * The model graph already contains the fbank front-end, so the only input is a
 * 16 kHz mono float waveform in [-1, 1]. The I/O contract is read from the
 * bundled ecapa_embedding.json written by export/export_onnx.py.
 */
class Embedder(context: Context) : AutoCloseable {
    val modelInfo: ModelInfo
    val sampleRate: Int
    val minSamples: Int
    private val model: OnnxEmbeddingModel

    init {
        val meta = JSONObject(context.assets.open(META_ASSET).bufferedReader().use { it.readText() })
        val input = meta.getJSONObject("input")
        val dim = meta.getJSONObject("output").getJSONArray("shape").getInt(1)
        sampleRate = input.getInt("sample_rate")
        minSamples = input.getInt("min_samples")
        modelInfo = ModelInfo(meta.getString("model"), dim, sampleRate, meta.getString("checkpoint_sha256"))

        // ORT needs a file path (or a byte array, which would duplicate 80 MB on the heap),
        // so copy the asset to private storage once per model version.
        val modelFile = File(context.filesDir, MODEL_ASSET)
        val marker = File(context.filesDir, "$MODEL_ASSET.sha256")
        val sha = meta.getString("onnx_sha256")
        if (!modelFile.isFile || !marker.isFile || marker.readText() != sha) {
            Log.i(TAG, "Installing model ($sha)")
            val tmp = File(context.filesDir, "$MODEL_ASSET.tmp")
            context.assets.open(MODEL_ASSET).use { input -> tmp.outputStream().use { input.copyTo(it, 1 shl 20) } }
            Files.move(tmp.toPath(), modelFile.toPath(), StandardCopyOption.REPLACE_EXISTING)
            marker.writeText(sha)
        }

        val threads = Runtime.getRuntime().availableProcessors().coerceIn(1, 4)
        model = OnnxEmbeddingModel(modelFile.absolutePath, dim, threads)
        Log.i(TAG, "Model ready: dim=$dim sr=$sampleRate threads=$threads")
    }

    /** Raw (un-normalised) embedding of a mono 16 kHz waveform. */
    fun embed(waveform: FloatArray): FloatArray {
        require(waveform.size >= minSamples) { "audio too short: ${waveform.size} < $minSamples samples" }
        return model.embed(waveform)
    }

    override fun close() = model.close()

    companion object {
        const val MODEL_ASSET = "ecapa_embedding.onnx"
        const val META_ASSET = "ecapa_embedding.json"
        private const val TAG = "Embedder"
    }
}
