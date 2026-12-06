package com.edge.speakerid

import android.content.Context
import com.edge.speakerid.core.AudioQuality
import com.edge.speakerid.core.Calibration
import com.edge.speakerid.core.Identifier
import com.edge.speakerid.core.SpeakerDb
import com.edge.speakerid.core.Vectors
import com.edge.speakerid.core.Wav
import com.edge.speakerid.core.jsonToFloats
import org.json.JSONObject
import kotlin.math.abs

/**
 * On-device verification against the Python reference (assets/golden.json):
 * embeddings, speech-gate numbers and identification decisions must match what
 * SpeechBrain/Python produced on the PC for the same 16-bit clips.
 */
object SelfTest {
    data class Outcome(val passed: Boolean, val report: String)

    fun run(context: Context, embedder: Embedder): Outcome {
        val g = JSONObject(context.assets.open("golden.json").bufferedReader().use { it.readText() })
        val tol = g.getDouble("tolerance_min_cosine").toFloat()
        val clips = g.getJSONArray("clips")
        val refDb = g.optJSONObject("reference_db")?.let { SpeakerDb.fromJson(it.toString(), embedder.modelInfo) }
        val refIdent = refDb?.settings?.optJSONObject("calibration")?.let {
            Identifier(refDb.speakers.toList(), Calibration.fromJson(it, "reference"))
        }

        val sb = StringBuilder()
        var ok = true
        var minCos = 1f
        for (i in 0 until clips.length()) {
            val c = clips.getJSONObject(i)
            val pcm = context.assets.open(c.getString("file")).use { Wav.read(it) }
            val x = pcm.toFloat()
            val emb = embedder.embed(x)
            val cos = Vectors.cosine(emb, jsonToFloats(c.getJSONArray("embedding")))
            minCos = minOf(minCos, cos)
            val q = AudioQuality.check(x)
            val pyRatio = c.getJSONObject("quality").getDouble("speech_ratio").toFloat()
            val qOk = abs(q.speechRatio - pyRatio) <= 0.02f
            var line = "%s: cos=%.6f gate=%.2f/%.2f".format(c.getString("file").substringAfter('/'), cos, q.speechRatio, pyRatio)
            var clipOk = cos >= tol && qOk && pcm.sampleRate == embedder.sampleRate
            if (refIdent != null && c.has("expected")) {
                val exp = c.getJSONObject("expected")
                val r = refIdent.identify(emb)
                val idOk = r.label == exp.getString("label") && abs(r.score - exp.getDouble("score").toFloat()) < 1e-3f
                line += " id=${r.label}" + if (idOk) "" else " (python: ${exp.getString("label")})"
                clipOk = clipOk && idOk
            }
            ok = ok && clipOk
            sb.append(if (clipOk) "✓ " else "✗ ").append(line).append('\n')
        }

        // Latency for one live-sized (3 s) window.
        val w = FloatArray(3 * embedder.sampleRate) { (Math.random().toFloat() - 0.5f) * 0.1f }
        embedder.embed(w)
        val lat = (1..5).map { val t = System.nanoTime(); embedder.embed(w); (System.nanoTime() - t) / 1_000_000 }.sorted()
        sb.insert(0, "%s  (min cosine %.6f, tolerance %.4f)\n3 s window latency: median %d ms\n\n".format(
            if (ok) "SELF-TEST PASSED" else "SELF-TEST FAILED", minCos, tol, lat[lat.size / 2]))
        return Outcome(ok, sb.toString().trimEnd())
    }
}
