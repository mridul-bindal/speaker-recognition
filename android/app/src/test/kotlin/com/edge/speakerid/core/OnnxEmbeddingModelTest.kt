package com.edge.speakerid.core

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeNoException
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Runs the app's ONNX Runtime code path on the golden clips and compares with
 * the Python/SpeechBrain embeddings.
 *
 * Needs a JVM-loadable ONNX Runtime native library. Under the Android Gradle
 * unit-test runner only the Android (ARM/x86 .so) build is on the classpath, so
 * the test is skipped there; it runs when the desktop onnxruntime jar is used.
 *
 * Windows note: the desktop ORT DLL crashes if it binds to an old msvcp140.dll
 * (JDKs ship 14.29 next to java.exe); run it with a JDK whose msvcp140.dll is
 * at least the system's VC++ 2022 runtime.
 */
class OnnxEmbeddingModelTest {
    private val exportDir = File(System.getProperty("exportDir") ?: "../../export/build")

    @Test
    fun goldenClipsMatchPython() {
        val onnx = File(exportDir, "ecapa_embedding.onnx")
        val goldenFile = File(exportDir, "golden.json")
        assumeTrue(onnx.isFile && goldenFile.isFile)
        val golden = JSONObject(goldenFile.readText())
        val tol = golden.getDouble("tolerance_min_cosine")
        val model = try {
            OnnxEmbeddingModel(onnx.absolutePath, embeddingDim = 192)
        } catch (e: Throwable) {
            assumeNoException("ONNX Runtime native library not loadable on this JVM", e)
            return
        }
        model.use { m ->
            val clips = golden.getJSONArray("clips")
            for (i in 0 until clips.length()) {
                val c = clips.getJSONObject(i)
                val x = File(exportDir, c.getString("file")).inputStream().use { Wav.read(it) }.toFloat()
                val emb = m.embed(x)
                assertEquals(192, emb.size)
                val cos = Vectors.cosine(emb, jsonToFloats(c.getJSONArray("embedding"))).toDouble()
                val cosPt = Vectors.cosine(emb, jsonToFloats(c.getJSONArray("embedding_pytorch"))).toDouble()
                assertTrue("${c.getString("file")}: cos vs python-onnx $cos", cos >= tol)
                assertTrue("${c.getString("file")}: cos vs speechbrain $cosPt", cosPt >= tol)
            }
        }
    }
}
