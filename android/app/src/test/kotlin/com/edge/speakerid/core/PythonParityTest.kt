package com.edge.speakerid.core

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Cross-language parity: the Kotlin port must reproduce the Python reference
 * values stored in export/build/golden.json (speech gate numbers, speaker DB
 * parsing, centroids and identification decisions).
 */
class PythonParityTest {
    private val exportDir = File(System.getProperty("exportDir") ?: "../../export/build")
    private val golden: JSONObject by lazy { JSONObject(File(exportDir, "golden.json").readText()) }

    private fun clips() = golden.getJSONArray("clips").let { a -> (0 until a.length()).map { a.getJSONObject(it) } }

    @Test
    fun speechGateMatchesPython() {
        assumeTrue(File(exportDir, "golden.json").isFile)
        for (c in clips()) {
            val pcm = File(exportDir, c.getString("file")).inputStream().use { Wav.read(it) }
            assertEquals(16000, pcm.sampleRate)
            assertEquals(c.getInt("num_samples"), pcm.samples.size)
            val q = AudioQuality.check(pcm.toFloat())
            val py = c.getJSONObject("quality")
            val name = c.getString("file")
            assertEquals(name, py.getDouble("speech_ratio"), q.speechRatio.toDouble(), 1e-3)
            assertEquals(name, py.getDouble("speech_level_dbfs"), q.speechLevelDb.toDouble(), 0.05)
            assertEquals(name, py.getDouble("noise_floor_dbfs"), q.noiseFloorDb.toDouble(), 0.05)
            assertEquals(name, py.getBoolean("ok"), q.ok)
        }
    }

    @Test
    fun readsPythonDatabaseAndReproducesDecisions() {
        assumeTrue(File(exportDir, "golden.json").isFile && golden.has("reference_db") && !golden.isNull("reference_db"))
        val ref = golden.getJSONObject("reference_db")
        val model = ModelInfo.fromJson(ref.getJSONObject("model"))
        val db = SpeakerDb.fromJson(ref.toString(), model)
        assertTrue(db.size > 0)

        // Centroids recomputed in Kotlin == centroids Python stored.
        val stored = ref.getJSONArray("speakers")
        for (i in 0 until stored.length()) {
            val py = jsonToFloats(stored.getJSONObject(i).getJSONArray("centroid"))
            assertEquals(1.0, Vectors.cosine(py, db.speakers[i].centroid).toDouble(), 1e-6)
        }

        val ident = Identifier(db.speakers, Calibration.fromJson(db.settings.getJSONObject("calibration"), "ref"))
        var checked = 0
        for (c in clips()) {
            if (!c.has("expected")) continue
            val exp = c.getJSONObject("expected")
            val r = ident.identify(jsonToFloats(c.getJSONArray("embedding")))
            assertEquals(c.getString("file"), exp.getString("label"), r.label)
            assertEquals(c.getString("file"), exp.getDouble("score"), r.score.toDouble(), 1e-4)
            assertEquals(exp.getBoolean("accepted"), r.accepted)
            checked++
        }
        assertTrue(checked > 0)
    }

    @Test
    fun databaseRoundTripsAndRejectsOtherModel() {
        assumeTrue(File(exportDir, "golden.json").isFile && !golden.isNull("reference_db"))
        val ref = golden.getJSONObject("reference_db")
        val model = ModelInfo.fromJson(ref.getJSONObject("model"))
        val db = SpeakerDb.fromJson(ref.toString(), model)
        val tmp = File.createTempFile("speakers", ".json")
        try {
            db.save(tmp)
            val again = SpeakerDb.load(tmp, model)
            assertEquals(db.size, again.size)
            for (i in 0 until db.size) {
                assertEquals(db.speakers[i].label, again.speakers[i].label)
                assertEquals(1.0, Vectors.cosine(db.speakers[i].centroid, again.speakers[i].centroid).toDouble(), 1e-6)
            }
            val other = model.copy(checkpointSha256 = "different")
            try {
                SpeakerDb.load(tmp, other)
                throw AssertionError("expected StoreException")
            } catch (_: StoreException) {
            }
        } finally {
            tmp.delete()
        }
    }
}
