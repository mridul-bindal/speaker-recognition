package com.edge.speakerid.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.util.Random
import kotlin.math.PI
import kotlin.math.sin

class CoreLogicTest {
    private val sr = 16000
    private val model = ModelInfo("test", 8, sr, "abc")
    private val rnd = Random(0)

    private fun tone(sec: Double, amp: Float = 0.1f) =
        FloatArray((sec * sr).toInt()) { (amp * sin(2 * PI * 220 * it / sr)).toFloat() }

    private fun randVec(dim: Int = 8) = FloatArray(dim) { rnd.nextGaussian().toFloat() }

    // ---- vectors
    @Test
    fun centroidIsScaleInvariant() {
        val a = randVec()
        val c = Vectors.centroid(listOf(a, a.map { it * 500 }.toFloatArray(), a.map { it * 0.01f }.toFloatArray()))
        assertEquals(1.0, Vectors.norm(c).toDouble(), 1e-5)
        assertEquals(1.0, Vectors.cosine(c, a).toDouble(), 1e-5)
    }

    @Test
    fun percentileMatchesNumpyLinear() {
        val v = floatArrayOf(1f, 2f, 3f, 4f, 10f)
        assertEquals(1.4, AudioQuality.percentile(v, 10.0).toDouble(), 1e-6) // np.percentile -> 1.4
        assertEquals(7.6, AudioQuality.percentile(v, 90.0).toDouble(), 1e-6) // np.percentile -> 7.6
    }

    // ---- quality gate
    @Test
    fun silenceRejectedAndGainInvariant() {
        assertFalse(AudioQuality.check(FloatArray(3 * sr) { 1e-4f }).ok)
        val x = tone(1.5) + FloatArray((1.5 * sr).toInt())
        val noisy = FloatArray(x.size) { x[it] + 1e-3f * rnd.nextGaussian().toFloat() }
        val loud = AudioQuality.check(noisy)
        val quiet = AudioQuality.check(FloatArray(noisy.size) { noisy[it] * 0.01f })
        assertTrue(loud.ok && quiet.ok)
        assertEquals(loud.speechRatio, quiet.speechRatio, 1e-6f)
        assertTrue(AudioQuality.check(tone(0.5)).errors.isNotEmpty())
    }

    // ---- identifier
    private fun dbWith(vararg centres: FloatArray): SpeakerDb {
        val db = SpeakerDb(model)
        for (c in centres) {
            val samples = (0 until 3).map { FloatArray(8) { i -> c[i] + 0.05f * rnd.nextGaussian().toFloat() } }
            db.addSpeaker(samples, listOf("a", "b", "c"))
        }
        return db
    }

    @Test
    fun identifiesAndRejectsUnknown() {
        val a = randVec(); val b = randVec()
        val db = dbWith(a, b)
        val cal = Calibration(0.5f, "centroid", 0f, 3f, 0.4f, true, "test")
        val id = Identifier(db.speakers, cal)
        assertEquals("Speaker 1", id.identify(a).label)
        assertEquals("Speaker 2", id.identify(b.map { it * 77 }.toFloatArray()).label)
        val unknown = id.identify(FloatArray(8) { if (it == 0) 1f else 0f }.let { e ->
            // orthogonalise against both speakers so its score is ~0
            val ca = db.speakers[0].centroid; val cb = db.speakers[1].centroid
            var v = e
            repeat(5) { v = FloatArray(8) { i -> v[i] - Vectors.dot(v, ca) * ca[i] - Vectors.dot(v, cb) * cb[i] } }
            v
        })
        assertEquals(UNKNOWN_LABEL, unknown.label)
        assertNull(unknown.speakerId)
        assertEquals("no speakers enrolled", Identifier(emptyList(), cal).identify(a).reason)
    }

    @Test
    fun labelsNotReusedAndDuplicateNamesRejected() {
        val db = dbWith(randVec(), randVec())
        db.remove("speaker_2")
        val s = db.addSpeaker(listOf(randVec()), listOf("x"), "Alice")
        assertEquals("Speaker 3", s.label)
        try { db.addSpeaker(listOf(randVec()), listOf("x"), "alice"); throw AssertionError() } catch (_: StoreException) {}
        try { db.addSpeaker(listOf(FloatArray(4)), listOf("x")); throw AssertionError() } catch (_: StoreException) {}
    }

    // ---- live pipeline
    @Test
    fun pipelineEmitsWindowsOnlyForSpeech() {
        val pipe = LivePipeline(windowSamples = 3 * sr, hopSamples = sr, minSpeechRatio = 0.4f)
        val silence = FloatArray(5 * sr) { 1e-4f * rnd.nextGaussian().toFloat() }
        val speechish = FloatArray(4 * sr) { i ->
            // 220 Hz tone gated on/off every 250 ms, plus floor noise -> syllable-like envelope
            val on = (i / (sr / 4)) % 4 != 3
            (if (on) 0.1f * sin(2 * PI * 220 * i / sr).toFloat() else 0f) + 1e-4f * rnd.nextGaussian().toFloat()
        }
        val evSilence = silence.toList().chunked(1600).flatMap { pipe.feed(it.toFloatArray()) }
        assertTrue(evSilence.isNotEmpty())
        assertTrue(evSilence.all { it is LivePipeline.Event.Rejected })
        val evSpeech = speechish.toList().chunked(1600).flatMap { pipe.feed(it.toFloatArray()) }
        assertEquals(4, evSpeech.size) // one per 1 s hop
        assertTrue(evSpeech.last() is LivePipeline.Event.Window)
        assertEquals(3 * sr, (evSpeech.last() as LivePipeline.Event.Window).samples.size)
    }

    @Test
    fun smootherNeedsAgreementAndResetsOnSilence() {
        val s = DecisionSmoother(history = 3, agree = 2, silenceResetWindows = 2)
        assertNull(s.onDecision("A"))
        assertEquals("A", s.onDecision("A"))
        assertEquals("A", s.onDecision("B"))        // A still 2 of 3
        assertEquals("B", s.onDecision("B"))        // B now 2 of 3
        assertEquals("B", s.onSilence())
        assertNull(s.onSilence())
    }

    // ---- wav
    @Test
    fun wavRoundTrip() {
        val x = tone(0.5)
        val f = File.createTempFile("wavtest", ".wav")
        try {
            Wav.write(f, x, sr)
            val p = f.inputStream().use { Wav.read(it) }
            assertEquals(sr, p.sampleRate)
            val y = p.toFloat()
            assertEquals(x.size, y.size)
            for (i in x.indices) assertEquals(x[i], y[i], 1f / 32768 + 1e-6f)
        } finally {
            f.delete()
        }
    }
}
